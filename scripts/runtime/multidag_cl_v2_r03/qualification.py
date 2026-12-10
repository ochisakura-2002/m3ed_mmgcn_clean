"""Independent FP64 and isolated gradient probes shared by CPU and CUDA qualification."""

from copy import deepcopy
from dataclasses import replace

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_protocol_b.diagnostics import ATOL, RTOL, reference_history, split_history

from .objective import add_objective, competing_margin, deterministic_classifier, pair_losses, representations, same_predecessors, threshold


@torch.no_grad()
def numerical_qualification(model, fixture):
    inputs, labels = fixture
    model.eval()
    output = model(**inputs)
    speaker = inputs['speaker_ids_int']
    actual = split_history(model, output, speaker)
    expected = reference_history(model, output, speaker)
    errors, changes = {}, {}

    def compare(name, observed, reference):
        torch.testing.assert_close(observed, reference.to(observed.dtype), atol=ATOL, rtol=RTOL)
        errors[name] = float((observed.double() - reference.double()).abs().max())

    for depth, (got, want) in enumerate(zip(actual, expected), 1):
        for key, a, b in zip(('slots', 'current', 'same', 'other'), got, want):
            compare(f'{key}_{depth}', a, b)
        compare(f'readout_{depth}', sum(got[1:]), output.layer_states[depth])
    h0 = output.layer_states[0].double()
    ref_current, ref_same, ref_other = zip(*(row[1:] for row in expected))
    rb = torch.cat((h0, *(a + o for a, o in zip(ref_current, ref_other))), -1)
    rs = torch.cat((torch.zeros_like(h0), *ref_same), -1)
    current, same, other = representations(model, output, speaker)
    compare('representation', current + other + same, output.h_ta)
    compare('reference_representation', current + other, rb)
    compare('same_representation', same, rs)

    # The reference has the frozen MLP as an independent FP64 expression.
    layers = model.classifier
    alternate = deepcopy(layers).double().eval()
    valid = output.mask
    full_ref = alternate((rb + rs)[valid])
    no_same_ref = alternate(rb[valid])
    for name, got, want in (
        ('original_full', output.logits_ta[valid], full_ref),
        ('deterministic_full', deterministic_classifier(layers, (current + other + same)[valid]), full_ref),
        ('reference', deterministic_classifier(layers, (current + other)[valid]), no_same_ref),
    ):
        compare(name, got, want)
        changes[name] = int((got.argmax(-1) != want.argmax(-1)).sum())
    g = same_predecessors(output, speaker)
    position = (torch.arange(valid.size(1), device=valid.device)[:, None] > torch.arange(valid.size(1), device=valid.device))
    independent_g = (position & valid[:, None, :] & valid[:, :, None] & (speaker[:, :, None] == speaker[:, None, :])).any(-1)
    if not torch.equal(g, independent_g):
        raise ValueError('strict same-speaker support differs from independent positions')
    pair = pair_losses(layers, (current + other)[g], same[g], labels[g], int(valid.sum()))
    compare('v_equals_full', pair.v, output.logits_ta[g])
    changes['v_equals_full'] = int((pair.v.argmax(-1) != output.logits_ta[g].argmax(-1)).sum())
    y = labels[g]
    u, v = no_same_ref[g[valid]], full_ref[g[valid]]
    b, f = [], []
    for index, label in enumerate(y.tolist()):
        rivals = [c for c in range(6) if c != label]
        b.append(u[index, label] - u[index, rivals].max())
        f.append(v[index, label] - v[index, rivals].max())
    b, f = torch.stack(b), torch.stack(f)
    compare('reference_margin', pair.b, b)
    compare('full_margin', pair.f, f)
    # Evaluate the discontinuity at zero on the exact FP32 forward boundary.
    # An independent FP64 result across a rounded-zero sign change is reported separately.
    crossing = (b <= 0) != (pair.b <= 0)
    reference_target = b.new_tensor([.10 if value <= 0 else min(value, .10) for value in b.tolist()])
    if crossing.any():
        raise ValueError('synthetic FP32 and FP64 fixtures straddle the frozen threshold discontinuity')
    hinge = (reference_target - f).clamp_min(0)
    ce = u.logsumexp(-1) - u.gather(1, y[:, None]).squeeze(1)
    compare('reference_ce', pair.reference_loss, ce.sum() / pair.denominator)
    compare('same_hinge', pair.same_loss, hinge.sum() / pair.denominator)
    return {'atol': ATOL, 'rtol': RTOL, 'max_absolute_errors': errors, 'argmax_changes': changes,
            'targets': int(valid.sum()), 'support': int(g.sum()), 'threshold_sign_crossings': int(crossing.sum())}


def identity_classifier(classifier):
    net = deepcopy(classifier).double()
    with torch.no_grad():
        for index in (0, 2, 5):
            affine = net[index]
            affine.weight.zero_()
            affine.bias.zero_()
            affine.weight[:6, :6].copy_(torch.eye(6, device=affine.weight.device, dtype=affine.weight.dtype))
    return net


def gradient_qualification(model, fixture):
    inputs, labels = fixture
    device = labels.device
    before = training_rng_identity(device)
    classifier = identity_classifier(model.classifier)
    classifier.train()
    rb = torch.zeros((3, 1920), dtype=torch.float64, device=device)
    rs = torch.zeros_like(rb)
    rb[:, :6] = rb.new_tensor([[2., 3., 1., 1., 1., 1.], [3., 2., 1., 1., 1., 1.], [1.0625, 1., .5, .5, .5, .5]])
    rs[:, :6] = rs.new_tensor([[0., -2., 2., 2., 0., 0.], [0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0.]])
    rb.requires_grad_()
    rs.requires_grad_()
    gold = labels.new_zeros(3)
    n = 7
    pair = pair_losses(classifier, rb, rs, gold, n)
    params = tuple(classifier.parameters())
    gs = torch.autograd.grad(pair.same_loss, (rb, rs, pair.u, pair.v, *params), allow_unused=True, retain_graph=True)
    gb = torch.autograd.grad(pair.reference_loss, (rb, rs, pair.u, *params), allow_unused=True)
    if any(value is not None for value in (gs[0], gs[2], *gs[4:], gb[1])) or any(value is None for value in (gb[0], *gb[3:])):
        raise ValueError('isolated gradient endpoints violate the V2-R03 contract')
    analytic = torch.zeros_like(pair.v)
    analytic[0, 0], analytic[0, 2] = -1 / n, 1 / n
    torch.testing.assert_close(gs[3], analytic, atol=0, rtol=0)
    torch.testing.assert_close(gs[1][:, :6], analytic, atol=0, rtol=0)
    if gs[1][:, 6:].count_nonzero() or pair.hinge[1:].count_nonzero() or not pair.full_ties[0]:
        raise ValueError('tie/subgradient direction or zero hinge differs')
    ref_ce_grad = (pair.u.detach().softmax(-1) - F.one_hot(gold, 6)) / n
    torch.testing.assert_close(gb[2], ref_ce_grad, atol=1e-15, rtol=1e-12)
    torch.testing.assert_close(gb[0][:, :6], ref_ce_grad, atol=1e-15, rtol=1e-12)

    # Difference in gold direction away from a hinge or ReLU discontinuity.
    perturb = torch.zeros_like(rs)
    perturb[0, 0] = 1e-5
    plus = pair_losses(classifier, rb, rs + perturb, gold, n).same_loss
    minus = pair_losses(classifier, rb, rs - perturb, gold, n).same_loss
    finite_difference = float((plus - minus) / 2e-5)
    if abs(finite_difference + 1 / n) > 1e-9:
        raise ValueError('finite difference differs from the active gold logit derivative')
    boundary = rb.new_tensor([0., 1e-9, -1e-9, .10, .2])
    torch.testing.assert_close(threshold(boundary), rb.new_tensor([.10, 1e-9, .10, .10, .10]), atol=0, rtol=0)
    _, reference_rival, _ = competing_margin(pair.u, gold)
    _, full_rival, _ = competing_margin(pair.v, gold)
    if (int(reference_rival[0]), int(full_rival[0])) != (1, 2) or pair.target.requires_grad:
        raise ValueError('the FULL competitor or stop-gradient target is incorrect')

    model.train()
    output = model(**inputs)
    after_full = training_rng_identity(device)
    speaker = inputs['speaker_ids_int']
    h0 = output.layer_states[0]
    current, same, other = representations(model, output, speaker)
    # Turn 4 has both slot types in its past and a legal future in its dialogue.
    ix = (0, 4)
    ref = (current + other)[ix][None]
    same_row = same[ix][None]
    gold = deterministic_classifier(model.classifier, ref + same_row).detach().argmin(-1)
    target = torch.zeros_like(output.mask)
    target[ix] = True
    unavailable_labels = torch.full_like(labels, -100)
    unavailable_labels[ix] = gold[0]
    isolated = add_objective({'objective': output.logits_ta.sum() * 0}, model, output,
                             speaker, unavailable_labels, target, 1)
    if isolated is None or isolated.hinge.item() <= 0:
        raise ValueError('single active target with unlabeled legal history was lost')
    # Only the main FULL consumes the original Dropout RNG. The history and loss have no RNG calls.
    shared = tuple(model.classifier.parameters()) + tuple(model.auxiliary_heads.parameters())
    history_gradient, *blocked = torch.autograd.grad(isolated.same_loss, (h0, *shared), allow_unused=True)
    eligible = torch.zeros_like(output.mask)
    eligible[ix[0]] = output.adjacency[ix] & (speaker[ix[0]] == speaker[ix])
    changed = history_gradient.abs().sum(-1) > 0
    if not torch.equal(changed, eligible) or any(value is not None for value in blocked):
        raise ValueError('isolated same-history gradient escaped the eligible h0 positions')
    if training_rng_identity(device) != after_full or before == after_full:
        raise ValueError('unexpected auxiliary RNG behavior')
    source64 = h0.detach().double().requires_grad_()
    frozen_output = replace(output, layer_states=(source64, *output.layer_states[1:]))
    independent = reference_history(model, frozen_output, speaker)
    same64 = torch.cat((torch.zeros_like(source64[ix]), *(part[2][ix] for part in independent)))[None]
    deterministic64 = deepcopy(model.classifier).double().eval()
    independent_logits = deterministic64(ref.detach().double() + same64).squeeze(0)
    y = int(gold[0])
    rival = max((k for k in range(6) if k != y), key=lambda k: float(independent_logits[k].detach()))
    exact_h0, = torch.autograd.grad(independent_logits[rival] - independent_logits[y], source64)
    torch.testing.assert_close(history_gradient.double(), exact_h0, atol=ATOL, rtol=RTOL)
    no_history = torch.zeros_like(target)
    no_history[0, 1] = True
    main = output.logits_ta.sum()
    losses = {'objective': main}
    if add_objective(losses, model, output, speaker, labels, no_history, 1) is not None or losses != {'objective': main}:
        raise ValueError('zero support constructed an auxiliary graph')
    return {'independent_leaf_gradients': 'PASS', 'classifier_and_original_heads_blocked': 'PASS',
            'finite_difference_gold_gradient': finite_difference, 'analytic_gold_gradient': -1 / n,
            'reference_rival': int(reference_rival[0]), 'full_rival': int(full_rival[0]),
            'threshold_and_zero_hinge': 'PASS', 'target': list(ix), 'eligible_h0': eligible.nonzero().tolist(),
            'nonzero_h0': changed.nonzero().tolist(), 'fp64_h0_gradient_max_abs_error': float((history_gradient - exact_h0).abs().max()),
            'unlabeled_predecessor': 'PASS', 'zero_support': 'PASS'}
