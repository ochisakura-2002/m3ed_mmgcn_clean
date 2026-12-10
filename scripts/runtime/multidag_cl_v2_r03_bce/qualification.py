"""Independent reference CE and gradient checks used on synthetic CPU and CUDA."""

from copy import deepcopy

import torch

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_protocol_b.diagnostics import ATOL, RTOL, reference_history
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_r03.preflight import qualification as qualify_r03

from .runtime import add_objective
from .spec import REFERENCE_WEIGHT


def independent_support(output, speakers):
    positions = torch.arange(speakers.shape[1], device=speakers.device)
    strict = positions[:, None] > positions[None, :]
    same = speakers[:, :, None] == speakers[:, None, :]
    return (strict & same & output.mask[:, None, :]).any(-1) & output.mask


def independent_ce(model, output, inputs, labels, supported):
    source = reference_history(model, output, inputs['speaker_ids_int'])
    reference = torch.cat((output.layer_states[0].double(), *(row[1] + row[3] for row in source)), dim=-1)
    classifier = deepcopy(model.classifier).double().eval()
    logits = classifier(reference[supported])
    ce = logits.logsumexp(-1) - logits.gather(1, labels[supported].unsqueeze(-1)).squeeze(-1)
    return logits, ce.sum() / int(output.mask.sum()), classifier


def mathematical_check(model, fixture):
    inputs, labels = fixture
    model.train()
    device = labels.device
    forwards, streams, dropouts = [], [], []
    for enabled in (False, True):
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            with observe_dropout(model.classifier[4]) as calls:
                output = model(**inputs)
            forwards.append(output.logits_ta)
            streams.append(training_rng_identity(device))
            dropouts.append(calls)
            main, n = masked_cross_entropy(output.logits_ta, labels, output.mask)
            losses, _ = objectives(output, labels, main)
            l0 = losses['objective']
            empty = torch.zeros_like(output.mask)
            if (add_objective(losses, model, output, inputs['speaker_ids_int'], labels, empty, n) is not None
                    or losses['objective'] is not l0):
                raise ValueError('empty same-history support changed L0')
            if enabled:
                view = add_objective(losses, model, output, inputs['speaker_ids_int'], labels, output.mask, n)
                if training_rng_identity(device) != streams[-1] or 'same_hinge' in losses or 'reference_ce' not in losses:
                    raise ValueError('reference CE changed the RNG stream or loss inventory')
    if streams[0] != streams[1] or dropouts != [[{'shape': [*output.mask.shape, 300], 'training': True}]] * 2 or not torch.equal(*forwards):
        raise ValueError('the original FULL forward or Dropout RNG changed')
    supported = independent_support(output, inputs['speaker_ids_int'])
    with torch.no_grad():
        logits, reference, _ = independent_ce(model, output, inputs, labels, supported)
        torch.testing.assert_close(view.logits, logits.float(), atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(losses['reference_ce'], reference.float(), atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(losses['objective'], (l0.double() + REFERENCE_WEIGHT * reference).float(), atol=ATOL, rtol=RTOL)
    return {'targets': n, 'support': int(supported.sum()), 'empty_l0_graph_exact': True,
            'full_logits_exact': True, 'dropout_calls': dropouts[0], 'shared_rng_exact': True,
            'reference_ce_error': float((losses['reference_ce'].detach() - reference).abs())}


def gradient_check(model, fixture):
    inputs, labels = fixture
    model.eval()
    output = model(**inputs)
    valid = torch.zeros_like(output.mask)
    valid[0, 2] = True  # The first dialogue alternates speakers, with both types of predecessor here.
    losses = {'objective': output.logits_ta.sum() * 0}
    n = int(output.mask.sum())
    view = add_objective(losses, model, output, inputs['speaker_ids_int'], labels, valid, n)
    if view.labels.numel() != 1 or not torch.equal(independent_support(output, inputs['speaker_ids_int']) & valid, valid):
        raise ValueError('gradient fixture lacks the required same and other predecessors')
    _, independent, alternate = independent_ce(model, output, inputs, labels, valid)
    shared = (output.layer_states[0], *model.graph_core.readouts.parameters())
    observed = torch.autograd.grad(losses['objective'], (*shared, *model.classifier.parameters()), retain_graph=True)
    expected = torch.autograd.grad(REFERENCE_WEIGHT * independent, (*shared, *alternate.parameters()))
    for actual, wanted in zip(observed, expected):
        torch.testing.assert_close(actual, wanted.to(actual.dtype), atol=ATOL, rtol=RTOL)
    h0 = observed[0][0].abs().sum(-1)
    if h0[0] != 0 or h0[1] == 0 or h0[2] == 0 or h0[3:].any() or not any(grad.count_nonzero() for grad in observed[len(shared):]):
        raise ValueError('reference gradient has the wrong causal source or classifier support')
    return {'classifier_and_representation_fp64_match': True, 'selected_target': 2,
            'same_source_gradient': float(h0[0]), 'other_source_gradient': float(h0[1]),
            'current_source_gradient': float(h0[2]), 'future_source_gradient': float(h0[3:].sum()),
            'loss_terms': ['hard_ce', 'text_ce', 'extra_ce', 'reference_ce']}


def qualification(*args, **kwargs):
    return qualify_r03(*args, **kwargs, add_history_objective=add_objective,
                       numerics=mathematical_check, gradients=gradient_check)
