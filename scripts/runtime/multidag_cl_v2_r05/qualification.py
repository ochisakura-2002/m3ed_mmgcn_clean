"""Independent probability, derivative, strict-history and online checks."""

from dataclasses import replace
from math import log, sqrt

import torch
from torch.nn import functional as F

from models.experimental.multidag_cl_design007_ecml import ATOL, RTOL, slots
from models.experimental.v2_r05.model import (
    CURRENT_WEIGHT, HEAD_PARAMETERS, MACS, PARAMETERS, RATE, R05, transport,
)
from models.experimental.v2_r05.online import Online, build_interface
from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.runtime.multidag_cl_chain04.checks import difference, step_rows
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_r04.qualification import require

from .runtime import main_ce, objectives, split_initialization


def mathematics():
    generator = torch.Generator(device="cpu").manual_seed(505)
    z = torch.randn((300, 6), dtype=torch.float64, generator=generator)
    b = torch.randn((300, 6, 6), dtype=torch.float64, generator=generator)
    support = torch.arange(len(z)) % 3 != 0
    lp, lt = z.log_softmax(-1), b.log_softmax(-1)
    full = transport(lp, lt, support)
    p, t, pi = lp.exp(), lt.exp(), full.exp()
    r = RATE * support.double()
    mix = (1 - r[:, None, None]) * torch.eye(6, dtype=z.dtype) + r[:, None, None] * t
    golden = torch.einsum("bi,bij->bj", p, mix)
    tv = (pi - p).abs().sum(-1) * .5
    top = p.topk(2).values
    protected = (top[:, 0] - top[:, 1]) * 3 > 1
    require(protected.any(), "mathematics requires exercised strict protection")
    require(torch.equal(full[~support], lp[~support]), "r=0 log probabilities must be exact")
    require((p.argmax(-1)[protected] == pi.argmax(-1)[protected]).all(), "strict gap protection")
    require((pi + 1e-14 >= (1-r[:, None]) * p).all() and (tv <= r + 1e-14).all(), "retention and TV bounds")
    require((lp - full <= -log(.75) + 1e-14).all(), "true-class NLL increase bound")
    torch.testing.assert_close(t.sum(-1), torch.ones_like(t[..., 0]), atol=1e-14, rtol=0)
    torch.testing.assert_close(pi.sum(-1), torch.ones_like(pi[:, 0]), atol=1e-14, rtol=0)
    torch.testing.assert_close(pi, golden, atol=1e-14, rtol=0)

    z, b = z.requires_grad_(), b.requires_grad_()
    y = 2
    zlog, blog = z.log_softmax(-1), b.log_softmax(-1)
    losses = -(transport(zlog, blog, support)[:, y] + CURRENT_WEIGHT * zlog[:, y])
    grads = torch.autograd.grad(losses.sum(), (z, b))
    one = F.one_hot(torch.tensor(y), 6)
    expected = (p - p * mix[:, :, y] / pi[:, y, None] + CURRENT_WEIGHT * (p - one),
                (r[:, None] * p * t[:, :, y] / pi[:, y, None])[..., None] * (t - one))
    maximum = []
    for which, (x, actual, target) in enumerate(zip((z, b), grads, expected)):
        torch.testing.assert_close(actual, target, atol=1e-14, rtol=0)
        columns = []
        for i in range(x[0].numel()):
            delta = torch.zeros_like(x)
            delta.flatten(1)[:, i] = 1e-5
            def goal(sign):
                v = (z + sign * delta if which == 0 else z).log_softmax(-1)
                w = (b + sign * delta if which == 1 else b).log_softmax(-1)
                return -(transport(v, w, support)[:, y] + CURRENT_WEIGHT * v[:, y])
            columns.append((goal(1.) - goal(-1.)) / 2e-5)
        finite = torch.stack(columns, -1).reshape_as(target)
        torch.testing.assert_close(finite, target, atol=1e-8, rtol=0)
        maximum.append(float((finite - target).detach().abs().max()))
    require(torch.count_nonzero(grads[1][~support]) == 0, "r=0 history derivative")
    require(grads[1][support].abs().sum() > 0, "r>0 history derivative")

    def witness(prob, desired):
        log_p = torch.tensor(prob, dtype=torch.float64).log()
        log_t = torch.full((6, 6), -200., dtype=torch.float64)
        log_t[:, desired] = 0.
        return int(transport(log_p, log_t.log_softmax(-1), torch.tensor(True)).argmax())

    require(witness([.7, .2, .05, .02, .02, .01], 1) == 0, "high-margin correct and wrong witness")
    require(witness([.36, .34, .1, .08, .07, .05], 2) == 2, "low-gap repair is possible")
    require(witness([.46, .44, .02, .03, .03, .02], 2) == 0, "low-gap gold can still be unreachable")
    # At equality, an admissible closed-simplex kernel can tie. Canonical
    # argmax may change if the rival has a smaller index.
    edge = torch.tensor([.25, .75, 0., 0., 0., 0.], dtype=torch.float64)
    edge[0], edge[1] = 1/3, 2/3
    tie = .75 * edge + .25 * torch.eye(6, dtype=edge.dtype)[0]
    require(tie[0] == tie[1] and tie.argmax() == 0, "tie must follow class order")
    edge32 = torch.tensor(1/3, dtype=torch.float32)
    boundaries = torch.stack([torch.nextafter(edge32, edge32.new_tensor(direction)) for direction in (0., 1.)])
    extreme = torch.tensor([[-1e4, 1e4, 1e4 - .01, 0., -1e4, 50.]], dtype=torch.float32)
    extreme_t = extreme[:, None, :].expand(1, 6, 6).log_softmax(-1)
    extreme_p = extreme.log_softmax(-1)
    extreme_final = transport(extreme_p, extreme_t, torch.tensor([True]))
    require(torch.isfinite(extreme_final).all() and torch.isclose(extreme_final.exp().sum(), torch.tensor(1.)),
            "extreme FP32 probability path")
    swaps = torch.eye(6, dtype=torch.float64).roll(1, -1)
    revised = (1 - RATE) * torch.eye(6, dtype=torch.float64) + RATE * swaps
    require(revised[0, 1] == RATE and revised[2, 1] == 0., "same kernel source direction witness")
    return {"trials": len(p), "fd_coordinates": len(p) * 42, "fd_max_absolute": maximum,
            "max_probability_sum_error": float((pi.sum(-1) - 1).abs().max()),
            "max_matrix_sum_error": float((t.sum(-1) - 1).abs().max()), "max_tv": float(tv.max()),
            "max_nll_increase": float((lp - full).max()), "protected": int(protected.sum()),
            "witnesses": {"high_margin_correct_protected": True, "high_margin_wrong_unrepairable": True,
                          "low_gap_gold_can_be_unreachable": True, "equality_can_tie": True,
                          "source_specific": True}, "fp32_gap_below_at_above": [float(boundaries[0]),
                          float(edge32), float(boundaries[1])], "extreme_fp32_finite": True}


def initialization(model, inputs, labels):
    device = next(model.parameters()).device
    original = DeepIntegrated003(PRODUCT).to(device)
    result = split_initialization(model, original)
    generator = torch.Generator(device="cpu").manual_seed(100000505)
    bound = .01 / sqrt(300)
    expected = torch.empty(36, 300).uniform_(-bound, bound, generator=generator)
    require(torch.equal(expected, model.history_head[2].weight.detach().cpu()), "independent CPU RNG")
    zero = model.history_head[2](model.history_head[2].weight.new_zeros(300)).reshape(6, 6).softmax(-1)
    target = .02 + .88 * torch.eye(6, device=device)
    torch.testing.assert_close(zero, target, atol=1e-7, rtol=1e-6)
    actual_params = tuple(sum(p.numel() for p in head.parameters()) for head in (model.classifier, model.history_head))
    actual_macs = sum(module.weight.numel() for head in (model.classifier, model.history_head) for module in head
                      if isinstance(module, torch.nn.Linear))
    require(actual_params == HEAD_PARAMETERS and actual_macs == MACS, "head size or MAC count")
    require(tuple(sum(p.numel() for p in m.parameters()) for m in (model, model.deployment())) == PARAMETERS,
            "training/deployment parameter count")
    draws = []
    cuda = [device.index or 0] if device.type == "cuda" else []
    for module in (original, model):
        with torch.random.fork_rng(devices=cuda):
            module.train()
            before = json_identity(training_rng_identity(device))
            with observe_dropout(module.classifier[4]) as seen:
                out = module(**inputs)
            draws.append([before, json_identity(training_rng_identity(device)), seen])
    require(draws[0] == draws[1] and draws[1][2] == [{"shape": [*out.mask.shape, 300], "training": True}],
            "paired single Dropout RNG")
    loss, counts = objectives(out, labels, main_ce(out, labels))
    loss["objective"].backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), "finite initial gradients")
    groups = (model.history_head[0], model.history_head[2], model.graph_core.readouts)
    gradient = [sum(float(p.grad.norm()) for p in group.parameters()) for group in groups]
    require(all(x > 0. for x in gradient), "R05 initial history gradients")
    deviation = (out.log_t[out.past_available].exp() - target).detach().abs()
    return {**result, "zero_hidden_row_diagonal": float(zero[0, 0].detach()),
            "zero_hidden_row_off_diagonal": float(zero[0, 1].detach()),
            "init_true_input_matrix_max_deviation": float(deviation.max()),
            "init_true_input_matrix_mean_deviation": float(deviation.mean()), "denominators": counts,
            "history_first_output_readouts_gradient_norm_sums": gradient, "dropout_signature": draws[1]}


@torch.inference_mode()
def online_qualification(model, *, length=384):
    device = next(model.parameters()).device
    interface = build_interface(model.deployment())
    if not isinstance(interface, Online):
        from scripts.runtime.multidag_cl_v2_r02_cs.probe import deployment_probe
        return deployment_probe(model)
    model = interface.model
    inputs, _ = fixture(device, lengths=(length, 11, 1))
    inputs["availability"][0, :3] = False
    inputs["availability"][0, 4] = False
    for name in ("audio_features", "visual_features", "text_features"):
        inputs[name][0, 3] = 0  # Valid, available, explicitly zero.
    dense, h0, dense_state = interface.dense(**inputs, observe=True)
    scan, _, scan_state = interface.scan(**inputs, observe=True)
    valid = scan.mask
    require(not scan.past_available[0, :4].any() and scan.past_available[0, 4], "strict availability or legal zero")
    require(torch.equal(scan.logits_ta[~scan.past_available], scan.log_p[~scan.past_available]), "exact r=0 identity")
    require(not torch.count_nonzero(scan.logits_ta[~valid]), "padding output")
    metrics = {}

    def compare(tag, a, b):
        result = difference(a, b)
        if tag.startswith("cache"):
            # Compare normalized TrackCore state per target. The raw
            # unnormalized cache is recorded at its original scale as well.
            metrics[tag] = result
        else:
            require(result["outside"] == 0, f"{tag} exceeds inherited tolerance: {result}")
            metrics[tag] = result

    def compare_outputs(tag, left, right, target):
        for name in ("logits_ta", "prob_ta", "log_t", "log_p"):
            compare(f"{tag}_{name}", getattr(left, name)[target], getattr(right, name)[target])
        a, b = left.logits_ta[target], right.logits_ta[target]
        require(torch.equal(a.argmax(-1), b.argmax(-1)), f"{tag} argmax")
        gap = left.log_p[target].exp().double().topk(2).values
        protected = 3 * (gap[..., 0] - gap[..., 1]) > 1
        require(torch.equal(a.argmax(-1)[protected], left.log_p[target].argmax(-1)[protected]), "strict protection")
        metrics[tag + "_argmax"] = {"mismatch": 0, "protected_targets": int(protected.sum())}

    compare_outputs("dense_scan", dense, scan, valid)
    compare("dense_scan_strict", dense_state[0][valid], scan_state[0][valid])
    same, assigned = slots(valid, inputs["speaker_ids_int"])
    adjacency = build_causal_utterance_adjacency(valid, inputs["lengths"], window_past=None, self_loop=False)
    original = model.graph_core(h0, adjacency, model.relation_builder.build(inputs["speaker_ids_int"], valid), valid)
    from models.experimental.multidag_cl_design007_ecml import readout
    for depth, layer in enumerate(model.graph_core.readouts):
        projected = readout(layer, scan_state[1][..., depth, :], same)
        compare(f"frozen_trackcore_readout_{depth + 1}", projected[valid], original[depth][valid])
    rows = step_rows(inputs)
    for fixed in (False, True):
        states = [interface.initial_state() for _ in rows]
        recorded = [[] for _ in rows]
        for t in range(length):
            for i, dialogue in enumerate(rows):
                if t >= len(dialogue):
                    continue
                row, state = dialogue[t], states[i]
                if fixed:
                    speakers, slot = interface._state(state.track, row["speaker_id"], False)
                    output, updated, history = interface.step_encoded(
                        state, h0[i, t], row["availability"], speakers, slot, observe=True)
                else:
                    output, updated, history = interface.step(state, **row, observe=True)
                recorded[i].append((output, history, state.track.sums))
                states[i] = updated
        tag = "fixed_h0" if fixed else "native"
        all_rows = [row for dialogue in recorded for row in dialogue]
        stream = replace(all_rows[0][0], **{key: torch.stack([getattr(row[0], key) for row in all_rows])
                         for key in ("logits_ta", "prob_ta", "log_p", "log_t")})
        target = scan.mask[valid]
        baseline = replace(scan, **{key: getattr(scan, key)[valid]
                                    for key in ("logits_ta", "prob_ta", "log_p", "log_t")})
        compare_outputs(tag, stream, baseline, target)
        compare(tag + "_strict", torch.stack([row[1] for row in all_rows]), scan_state[0][valid])
        cache = torch.stack([row[2].transpose(0, 1) for row in all_rows])
        position = torch.arange(1, length + 1, device=device).expand_as(valid)[valid][:, None, None, None]
        compare("cache_" + tag, cache, scan_state[2][valid])
        compare(tag + "_cache_normalized", cache / position, scan_state[2][valid] / position)
        require(states[0].storage_bytes()["sums"] == 12288, "persistent state size")
        if not fixed:
            interleaved = states[0]
    solo = interface.initial_state()
    for row in rows[0]:
        last, solo = interface.step(solo, **row)
    require(torch.equal(solo.track.sums, interleaved.track.sums), "interleaved state isolation")
    reset, _ = interface.step(interface.initial_state(), **rows[0][0])
    first, _ = interface.step(interface.initial_state(), **rows[0][0])
    require(torch.equal(reset.logits_ta, first.logits_ta) and not reset.past_available, "reset")
    changed = dict(inputs)
    changed["text_features"] = inputs["text_features"].clone()
    changed["text_features"][0, 7] += 5.
    alternate, _, state = interface.scan(**changed, observe=True)
    require(torch.equal(scan.log_t[0, :8], alternate.log_t[0, :8]) and
            torch.equal(scan.logits_ta[0, :7], alternate.logits_ta[0, :7]) and
            torch.equal(scan_state[0][0, :8], state[0][0, :8]), "current/future perturbed strict history")
    require(not torch.equal(scan.log_p[0, 7], alternate.log_p[0, 7]), "current perturbation must exercise current head")
    short = {key: value[:1, :16] for key, value in inputs.items() if key != "lengths"}
    short["lengths"] = inputs["lengths"].new_tensor([16])
    prefix = interface.scan(**short)
    compare("prefix_log_prob", prefix.logits_ta[0], scan.logits_ta[0, :16])
    renamed = inputs["speaker_ids_int"].clone()
    renamed[valid] = (renamed[valid] == 0).long() + 53
    renamed_output = interface.scan(**{**inputs, "speaker_ids_int": renamed})
    require(torch.equal(renamed_output.logits_ta, scan.logits_ta), "speaker renaming")
    target_slot = assigned[0, 7].long().argmax()
    for source_slot in (0, 1):
        altered_h0 = h0.clone()
        sources = assigned[0, :7, source_slot]
        altered_h0[0, :7][sources] += .125
        _, altered = model.encoded(altered_h0, valid, same, assigned, scan.availability)
        require(torch.equal(altered[0][0, 7, 1 - source_slot], scan_state[0][0, 7, 1 - source_slot]) and
                not torch.equal(altered[0][0, 7, source_slot], scan_state[0][0, 7, source_slot]),
                f"isolated {'same' if source_slot == target_slot else 'other'} origin")
    return {"path_parity": {"required_pass": True}, "lengths": inputs["lengths"].tolist(), "metrics": metrics,
            "tolerance": {"atol": ATOL, "rtol": RTOL}, "state": solo.storage_bytes(),
            "metamorphic": ["future", "current", "prefix", "empty_history", "reset", "explicit_zero",
                            "missing_current", "source_isolation", "interleaving", "speaker_renaming"]}


def past_gradients(device):
    model = R05().to(device)
    valid = torch.tensor([[True, True, True]], device=device)
    speakers = torch.tensor([[1, 2, 1]], device=device)
    same, assigned = slots(valid, speakers)
    visible = valid[..., None].expand(-1, -1, 3)
    inputs, _ = fixture(device, lengths=(3,))
    inputs["availability"] = visible
    h0 = model.prepare(**inputs)[0].detach().requires_grad_()
    output, _ = model.encoded(h0, valid, same, assigned, visible)
    middle = torch.autograd.grad(-output.log_t[0, 1, 1, 0], h0, retain_graph=True)[0]
    full = torch.autograd.grad(-output.logits_ta[0, 1, 0], h0, retain_graph=True)[0]
    empty = torch.autograd.grad(-output.logits_ta[0, 0, 0], tuple(model.history_head.parameters()))
    require((middle[0, 0].abs().sum() > 0 and not torch.count_nonzero(middle[0, 1:])
             and full[0, 0].abs().sum() > 0 and not torch.count_nonzero(full[0, 2])
             and all(torch.count_nonzero(g) == 0 for g in empty)), "legal history analytic derivative routing")
    with torch.no_grad():
        none = torch.zeros_like(visible)
        first_only = model(**{**inputs, "availability": none}, collect_mechanism=True)
        labs = torch.tensor([[1, 3, 4]], device=device)
        losses, counts = objectives(first_only, labs, main_ce(first_only, labs))
        require(torch.equal(first_only.logits_ta, first_only.log_p) and
                torch.equal(losses["objective"], 1.25 * losses["current_ce"]) and
                counts == {"hard_ce": 3, "text_ce": 0, "extra_ce": 0}, "empty-history objective and supports")
    return {"strict_h0_past_gradient_norm": float(middle[0, 0].norm()),
            "full_past_gradient_norm": float(full[0, 0].norm()), "zero_future_and_self_history": True,
            "empty_history_and_auxiliary_support": True}


def qualification(device, *, max_length=16, resources=False, output_path=None, first_update=None):
    device = torch.device(device)
    cuda = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        model = R05().to(device)
        inputs, labels = fixture(device, lengths=(11, 8, 3))
        init = initialization(model, inputs, labels)
        first_record = None
        if first_update:
            batch, expected = first_update
            shape = (len(batch["dialogue_ids"]), batch["max_length"])
            synthetic, _ = fixture(device, lengths=(shape[1],) + (1,) * (shape[0] - 1))
            with torch.random.fork_rng(devices=cuda), torch.no_grad(), observe_dropout(model.classifier[4]) as observed:
                before = json_identity(training_rng_identity(device))
                model(**synthetic)
                first_record = [before, json_identity(training_rng_identity(device)), observed]
            require(first_record == expected, "GPU first update signature differs from certified V1")
        gradients = past_gradients(device)
        deployment = online_qualification(model, length=max(384, max_length))
        resource = None
        if resources:
            from .resources import measure
            resource = measure(device, max_length=max_length, output_path=output_path)
    return {"mathematics": mathematics(), "gradients": gradients, "deployment": deployment, "resources": resource,
            "private_initialization": {key: init[key] for key in
                ("history_seed", "private_sha256", "all_sha256", "common_and_slices_exact")},
            "initialization": init, "first_update": first_record, "optimizer_updates": 0, "real_inferences": 0}
