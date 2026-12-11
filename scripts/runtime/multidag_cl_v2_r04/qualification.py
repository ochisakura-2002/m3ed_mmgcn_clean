"""Independent R04 reference, autograd and CHAIN04 deployment evidence."""

from dataclasses import fields, replace
from math import sqrt

import torch
from torch.nn import functional as F

from models.experimental.multidag_cl_design007_ecml import ATOL, RTOL
from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from models.experimental.v2_r04.model import J_NAMES, NEW_NAMES, PARAMETERS, P_NAMES, PRIVATE_SEED, R04
from models.multidag_cl.graph_core_variants.common import row_operator
from scripts.runtime.multidag_cl_chain04.checks import compare_paths, difference, fixed_h0, step_rows
from scripts.runtime.multidag_cl_chain04.integration import FEATURES, MAX_ID
from scripts.runtime.multidag_cl_chain04.synthetic import fixture, rejection
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy

from .online import build_interface
from .resources import measure
from .runtime import private_identity


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mixed_fixture(device):
    inputs, labels = fixture(device, lengths=(9, 7, 6))
    inputs["speaker_ids_int"][0] = torch.tensor([5, 5, MAX_ID, 5, MAX_ID, MAX_ID, 5, 5, MAX_ID], device=device)
    inputs["speaker_ids_int"][1, :7] = 42
    inputs["availability"][0] = inputs["availability"].new_tensor([
        [1, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 0, 0], [0, 1, 1], [1, 0, 1], [0, 0, 1], [1, 0, 1]])
    return inputs, labels


@torch.no_grad()
def independent_reference(model, original, inputs):
    # The oracle walks each chronological utterance and every private block.
    # It never calls a production prefix, condition or classifier helper.
    encoded = original.layer_states[0].double()
    representations = original.h_ta.double()
    weight = {name: getattr(model, name).double() for name in NEW_NAMES}
    layers = [(model.classifier[i].weight.double(), model.classifier[i].bias.double()) for i in (0, 2, 5)]
    expected = {f.name: torch.zeros_like(getattr(original.condition, f.name),
                dtype=torch.float64 if getattr(original.condition, f.name).is_floating_point()
                else getattr(original.condition, f.name).dtype) for f in fields(original.condition)}
    logits = original.logits_ta.double().new_zeros(original.logits_ta.shape)

    def affine(vector, matrix, bias=None):
        result = (matrix * vector).sum(-1)
        return result if bias is None else result + bias

    for b, length in enumerate(inputs["lengths"].tolist()):
        seen = []
        totals = encoded.new_zeros((2, 320))
        counts = inputs["lengths"].new_zeros((2, 3))
        for t in range(length):
            speaker = int(inputs["speaker_ids_int"][b, t])
            if speaker not in seen:
                seen.append(speaker)
            same = seen.index(speaker)
            other = 1 - same
            current = encoded[b, t]
            visible = original.availability[b, t]
            delta, foreign = encoded.new_zeros(320), encoded.new_zeros(320)
            expected["sums"][b, t], expected["counts"][b, t] = totals, counts
            for modality, block in enumerate((slice(0, 96), slice(96, 160), slice(160, 320))):
                for slot in (0, 1):
                    n = int(counts[slot, modality])
                    if n:
                        expected["means"][b, t, slot, block] = totals[slot, block] / n
                if visible[modality] and counts[same, modality]:
                    expected["same_support"][b, t, modality] = True
                    delta[block] = current[block] - expected["means"][b, t, same, block]
                if counts[other, modality]:
                    expected["other_support"][b, t, modality] = True
                    foreign[block] = expected["means"][b, t, other, block]
                if visible[modality]:
                    totals[same, block] += current[block]
                    counts[same, modality] += 1
            u = affine(current, weight["P_C"]).tanh()
            d = affine(delta, weight["P_S"]).tanh()
            e = affine(foreign, weight["P_O"]).tanh()
            q_s = u * d
            q_o = (u * e + q_s * e) / 2
            inj_s, inj_o = affine(q_s, weight["J_S"]), affine(q_o, weight["J_O"])
            values = dict(delta=delta, other=foreign, u=u, d=d, e=e, q_s=q_s, q_o=q_o, injection_s=inj_s, injection_o=inj_o)
            for name, value in values.items():
                expected[name][b, t] = value
            base = affine(affine(representations[b, t], *layers[0]).relu(), *layers[1])
            logits[b, t] = affine((base + inj_s + inj_o).relu(), *layers[2])
    return expected, logits


@torch.no_grad()
def nonzero_j(model):
    generator = torch.Generator(device="cpu").manual_seed(17)
    for name in J_NAMES:
        parameter = getattr(model, name)
        values = torch.empty(parameter.shape, dtype=torch.float32, device="cpu").uniform_(-.08, .08, generator=generator)
        parameter.copy_(values)
    return model


def numerical_qualification(device):
    inputs, _ = mixed_fixture(device)
    model = nonzero_j(R04().to(device)).eval()
    with torch.inference_mode():
        actual = model(**inputs)
        expected, logits = independent_reference(model, actual, inputs)
        comparisons = {}
        for name, ref in expected.items():
            value = getattr(actual.condition, name)
            comparisons[name] = difference(value, ref) if value.is_floating_point() else {"exact": torch.equal(value, ref)}
        comparisons["logits"] = difference(actual.logits_ta, logits)
        terms = actual.condition
        missing = ~actual.availability.any(-1)
        zero = {
            "same": not terms.delta[~terms.same_support.any(-1)].any() and not terms.d[~terms.same_support.any(-1)].any()
                    and not terms.q_s[~terms.same_support.any(-1)].any(),
            "other": not terms.other[~terms.other_support.any(-1)].any() and not terms.e[~terms.other_support.any(-1)].any()
                     and not terms.q_o[~terms.other_support.any(-1)].any(),
            "all_missing": not actual.layer_states[0][missing].any() and not terms.u[missing].any()
                           and not terms.q_s[missing].any() and not terms.q_o[missing].any(),
            "padding": not actual.logits_ta[~actual.mask].any() and not terms.counts[~actual.mask].any(),
        }
    require(all(row.get("exact", row.get("outside") == 0) for row in comparisons.values()) and all(zero.values()),
            f"R04 independent FP64 reference differs: {comparisons}, zero={zero}")
    return {"comparisons": comparisons, "zero_support": zero}


def mixed_derivatives(device):
    model = R04().to(device).double()
    with torch.no_grad():
        for name in P_NAMES:
            parameter = getattr(model, name)
            parameter.zero_()
            parameter[0, 0] = 1
    x, y, w = torch.zeros(3, device=device, dtype=torch.float64, requires_grad=True).unbind()
    current = F.pad(x.view(1), (0, 383))
    delta = F.pad((x - y).view(1), (0, 319))
    other = F.pad(w.view(1), (0, 319))
    *_, q_s, q_o = model.interactions_from(current, delta, other)
    dx = torch.autograd.grad(q_s[0], x, create_graph=True, retain_graph=True)[0]
    dxy = torch.autograd.grad(dx, y, retain_graph=True)[0]
    dx = torch.autograd.grad(q_o[0], x, create_graph=True, retain_graph=True)[0]
    dxyw = torch.autograd.grad(torch.autograd.grad(dx, y, create_graph=True)[0], w)[0]
    evidence = {"current_same": float(dxy), "current_same_other": float(dxyw), "analytic": [-1.0, -.5]}
    require([evidence["current_same"], evidence["current_same_other"]] == evidence["analytic"], "R04 mixed derivatives differ")
    return evidence


def source_gradients(device):
    inputs, _ = mixed_fixture(device)
    for key in FEATURES:
        inputs[key].requires_grad_()
    output = nonzero_j(R04().to(device)).eval()(**inputs)
    results = {}
    for name, allowed in (("injection_s", {0, 1, 3}), ("injection_o", {0, 1, 2, 3})):
        term = getattr(output.condition, name)[0, 3].square().sum()
        grads = torch.autograd.grad(term, tuple(inputs[name] for name in FEATURES), retain_graph=True)
        norms = sum(g.double().norm(dim=-1) for g in grads)
        actual = {i for i, value in enumerate(norms[0]) if value > 0}
        require(actual == allowed and not norms[1:].any(), f"R04 direct source gradient differs for {name}: {actual}")
        for idx, grad in enumerate(grads):
            require(not grad[~output.availability[..., idx]].any(), "an invisible modality received R04 source gradient")
        results[name] = {"allowed_and_observed": sorted(actual), "future_padding_other_dialogue_max": 0.0,
                         "norm_by_target_dialogue_position": norms[0].tolist()}
    return results


def initial_gradients(device):
    inputs, labels = mixed_fixture(device)
    devices = [device.index or 0] if device.type == "cuda" else []
    rng = training_rng_identity(device)
    v1 = DeepIntegrated003(PRODUCT).to(device).train()
    r04 = R04().to(device).train()
    common = dict(v1.named_parameters())
    candidate = dict(r04.named_parameters())
    require(set(candidate) - set(common) == set(NEW_NAMES) and all(torch.equal(v, candidate[k]) for k, v in common.items())
            and training_rng_identity(device) == rng, "R04 constructor changed common tensors or RNG")
    generator = torch.Generator(device="cpu").manual_seed(PRIVATE_SEED)
    for name, width in zip(P_NAMES, (384, 320, 320)):
        expected = torch.empty((32, width), device="cpu", dtype=torch.float32).uniform_(-1 / sqrt(width), 1 / sqrt(width), generator=generator)
        require(torch.equal(candidate[name].detach().cpu(), expected), "R04 private init order or values differ")
    require(all(not candidate[name].any() for name in J_NAMES), "R04 J matrices must be exactly zero")
    results = []
    for model in (v1, r04):
        with torch.random.fork_rng(devices=devices):
            with observe_dropout(model.classifier[4]) as calls:
                output = model(**inputs)
            ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
            losses, counts = objectives(output, labels, ce)
            losses["objective"].backward()
            results.append((output.logits_ta.detach(), {k: float(v.detach()) for k, v in losses.items()}, counts,
                            [json_identity(rng), json_identity(training_rng_identity(device)), calls]))
    off, on = results
    require(torch.equal(off[0], on[0]) and off[1:] == on[1:] and all(
        torch.equal(p.grad, candidate[k].grad) for k, p in common.items()), "R04 initial V1 parity differs before clipping")
    require(training_rng_identity(device) == rng, "R04 first-update Dropout signature differs")
    norms = {name: float(candidate[name].grad.norm()) for name in NEW_NAMES}
    require(all(norms[name] == 0 for name in P_NAMES) and all(norms[name] > 0 for name in J_NAMES),
            "R04 first update should only learn the injection matrices")
    with torch.no_grad():
        for name in J_NAMES:
            candidate[name].add_(candidate[name].grad, alpha=-.1)
    second_norms = {}
    for name, source in (("after_j", inputs), ("no_history", {**inputs, "availability": torch.zeros_like(inputs["availability"])})):
        if name == "no_history":
            # One valid turn per dialogue with a visible current and no past.
            source = {k: v[:, :1] for k, v in inputs.items() if k != "lengths"}
            source["lengths"] = torch.ones_like(inputs["lengths"])
            source["availability"] = torch.ones_like(inputs["availability"][:, :1])
        model = r04
        model.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=devices):
            output = model(**source)
            gold = labels[:, :output.mask.size(1)]
            ce = masked_cross_entropy(output.logits_ta, gold, output.mask)[0]
            objectives(output, gold, ce)[0]["objective"].backward()
        second_norms[name] = {key: float(candidate[key].grad.norm()) for key in NEW_NAMES}
    require(all(second_norms["after_j"][name] > 0 for name in P_NAMES) and not any(second_norms["no_history"].values()),
            "R04 P gradient after a J update or zero-history gradient differs")
    return {"shared_parameters": len(common), "logits_bitwise": True, "l0_bitwise": True, "shared_preclip_gradients_bitwise": True,
            "first_gradient_norms": norms, **second_norms, "rng": on[3], "rng_preserved": True}


def historical_rng_signature(device, batch, expected):
    rows, length = len(batch["dialogue_ids"]), batch["max_length"]
    inputs, _ = fixture(device, lengths=(length,) + (1,) * (rows - 1))
    inputs.pop("availability")
    devices = [device.index or 0] if device.type == "cuda" else []
    outputs = []
    for model in (DeepIntegrated003(PRODUCT), R04()):
        model = model.to(device).train()
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            before = json_identity(training_rng_identity(device))
            with observe_dropout(model.classifier[4]) as calls:
                outputs.append(model(**inputs).logits_ta)
            after = json_identity(training_rng_identity(device))
            require([before, after, calls] == expected, "R04 padded first-update RNG differs from certified V1")
    require(torch.equal(*outputs), "R04 padded initial FULL logits differ from V1")
    return {"signature": expected, "batch_shape": [rows, length], "logits_bitwise": True}


def fixed_r04_h0(interface, inputs, dense, reference):
    valid, first, assigned, visible = interface._batch(inputs, True)
    h0 = reference.h0
    scan, scan_view = interface._scan_encoded(h0, valid, first, assigned, visible, inputs["speaker_ids_int"],
                                              inputs["lengths"], observe=True)
    logits, mixed, history, coefficient = (torch.zeros_like(t) for t in (
        dense.logits_ta, reference.track_states, reference.strict_history, reference.current_coeff))
    for b, rows in enumerate(step_rows(inputs)):
        state = interface.initial_state(track_support=True)
        for t, row in enumerate(rows):
            speakers, slot = interface._state(state.track, row["speaker_id"], True)
            logits[b, t], state, view = interface._step_encoded(state, h0[b, t], valid[b, t], visible[b, t], speakers, slot, observe=True)
            mixed[b, t], history[b, t], coefficient[b, t] = view.track_states, view.strict_history, view.current_coeff

    # Compare to the original Dense kernel and a separate FP64 strict-past
    # coefficient expansion of that kernel, as in the CHAIN04 fixed-h0 gate.
    kernel = row_operator(dense.adjacency, valid, self_terms=True).double()
    identity = torch.diag_embed(valid.double())
    source = h0.double().unsqueeze(-2) * assigned[..., None]
    weights, strict = identity, []
    for _ in interface.model.graph_core.readouts:
        weights = kernel @ weights + interface.model.graph_core.initial_residual * identity
        strict.append(torch.einsum("btj,bjsd->btsd", weights.tril(diagonal=-1), source))
    strict = torch.stack(strict, dim=3)
    return {name: difference(values, expected) for name, values, expected in (
        ("scan_mixed", scan_view.track_states, reference.track_states), ("step_mixed", mixed, reference.track_states),
        ("scan_direct_history", scan_view.strict_history, strict), ("step_direct_history", history, strict),
        ("scan_coefficient", scan_view.current_coeff, reference.current_coeff), ("step_coefficient", coefficient, reference.current_coeff),
        ("scan_logits", scan.logits_ta, dense.logits_ta), ("step_logits", logits, dense.logits_ta))}


@torch.inference_mode()
def online_qualification(model, *, length=128):
    device = next(model.parameters()).device
    dense = build_interface(model.eval())
    online = build_interface(model.deployment())
    inputs, _ = fixture(device, lengths=(length, 13, 6) if length >= 13 else (length, 5, 3))
    inputs["speaker_ids_int"][1, inputs["attention_mask"][1]] = 24
    base, logits = compare_paths(dense, online, inputs)
    output, view = dense.dense(**inputs, observe=True)
    fixed = fixed_r04_h0(online, inputs, output, view) if isinstance(model, R04) else fixed_h0(online, inputs)
    _, scanned = online.scan(**inputs, observe=True)
    values, observations = step_rows(inputs), []
    for rows in values:
        state = online.initial_state(track_support=True)
        series = []
        for row in rows:
            out, state, obs = online.step(state, **row, observe=True)
            series.append((out, obs))
        observations.extend(obs for _, obs in series)
    mask = output.mask
    extras = {}
    for name, online_view in (("scan", scanned), ("step", None)):
        def get(field):
            if online_view is not None:
                return field(online_view)[mask]
            return torch.stack([field(obs) for obs in observations])

        baseline = logits["dense"][mask]
        top = baseline.topk(2, dim=-1).values
        margin = top.diff().abs().squeeze(-1)
        error = (logits[name][mask] - baseline).abs().amax(-1)
        extras[name] = {"near_tie_at_combined_tolerance": int((margin <= 2 * ATOL + RTOL * top.abs().sum(-1)).sum()),
                        "near_tie_under_2x_observed_error": int((margin <= 2 * error).sum()),
                        "min_top2_gap": float(margin.min())}
        if isinstance(model, R04):
            extras[name]["cache"] = {f"C{i}": difference(get(lambda v: v.cache[..., i, :, :]), view.cache[mask][:, i])
                                     for i in range(4)}
            extras[name]["condition"] = {}
            for field in fields(view.condition):
                getter = lambda v: getattr(v.condition, field.name)
                actual, reference = get(getter), getter(view)[mask]
                extras[name]["condition"][field.name] = (difference(actual, reference) if actual.is_floating_point()
                                                           else {"exact": torch.equal(actual, reference)})
            require(all(row.get("exact", True) for row in extras[name]["condition"].values()), "R04 visible counts or support differ")

    boundary = 4
    future = {k: v.clone() for k, v in inputs.items()}
    for key in FEATURES:
        future[key][:, boundary:] *= -3
        future[key][1:] *= 2
    future["availability"][:, boundary:] = False
    renamed = {**inputs, "speaker_ids_int": torch.where(mask, MAX_ID - inputs["speaker_ids_int"], -1)}
    prefix = {**{k: v[:1, :boundary] for k, v in inputs.items() if k != "lengths"},
              "lengths": inputs["lengths"].new_tensor([boundary])}
    domain = {}
    for name in ("dense", "scan"):
        call = getattr(online, name)
        ref = logits[name]
        domain[name] = {"future_and_other_dialogue": difference(call(**future).logits_ta[:1, :boundary], ref[:1, :boundary]),
                        "prefix": difference(call(**prefix).logits_ta, ref[:1, :boundary]),
                        "speaker_rename": difference(call(**renamed).logits_ta, ref)}
    reset = [online.initial_state() for _ in values[:2]]
    step_rows_renamed = step_rows(renamed)
    for t in range(5):
        for b, state in enumerate(reset):
            got, reset[b] = online.step(state, **step_rows_renamed[b][t])
            require(torch.equal(got, logits["step"][b, t]), "R04 Step rename, reset or interleaving differs")
    invalid_ids = inputs["speaker_ids_int"].clone()
    invalid_ids[0, 2] = 7
    domain["rejections"] = {"third_dense": rejection(lambda: dense.dense(**{**inputs, "speaker_ids_int": invalid_ids})),
                            "third_scan": rejection(lambda: online.scan(**{**inputs, "speaker_ids_int": invalid_ids})),
                            "third_step": rejection(lambda: online.step(reset[0], **{**values[0][0], "speaker_id": 7})),
                            "negative": rejection(lambda: online.step(reset[0], **{**values[0][0], "speaker_id": -1}))}
    if isinstance(model, R04):
        state = reset[0]
        blank = {**step_rows_renamed[0][0], "availability": torch.zeros_like(values[0][0]["availability"])}
        _, advanced, obs = online.step(online.initial_state(track_support=True), **blank, observe=True)
        require(advanced.track.count == 1 and not advanced.counts.any() and not obs.h0.any(), "all-missing valid R04 turn must advance")
        _, advanced = online.step(state, **blank)
        require(advanced.track.count == state.track.count + 1 and torch.equal(advanced.counts, state.counts)
                and torch.equal(advanced.track.sums[0], state.track.sums[0])
                and not torch.equal(advanced.track.sums[1:], state.track.sums[1:]), "all-missing R04 turn changed C0 or skipped propagation")
        domain["rejections"]["negative_counts"] = rejection(lambda: online.step(replace(state, counts=-state.counts), **blank))
        domain["persistent_numeric_bytes"] = state.storage_bytes()["sums"] + state.storage_bytes()["modality_counts"]
        require(domain["persistent_numeric_bytes"] == 12336, "R04 stores more than C0-C3 and six counters")
    require(base["required_pass"] and all(not row["outside"] for row in fixed.values())
            and all(not row["outside"] for name in ("dense", "scan") for row in domain[name].values()),
            f"R04 mandatory CHAIN04 output or causality failed: {base}, {domain}, fixed h0={fixed}")
    return {"path_parity": base, "fixed_h0": fixed, "source_and_cache": extras, "domain": domain, "length": length,
            "tolerance": {"atol": ATOL, "rtol": RTOL}, "step_interleaved_and_reset_exact": True}


def qualification(device, *, max_length=16, resources=False, output_path=None, first_update=None):
    historical = historical_rng_signature(device, *first_update) if first_update is not None else None
    initial = initial_gradients(device)
    deployed = nonzero_j(R04().to(device)).eval()
    expected = (sum(p.numel() for p in deployed.parameters()), sum(p.numel() for p in deployed.deployment().parameters()))
    require(expected == PARAMETERS, "unexpected R04 resources")
    return {"mathematics": numerical_qualification(device), "mixed_derivatives": mixed_derivatives(device),
            "source_gradients": source_gradients(device), "initial_gradients": initial, "first_update": historical,
            "private_initialization": private_identity(R04()), "parameters": list(expected),
            "deployment": online_qualification(deployed, length=max(128, max_length)),
            "resources": measure(device, max_length=max_length, output_path=output_path) if resources else None,
            "optimizer_updates": 0, "real_inferences": 0}
