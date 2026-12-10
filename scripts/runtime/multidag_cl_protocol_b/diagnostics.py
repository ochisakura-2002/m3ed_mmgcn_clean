"""Fixed-weight interventions using V1's causal operator and native availability."""

import torch

from models.multidag_cl.deep_integrated_003.model import BLOCKS, PRODUCT

MODALITIES = {"REMOVE_T": "AV", "REMOVE_A": "TV", "REMOVE_V": "TA"}
ATOL, RTOL = 8e-6, 3e-5


def slots(output, speakers):
    first = (speakers == speakers[:, :1]) & output.mask
    return first, torch.stack((first, output.mask & ~first), dim=1)


def split_history(model, output, speakers):
    """Return each depth's (absolute slots, current, same past, other past)."""
    first, affiliation = slots(output, speakers)
    h0 = output.layer_states[0]
    positions = torch.arange(1, h0.shape[1] + 1, device=h0.device, dtype=h0.dtype)
    diagonal = (positions.reciprocal()[None, :, None] * output.mask[..., None])
    initial = h0[:, None] * affiliation[..., None]
    messages, past, coefficient = initial, torch.zeros_like(initial), torch.ones_like(diagonal)
    zero = torch.zeros_like(h0)
    result = []
    for readout in model.graph_core.readouts:
        prefix = torch.cat((torch.zeros_like(messages[:, :, :1]),
                            messages.cumsum(dim=2)[:, :, :-1]), dim=2)
        past = (prefix + past) * diagonal[:, None]
        coefficient = diagonal * coefficient + model.graph_core.initial_residual
        messages = past + coefficient[:, None] * initial
        same = torch.where(first[..., None], past[:, 0], past[:, 1])
        other = torch.where(first[..., None], past[:, 1], past[:, 0])
        result.append((messages, readout(torch.cat((coefficient * h0, zero), -1)),
                       readout(torch.cat((same, zero), -1)), readout(torch.cat((zero, other), -1))))
    return result


def reference_history(model, output, speakers):
    """Independent FP64 matrix polynomial, attributing each source column."""
    h0 = output.layer_states[0].double()
    mask = output.mask
    valid = mask[:, :, None] & mask[:, None, :]
    t = h0.shape[1]
    eye = torch.eye(t, device=h0.device, dtype=h0.dtype)
    k = (valid & (output.adjacency | eye.bool())).double()
    k = k / k.sum(-1, keepdim=True).clamp_min(1)
    same = speakers[:, :, None] == speakers[:, None, :]
    first = speakers == speakers[:, :1]
    power = eye.expand(h0.shape[0], -1, -1)
    residual_sum = torch.zeros_like(power)
    result = []
    for readout in model.graph_core.readouts:
        residual_sum = residual_sum + power
        power = k @ power
        weights = (power + model.graph_core.initial_residual * residual_sum) * valid
        current = weights.diagonal(dim1=-2, dim2=-1)[..., None] * h0
        same_past = (weights * (same & ~eye.bool())) @ h0
        other_past = (weights * ~same) @ h0
        own = current + same_past
        absolute = torch.stack((torch.where(first[..., None], own, other_past),
                                torch.where(first[..., None], other_past, own)), dim=1)
        left, right = readout.weight.double().chunk(2, dim=1)
        result.append((absolute, current @ left.T, same_past @ left.T, other_past @ right.T))
    return result


def history_views(model, full, split):
    h0 = full.layer_states[0]
    current, same, other = zip(*(parts[1:] for parts in split))

    def classify(layers):
        representation = torch.cat((h0, *layers), dim=-1)
        return model.classifier(representation) * full.mask[..., None]

    return {"REMOVE_ALL_STRICT_PAST": classify(current),
            "REMOVE_SAME_STRICT_PAST": classify([a + c for a, c in zip(current, other)]),
            "REMOVE_OTHER_STRICT_PAST": classify([a + b for a, b in zip(current, same)])}


def require_frozen_eval(model):
    if model.arm != PRODUCT or any(module.training for module in model.modules()):
        raise ValueError("diagnostic requires frozen P-Track in eval mode")


@torch.no_grad()
def intervention_logits(model, inputs):
    require_frozen_eval(model)
    full = model(**inputs)
    decomposition = split_history(model, full, inputs["speaker_ids_int"])
    reconstructed = torch.cat((full.layer_states[0], *(a + b + c for _, a, b, c in decomposition)), -1)
    torch.testing.assert_close(reconstructed, full.h_ta, atol=ATOL, rtol=RTOL)
    return {"FULL": full.logits_ta, **history_views(model, full, decomposition),
            **{key: model(**inputs, active_modalities=mask).logits_ta for key, mask in MODALITIES.items()}}


@torch.no_grad()
def qualify(model, inputs):
    require_frozen_eval(model)
    full = model(**inputs)
    speakers = inputs["speaker_ids_int"]
    actual = split_history(model, full, speakers)
    ref = reference_history(model, full, speakers)
    errors, prediction_changes = {}, {}

    def compare(name, a, b):
        torch.testing.assert_close(a, b.to(a.dtype), atol=ATOL, rtol=RTOL)
        errors[name] = float((a - b).abs().max())

    valid = full.mask
    strictly_lower = torch.tril(torch.ones_like(full.adjacency), diagonal=-1)
    has_same = ((speakers[:, :, None] == speakers[:, None, :]) & full.adjacency).any(-1)
    has_other = ((speakers[:, :, None] != speakers[:, None, :]) & full.adjacency).any(-1)
    if not torch.equal(full.adjacency, strictly_lower & valid[:, :, None] & valid[:, None, :]):
        raise ValueError("V1 no longer uses the complete strict-past prefix")
    for depth, (parts, reference) in enumerate(zip(actual, ref), 1):
        for name, a, b in zip(("slots", "current", "same", "other"), parts, reference):
            compare(f"{name}_{depth}", a, b)
        compare(f"readout_sum_{depth}", sum(parts[1:]), full.layer_states[depth])
        if torch.count_nonzero(parts[2][~has_same]) or torch.count_nonzero(parts[3][~has_other]):
            raise ValueError("history leaked into a turn without that source")
    representation = torch.cat((full.layer_states[0], *(sum(parts[1:]) for parts in actual)), -1)
    compare("representation", representation, full.h_ta)
    rebuilt = model.classifier(representation) * valid[..., None]
    compare("full_logits", rebuilt, full.logits_ta)
    prediction_changes["full_reconstruction"] = int((rebuilt.argmax(-1)[valid] != full.logits_ta.argmax(-1)[valid]).sum())
    independent = history_views(model, full, [tuple(a.float() for a in part) for part in ref])
    for view, logits in history_views(model, full, actual).items():
        compare(view, logits, independent[view])
        prediction_changes[view] = int((logits.argmax(-1)[valid] != independent[view].argmax(-1)[valid]).sum())
    baseline = intervention_logits(model, inputs)
    for view, keep in MODALITIES.items():
        removed = view[-1]
        native = model(**inputs, active_modalities=keep)
        availability = valid[..., None] & valid.new_tensor([m in keep for m in BLOCKS])
        explicit = model(**inputs, availability=availability)
        compare(view + "_availability", native.logits_ta, explicit.logits_ta)
        compare(view + "_pipeline", baseline[view], explicit.logits_ta)
        if (torch.count_nonzero(native.encoded_modalities[removed]) or torch.count_nonzero(native.factors[removed])
                or any(torch.count_nonzero(native.interactions[p]) for p in ("TA", "TV") if removed in p)):
            raise ValueError("masked modality survived in a private or product path")
        remaining = [p for p in ("TA", "TV") if removed not in p]
        for pair in remaining:
            compare(view + "_" + pair, native.interactions[pair], full.interactions[pair])
        if not remaining and torch.count_nonzero(native.interactions["q"]):
            raise ValueError("combined interaction survived after removing both pairs")
    # Trim the longest dialogue to an early prefix and also change its legal suffix
    # inside the original padded batch. Compare every intervention under both tests.
    i = int(inputs["lengths"].argmax())
    cutoff = max(1, int(inputs["lengths"][i]) // 2)
    prefix = {k: v[i:i + 1, :cutoff].clone() for k, v in inputs.items() if k != "lengths"}
    prefix["lengths"] = inputs["lengths"].new_tensor([cutoff])
    future = {k: v.clone() for k, v in inputs.items()}
    end = int(inputs["lengths"][i])
    for k in ("text_features", "audio_features", "visual_features"):
        future[k][i, cutoff:end] *= -2
    actors = torch.unique(speakers[i, :end])
    if len(actors) == 2:
        suffix = speakers[i, cutoff:end]
        future["speaker_ids_int"][i, cutoff:end] = torch.where(suffix == actors[0], actors[1], actors[0])
    for tag, probes in (("prefix", prefix), ("future", future)):
        for view, logits in intervention_logits(model, probes).items():
            j = 0 if tag == "prefix" else i
            compare(tag + "_" + view, logits[j, :cutoff], baseline[view][i, :cutoff])
    return {"max_absolute_errors": errors, "reference_argmax_changes": prediction_changes,
            "atol": ATOL, "rtol": RTOL}
