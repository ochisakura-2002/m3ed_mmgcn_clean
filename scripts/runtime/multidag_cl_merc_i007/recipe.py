"""Frozen I007.1 scalar schedules, objectives and update evidence."""

from math import cos, fsum, isclose, isfinite, pi, sqrt

import torch

from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy


def recipe(arm, s, n):
    if arm not in ("V1-R", "V1-N", "V1-LS", "P-R", "A-N", "B-N", "C-N"):
        raise ValueError("Unknown I007 arm")
    if type(s) is not int or not 1 <= s <= 210 or type(n) is not int or n < 1:
        raise ValueError("Invalid I007 update or target count")
    name = arm.rsplit("-", 1)[1]
    cosine = (1 + cos(pi * max(0, s - 70) / 140)) / 2
    ramp = min(1.0, max(0.0, (s - 35) / 35))
    if name == "R":
        aux = .025 + .075 * cosine
        phase = "flat" if s <= 70 else "cosine"
    elif name == "N":
        aux = .05 if s >= 70 else .25 - .20 * ramp
        phase = "early" if s <= 35 else "ramp" if s <= 70 else "late"
    else:
        aux, phase = .1, "constant"
    return {
        "recipe": name, "phase": phase, "aux_weight": aux,
        "lr": .0005 if name == "LS" else .0005 * (.05 + .95 * cosine),
        "gamma": .2 + .8 * ramp if arm == "A-N" else None,
        "backward_scale": n / 690 if name == "N" else 1.0,
    }


def coefficients(schedule):
    auxiliary = {key: schedule["aux_weight"] for key in ("text_ce", "extra_ce")}
    name = schedule["recipe"]
    if name == "R":
        return {"hard_ce": 1.0, "center_sq": .005, "local_ce": .15, **auxiliary}
    if name == "N":
        return {"hard_ce": 1.0, "margin6": .04, **auxiliary}
    if name == "LS":
        return {"smooth_ce": 1.0, **auxiliary}
    raise ValueError("Unknown I007 recipe")


def h0_only(model, output):
    x = output.layer_states[0]
    joined = torch.cat((x, x.new_zeros((*x.shape[:-1], 4 * x.shape[-1]))), dim=-1)
    for index in (0, 1, 2, 3, 5):
        joined = model.classifier[index](joined)
    return joined.masked_fill(~output.mask[..., None], 0)


def overflow_fields(n, counts=None):
    names = ("overflow_rows", "overflow_coordinates", "overflow_true")
    values = (None,) * len(names) if counts is None else counts
    fields = dict(zip(names, values))
    for name, value in zip(names, values):
        denominator = 6 * n if name == "overflow_coordinates" else n
        fields[f"{name}_ratio"] = None if value is None else value / denominator
    return fields


def objective(arm, step, model, output, labels, hard_ce):
    mask = output.mask
    logits = output.logits_ta
    targets = labels[mask]
    z = logits[mask]
    n = z.shape[0]
    schedule = recipe(arm, step, n)
    if set(output.auxiliary) != {"T", "AV"}:
        raise ValueError("I007 optimization requires both auxiliary logits")
    losses = {"hard_ce": hard_ce}
    for key, head in (("text_ce", "T"), ("extra_ce", "AV")):
        losses[key], count = masked_cross_entropy(output.auxiliary[head], labels, mask)
        if count != n:
            raise ValueError("Auxiliary target population differs")
    overflows = None
    if schedule["recipe"] == "R":
        local = h0_only(model, output) if arm == "V1-R" else output.readout_components["z_L"]
        losses["local_ce"], _ = masked_cross_entropy(local, labels, mask)
        losses["center_sq"] = (z - z.mean(-1, keepdim=True)).square().sum(-1).mean()
    elif schedule["recipe"] == "N":
        excess = z.amax(-1, keepdim=True) - z - 6
        losses["margin6"] = excess.relu().mean()
        active = excess.detach() > 0
        overflows = (int(active.any(-1).sum()), int(active.sum()),
                     int(active.gather(1, targets[:, None]).sum()))
    else:
        losses["smooth_ce"], _ = masked_cross_entropy(logits, labels, mask, label_smoothing=.1)
    denominators = dict.fromkeys(losses, n)
    weights = coefficients(schedule)
    weighted = {f"weighted_{key}": weight * losses[key] for key, weight in weights.items()}
    raw = sum(weighted.values())
    backward = raw * schedule["backward_scale"]
    losses.update(weighted, raw_objective=raw, objective=backward, backward_objective=backward)
    if (any(value.shape != () or value.dtype != torch.float32 for value in losses.values())
            or not torch.stack(tuple(losses.values())).isfinite().all()):
        raise ValueError("I007 loss must contain finite FP32 scalars")
    return losses, denominators, {**schedule, "coefficients": weights, **overflow_fields(n, overflows)}


def close(actual, expected, *, rel_tol=1e-6):
    if (type(actual) not in (int, float) or not isfinite(actual)
            or not isclose(actual, expected, abs_tol=1e-6, rel_tol=rel_tol)):
        raise ValueError(f"I007 numeric evidence mismatch: {actual} != {expected}")


def verify_step(arm, row):
    n = row["valid_targets"]
    schedule = recipe(arm, row["step"], n)
    weights = coefficients(schedule)
    base = {*weights, "hard_ce"}
    observed = set(row).intersection({
        "hard_ce", "text_ce", "extra_ce", "center_sq", "local_ce", "margin6", "smooth_ce",
    })
    if (base != observed or row["denominators"] != dict.fromkeys(base, n)
            or any(type(value) is not int for value in row["denominators"].values())
            or any(row[key] != value for key, value in schedule.items())
            or row["coefficients"] != weights
            or any(type(row[key]) not in (int, float) or not isfinite(row[key]) or row[key] < 0 for key in base)):
        raise ValueError("I007 objectives, denominators or schedule differ")
    if {key.removeprefix("weighted_") for key in row if key.startswith("weighted_")} != set(weights):
        raise ValueError("I007 weighted objectives differ")
    counts = None
    if schedule["recipe"] == "N":
        counts = tuple(row[name] for name in ("overflow_rows", "overflow_coordinates", "overflow_true"))
        lines, cells, correct_class = counts
        if (any(type(count) is not int for count in counts)
                or not (0 <= correct_class <= lines <= n and lines <= cells <= 5 * lines)):
            raise ValueError("I007 overflow counts differ")
    if any(row[key] != value for key, value in overflow_fields(n, counts).items()):
        raise ValueError("I007 overflow rates differ")
    raw = fsum(row[key] * weight for key, weight in weights.items())
    for key, weight in weights.items():
        close(row[f"weighted_{key}"], row[key] * weight)
    close(row["raw_objective"], raw)
    close(row["backward_objective"], raw * schedule["backward_scale"])
    if row["backward_objective"] != row["objective"]:
        raise ValueError("I007 backward scalar differs from objective")
    norm = row["gradient_norm"]
    groups = row["gradient_groups"]
    if (not groups or any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in groups.values())
            or row["gradient_none"] != [] or row["clipped"] is not (norm > 5)):
        raise ValueError("I007 gradient evidence differs")
    close(norm, sqrt(fsum(value * value for value in groups.values())), rel_tol=2e-5)
    close(row["raw_gradient_norm"], norm / schedule["backward_scale"], rel_tol=2e-5)
    close(row["post_clip_norm"], norm * min(1., 5 / (norm + 1e-6)), rel_tol=2e-5)
    if any(type(row[k]) not in (int, float) or not isfinite(row[k]) or row[k] < 0
           for k in ("before_norm", "update_l2", "update_relative")):
        raise ValueError("Invalid measured displacement")
    close(row["update_relative"], row["update_l2"] / max(row["before_norm"], 1e-12))
    return row["backward_objective"] - raw * schedule["backward_scale"]
