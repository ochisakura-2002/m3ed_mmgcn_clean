"""Recompute committed I007 B-N analysis without inference or optimizer state."""

import csv
from itertools import groupby
from math import isfinite
import re

import numpy as np

from scripts.analysis.models.multidag_cl.co_design import evaluate_endpoint, migrations
from scripts.analysis.models.multidag_cl.merc_c004 import ENDPOINTS, prediction_csv, screen, slots
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import table
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector
from scripts.runtime.multidag_cl_merc_i007.recipe import verify_step
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import classification_report


ARM = "B-N"
PARAMETERS = (1718770, 1718182)
COST = (1715648, 1715072, 352)
KEYS = ("utterance_id", "dialogue_id", "position", "speaker", "slot", "true_label")
METRICS = ("accuracy", "weighted_f1", "macro_f1", "uar", "loss", "valid_target_count")
VIEWS = ("z00", "z01", "z10", "z11")
VARIANT_FIELDS = ("exists", "distance", "nearest_position", "valid_edges", "prior_n", "e_norm", "d_norm", "edge00", "edge01", "edge10")


def population_keys(rows):
    """Rebuild first-appearance slots for historical rows and verify candidate slots."""
    result = []
    for _, members in groupby(zip(rows, slots(rows)), lambda item: item[0]["dialogue_id"]):
        for position, (row, slot) in enumerate(members):
            if (row["position"] != position or type(row["true_label"]) is not int
                    or not 0 <= row["true_label"] < 6 or type(row["predicted_label"]) is not int):
                raise ValueError("invalid endpoint position or label")
            result.append(tuple(slot if key == "slot" else row[key] for key in KEYS))
    return result


def check_population(rows, expected):
    keys = population_keys(rows)
    examples = [(did, [r["utterance_id"] for r in group])
                for did, group in groupby(rows, lambda r: r["dialogue_id"])]
    identity = {"sha256": json_identity(examples), "dialogues": len(examples), "utterances": len(keys)}
    if len(examples) != len({d for d, _ in examples}) or identity != expected:
        raise ValueError("endpoint identity differs from the committed population")
    if any("slot" not in row for row in rows):
        raise ValueError("candidate endpoint is missing its speaker slot")
    counts = {}
    for i in range(0, len(examples), 16):
        group = examples[i:i + 16]
        count = sum(len(ids) for _, ids in group)
        counts.update(dict.fromkeys((did for did, _ in group), count))
    return keys, counts


def check_close(actual, expected, label):
    if not np.allclose(actual, expected, atol=2e-5, rtol=2e-5):
        raise ValueError(f"{ARM} {label} differs from its reconstruction")


def nll(logits, y):
    return np.logaddexp.reduce(logits, axis=-1) - logits[np.arange(len(y)), y]


def split_margin(logits, y):
    return np.sort(logits, axis=1)[:, -1] - np.sort(logits, axis=1)[:, -2], (
        logits[np.arange(len(y)), y] - np.where(np.arange(6) != y[:, None], logits, -np.inf).max(1))


def move(left, right, y, select=None):
    if select is None:
        select = np.ones(len(y), dtype=bool)
    before, after = left.argmax(1), right.argmax(1)
    result = migrations(y, before, after, select)
    result.update(delta_nll=None, delta_weighted_f1=None)
    if select.any():
        results = [classification_report(y[select], pred[select], loss=0)["metrics"] for pred in (before, after)]
        result["delta_weighted_f1"] = results[1]["weighted_f1"] - results[0]["weighted_f1"]
        result["delta_nll"] = float((nll(right, y) - nll(left, y))[select].mean())
    return result


def decomposition(left, right, y):
    centered = [z - z.mean(1, keepdims=True) for z in (left, right)]
    norms = [np.linalg.norm(x, axis=1, keepdims=True) for x in centered]
    units = [np.divide(x, r, out=np.zeros_like(x), where=r > 0) for x, r in zip(centered, norms)]
    active = (norms[0][:, 0] > 0) & (norms[1][:, 0] > 0)
    l00, l01, l10, l11 = (nll(radius * direction, y) for radius in norms for direction in units)
    radius = np.where(active, (l10 - l00 + l11 - l01) * .5, 0)
    direction = np.where(active, (l01 - l00 + l11 - l10) * .5, 0)
    delta = nll(right, y) - nll(left, y)
    unassigned = np.where(active, 0, delta)
    check_close(radius + direction + unassigned, delta, "NLL radius/direction")
    b, a = left.argmax(1), right.argmax(1)
    masks = {"correct_stayed": (b == y) & (a == y), "repair": (b != y) & (a == y),
             "damage": (b == y) & (a != y), "same_wrong": (b != y) & (b == a),
             "changed_wrong": (b != y) & (a != y) & (b != a)}
    return {"zero_radius_pairs": int((~active).sum()), "groups": {
        name: {"n": int(mask.sum()), "delta_nll_sum": float(delta[mask].sum()),
               "delta_nll_contribution": float(delta[mask].sum() / len(y)),
               "radius_contribution": float(radius[mask].sum() / len(y)),
               "direction_contribution": float(direction[mask].sum() / len(y)),
               "unassigned_contribution": float(unassigned[mask].sum() / len(y))}
        for name, mask in masks.items()}}


def bound_report(local, logits, y, bound):
    gap, margin = split_margin(local, y)
    same = local.argmax(1) == logits.argmax(1)
    original_correct = local.argmax(1) == y
    correct = logits.argmax(1) == y
    top_locked = gap > bound
    true_locked = margin < -bound
    near = np.isclose(gap, bound, atol=2e-5, rtol=0) | np.isclose(margin, -bound, atol=2e-5, rtol=0)
    if np.any(~same & top_locked & ~near) or np.any(correct & true_locked & ~near):
        raise ValueError("prediction changes outside the historical logit bound")
    return {"bound": bound, "locked_top": int(top_locked.sum()), "locked_wrong": int((top_locked & ~original_correct).sum()),
            "true_locked_top_can_move": int((true_locked & ~top_locked).sum()), "at_threshold": int(near.sum()),
            "outside_top_change": int((~same & top_locked).sum()), "outside_true_repair": int((correct & true_locked).sum()),
            "within_bound": move(local, logits, y, ~(top_locked | true_locked))}


def field(payloads, key, shape=()):
    value = np.asarray([row[key] for row in payloads])
    if value.shape != (len(payloads), *shape) or value.dtype.kind not in "biuf" or not np.isfinite(value).all():
        raise ValueError(f"invalid {ARM} mechanism field {key}")
    return value


def variant(payloads, views, y, same, other, rows):
    exists = field(payloads, "exists", (2,)).astype(bool)
    if not np.array_equal(exists, np.stack((same, other), axis=1)):
        raise ValueError("B-N predecessor support differs from the ordered speakers")
    valid = field(payloads, "valid_edges", (2, 2)).astype(bool)
    count = field(payloads, "prior_n", (2, 2))
    if np.any(valid & ~exists[..., None]) or np.any(count < 0) or np.any(count != np.floor(count)):
        raise ValueError("invalid B-N edge or strictly preceding support")
    position = field(payloads, "nearest_position", (2,))
    distance = field(payloads, "distance", (2,))
    availability = field(payloads, "availability", (3,))
    partner = availability[:, :2] & availability[:, 2:]
    previous, cumulative = {}, {}
    for i, row in enumerate(rows):
        did, slot, time = row["dialogue_id"], row["slot"], row["position"]
        references = [previous.get((did, s), -1) for s in (slot, 1 - slot)]
        expected_position = [rows[j]["position"] if j >= 0 else -1 for j in references]
        expected_distance = [time - t if t >= 0 else 0 for t in expected_position]
        expected_valid = np.asarray([partner[i] & partner[j] if j >= 0 else [False, False] for j in references])
        old = cumulative.get((did, slot), np.zeros((2, 2), dtype=np.int64))
        if (not np.array_equal(position[i], expected_position) or not np.array_equal(distance[i], expected_distance)
                or not np.array_equal(valid[i], expected_valid) or not np.array_equal(count[i], old)):
            raise ValueError("B-N nearest predecessor or read-before-write accumulation changed")
        previous[did, slot] = i
        cumulative[did, slot] = old + expected_valid
    for key in ("e_norm", "d_norm"):
        value = field(payloads, key, (2, 2))
        if np.any(value < 0) or np.any(value[~valid] != 0):
            raise ValueError("invalid B-N edge contribution")
    edge = {key: field(payloads, key, (6,)) for key in ("edge00", "edge01", "edge10")}
    check_close(edge["edge01"][~valid[:, 0].any(1)], views["z11"][~valid[:, 0].any(1)], "inactive same edges")
    check_close(edge["edge10"][~valid[:, 1].any(1)], views["z11"][~valid[:, 1].any(1)], "inactive other edges")
    return {"edge_only_interventions": {k: move(views["z11"], value, y) for k, value in edge.items()},
            "at_distance_one": [move(edge[k], views["z11"], y, distance[:, i] == 1)
                                for i, k in enumerate(("edge01", "edge10"))],
            "at_distance_multiple": [move(edge[k], views["z11"], y, distance[:, i] > 1)
                                     for i, k in enumerate(("edge01", "edge10"))],
            "valid_edge_count": valid.sum(0).tolist(), "average_prior_edge_count": count.mean(0).tolist(),
            "relation_support": {f"{a}{b}": move(edge["edge00"], views["z11"], y,
                                 (exists[:, 0] == bool(a)) & (exists[:, 1] == bool(b)))
                                 for a in (0, 1) for b in (0, 1)}}


def mechanism(rows, counts, step, *, synthetic):
    _, y, top, z, prob, _ = vector(rows)
    payloads = [row["mechanism"] for row in rows]
    views = {view: field(payloads, view, (6,)) for view in VIEWS}
    field(payloads, "u", (6,))
    field(payloads, "v", (6,))
    availability = field(payloads, "availability", (3,))
    if (any(p["valid"] is not True for p in payloads) or availability.dtype.kind != "b"
            or (not synthetic and not availability.all())
            or any(type(p["main_denominator"]) is not int or p["main_denominator"] != counts[r["dialogue_id"]]
                   for p, r in zip(payloads, rows))):
        raise ValueError("endpoint mask, availability or batch denominator changed")
    if not np.array_equal(views["z11"], z):
        raise ValueError("four-grid z11 differs from the committed model output")
    seen = {}
    same, other = [], []
    for row in rows:
        previous = seen.setdefault(row["dialogue_id"], set())
        speaker = row["speaker"]
        same.append(speaker in previous)
        other.append(bool(previous - {speaker}))
        previous.add(speaker)
    s, o = np.asarray(same), np.asarray(other)
    for key, a, b in ((~s, "z00", "z10"), (~s, "z01", "z11"),
                      (~o, "z00", "z01"), (~o, "z10", "z11")):
        check_close(views[a][key], views[b][key], f"absent history {a}/{b}")
    interaction = views["z11"] - views["z10"] - views["z01"] + views["z00"]
    interaction = np.linalg.norm(interaction - interaction.mean(1, keepdims=True), axis=1)
    margins = {name: split_margin(value, y) for name, value in views.items()}
    pairs = (("z00", "z10"), ("z01", "z11"), ("z00", "z01"), ("z10", "z11"), ("z00", "z11"))
    loss = nll(z, y)
    derived = []
    for i, payload in enumerate(payloads):
        derived.append({"availability": payload["availability"], "valid": payload["valid"],
                        "main_denominator": payload["main_denominator"], "logits": rows[i]["logits"],
                        "nll": float(loss[i]), **{key: payload[key] for key in (*VIEWS, "u", "v", *VARIANT_FIELDS)},
                        "interaction_center_l2": float(interaction[i]),
                        "top2_gaps": {k: float(v[0][i]) for k, v in margins.items()},
                        "true_margins": {k: float(v[1][i]) for k, v in margins.items()},
                        "centered_l2": {k: float(np.linalg.norm(v[i] - v[i].mean())) for k, v in views.items()},
                        "margin6_active": {k: (v[i].max() - v[i] > 6).tolist() for k, v in views.items()}})
    metrics = {}
    for name, value in views.items():
        scores = classification_report(y, value.argmax(1), loss=float(nll(value, y).mean()))["metrics"]
        metrics[name] = scores
    select = prob.max(1) >= .9
    summary = {"switch_metrics": metrics, "mean_interaction_center_l2": float(interaction.mean()),
               "transitions": {f"{a}->{b}": move(views[a], views[b], y) for a, b in pairs},
               "nll_partitions_00_to_11": decomposition(views["z00"], z, y),
               "strict_support": {"same": int(s.sum()), "other": int(o.sum())},
               "high_confidence": int(select.sum()), "high_confidence_wrong": int((select & (top != y)).sum()),
               **variant(payloads, views, y, s, o, rows)}
    for item in derived:
        item["distance"] = [n if flag else None for flag, n in zip(item["exists"], item["distance"])]
        item["nearest_position"] = [n if flag else None for flag, n in zip(item["exists"], item["nearest_position"])]
    return summary, derived


def probability_scores(rows):
    _, y, pred, z, probability, _ = vector(rows)
    correct = pred == y
    confidence = probability.max(1)
    bin_id = np.minimum(9, (confidence * 10).astype(int))
    groups = []
    for i in range(10):
        mask = bin_id == i
        n = int(mask.sum())
        hit = int(correct[mask].sum())
        total_conf = float(confidence[mask].sum())
        groups.append({"bin": i, "n": n, "hits": hit, "confidence_sum": total_conf,
                       "accuracy": hit / n if n else None, "mean_confidence": total_conf / n if n else None,
                       "contribution": abs(hit - total_conf) / len(y)})
    return {"nll_fp64": float(nll(z, y).mean()),
            "brier": float(np.square(probability - np.eye(6)[y]).sum(1).mean()),
            "ece10": sum(group["contribution"] for group in groups), "bins": groups}


def trajectory(result, *, synthetic):
    history = result["history"]
    population = result["batch_pairing"]["population"]
    experiment = result["experiment"]
    epochs = len(history)
    if (experiment["arm"] != ARM or experiment["seed"] != 100
            or experiment["scope"] != ("synthetic" if synthetic else "formal")):
        raise ValueError("analyzer result belongs to a different arm or scope")
    if (result["synthetic_only"] is not synthetic or result["endpoint_epoch"] != epochs
            or (result["parameter_count"], result["deployment_parameter_count"]) != PARAMETERS
            or epochs not in ((2, 30) if synthetic else (30,))):
        raise ValueError("invalid scope, parameter count or endpoint")
    if not synthetic and any((population[k]["utterances"], population[k]["dialogues"]) != size
                             for k, size in (("train", (4830, 100)), ("dev", (980, 20)))):
        raise ValueError("formal analysis requires the original population")
    curves, updates = [], []
    previous = json_identity(result["initialization"]["first_update_rng"])
    for epoch, record in enumerate(history, 1):
        if record["epoch"] != epoch:
            raise ValueError("noncontiguous epoch history")
        curve = {"arm": ARM, "seed": 100, "epoch": epoch, "best": result["best_epoch"] == epoch}
        for name in ("seconds", "fit_seconds", "dev_seconds", "gpu_peak_bytes", "gpu_peak_reserved_bytes"):
            curve[name] = record.get(name)
        for name, pop in (("fit", "train"), ("dev", "dev")):
            metric = record[name]
            if (metric["valid_target_count"] != population[pop]["utterances"]
                    or not all(isfinite(metric[k]) and 0 <= metric[k] <= 1 for k in METRICS[:4])
                    or not isfinite(metric["loss"]) or metric["loss"] < 0):
                raise ValueError("invalid epoch metrics")
            curve.update({f"{name}_{k}": metric[k] for k in METRICS})
            aggregate = record["calibration"][name]
            curve[f"{name}_probability"] = {k: aggregate[k] for k in
                                            ("nll", "brier", "ece", "bins", "high_confidence_wrong")}
        curve["acc_gap"] = record["fit"]["accuracy"] - record["dev"]["accuracy"]
        curve["ce_gap"] = record["dev"]["loss"] - record["fit"]["loss"]
        steps = record["steps"]
        if ((not synthetic and len(steps) != 7) or not steps
                or sum(s["valid_targets"] for s in steps) != population["train"]["utterances"]):
            raise ValueError("incomplete train exposure")
        curve["phase"] = steps[-1]["phase"]
        curves.append(curve)
        for position, step in enumerate(steps, 1):
            if (step["step"] != len(updates) + 1 or step["rng_before_sha256"] != previous
                    or sorted(step["gradient_groups"]) != result["initialization"]["gradient_keys"]):
                raise ValueError("invalid update sequence, gradient groups or RNG chain")
            previous = step["rng_after_sha256"]
            updates.append({"arm": ARM, "seed": 100, "epoch": epoch, "position": position,
                            **dict(sorted(step.items())), "objective_residual": verify_step(ARM, step)})
    best = min(history, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))
    if (best["epoch"] != result["best_epoch"] or result["optimizer_steps"] != len(updates)
            or (not synthetic and len(updates) != 210)):
        raise ValueError("incorrect selected checkpoint or optimizer step count")
    return curves, updates, best


def summarize_trajectory(curves, updates, best):
    final = curves[-1]
    high = max(row["dev_accuracy"] for row in curves)
    tied = [row for row in curves if row["dev_accuracy"] == high]
    low = min(curves, key=lambda row: (row["dev_loss"], row["epoch"]))
    tail = curves[-10:]
    response = {}
    for field_name in (*(f"{pop}_{key}" for pop in ("fit", "dev") for key in METRICS[:-1]), "acc_gap", "ce_gap"):
        x = np.asarray([row[field_name] for row in tail])
        axis = np.arange(len(x)) - (len(x) - 1) / 2
        response[field_name] = {"mean": float(x.mean()), "population_std": float(x.std()),
                                "slope": float(axis @ x / (axis @ axis)), "e30_minus_best": final[field_name] - best[field_name],
                                "best_minus_tail_mean": best[field_name] - float(x.mean()),
                                "adjacent_changes": np.diff([r[field_name] for r in curves]).tolist()}
    phases = {"1-35": (1, 35), "36-70": (36, 70), "71-210": (71, 210),
              "tail": (updates[max(0, len(updates) - 7 * len(tail))]["step"], updates[-1]["step"])}
    fields = ("gradient_norm", "raw_gradient_norm", "clipped", "valid_targets", "hard_ce",
              "raw_objective", "update_l2", "update_relative", "update_l2_per_lr")
    def average(items):
        return {k: sum((s["update_l2"] / s["lr"] if k == "update_l2_per_lr" else s[k]) for s in items) / len(items)
                for k in fields} if items else None
    sections = {}
    for label, (lo, hi) in phases.items():
        current = [u for u in updates if lo <= u["step"] <= hi]
        first = average([u for u in current if u["position"] < 7])
        last = average([u for u in current if u["position"] == 7])
        sections[label] = {"positions": {i: average([u for u in current if u["position"] == i]) for i in range(1, 8)},
                           "tail_to_prefix_ratio": {k: None if not first or not last or not first[k] else last[k] / first[k]
                                                    for k in fields}}
    return {"highest_accuracy": {**tied[0], "tied_epochs": [r["epoch"] for r in tied]}, "minimum_ce": low,
            "e30_ce_minus_minimum": final["dev_loss"] - low["dev_loss"],
            "e30_ce_minus_best": final["dev_loss"] - best["dev_loss"], "tail": response,
            "dev_ce_increases": sum(a["dev_loss"] < b["dev_loss"] for a, b in zip(curves, curves[1:])),
            "lr_sum": sum(u["lr"] for u in updates), "parameter_path_l2": sum(u["update_l2"] for u in updates),
            "updates_by_phase_and_position": sections,
            "milestones": {str(row["epoch"]): row for row in curves if row["epoch"] in (10, 20, 30)},
            "e10_to_e30_max_acc": max((r for r in curves if r["epoch"] >= 10),
                                      key=lambda r: (r["dev_accuracy"], -r["epoch"]), default=None)}


def artifacts(result, baseline, *, synthetic, checkpoint_sha256s=None):
    validate_hold(result)
    curves, updates, best = trajectory(result, synthetic=synthetic)
    if not synthetic and (not baseline or "local_logits" not in baseline["Best"]):
        raise ValueError("missing certified V1 local/full reference")
    checkpoints = result.get("checkpoints", {})
    if checkpoint_sha256s is None:
        checkpoint_sha256s = {tag: checkpoints.get(name) for tag, name in
                              zip(ENDPOINTS, ("best_model.pt", "last_model.pt"))}
    if any(re.fullmatch("[0-9a-f]{64}", checkpoint_sha256s.get(tag) or "") is None for tag in ENDPOINTS):
        raise ValueError("missing committed checkpoint SHA")
    report = {**HOLD, "arm": ARM, "seed": 100, "best_epoch": best["epoch"], "endpoint_epoch": len(curves),
              "optimizer_steps": len(updates), "main_targets": sum(u["valid_targets"] for u in updates),
              "checkpoint_sha256s": checkpoint_sha256s, "endpoints": {},
              "evidence_scope": "SYNTHETIC_ONLY" if synthetic else "PROTOCOL_A_DEV",
              "trajectory": summarize_trajectory(curves, updates, curves[best["epoch"] - 1]),
              "resources": {"train_parameters": PARAMETERS[0], "deploy_parameters": PARAMETERS[1],
                            "train_linear_mac": COST[0], "deploy_linear_mac": COST[1], "track_width_sum": COST[2],
                            **{key: result.get(key) for key in ("run_seconds", "disk_bytes")}}}
    predictions, evidence, confusion, classes = [], [], [], []
    identities = {}
    endpoint_data = {}
    for tag, epoch in zip(ENDPOINTS, (best, result["history"][-1])):
        end = result[tag]
        report["endpoints"][tag] = {}
        endpoint_data[tag] = {}
        step = sum(len(item["steps"]) for item in result["history"][:epoch["epoch"]])
        for population, split, rows, metrics in (("Dev", "dev", end["predictions"], end["metrics"]),
                                                 ("Fit", "train", end["fit_predictions"], end["fit_metrics"])):
            keys, counts = check_population(rows, result["batch_pairing"]["population"][split])
            if identities.setdefault(population, keys) != keys or metrics != epoch[population.lower()]:
                raise ValueError("endpoint rows or metrics differ from committed history")
            checked = evaluate_endpoint({"metrics": {k: metrics[k] for k in METRICS}, "predictions": rows})
            scores = probability_scores(rows)
            scores["nll_fp64_minus_native"] = scores["nll_fp64"] - metrics["loss"]
            mechanism_report, details = mechanism(rows, counts, step, synthetic=synthetic)
            logits = np.asarray([row["logits"] for row in rows])
            y = np.asarray([row["true_label"] for row in rows])
            endpoint_data[tag][population] = logits, y
            if population == "Dev" and baseline:
                prior = baseline[tag]
                base_rows = prior["predictions"]
                if population_keys(base_rows) != keys:
                    raise ValueError("historical baseline six keys differ")
                predictions.append(("V1", tag, population, base_rows))
                mechanism_report["vs_v1"] = compare_population(base_rows, rows, bootstrap=False)
                prior_z = np.asarray([row["logits"] for row in base_rows])
                mechanism_report["vs_v1_nll_partitions"] = decomposition(prior_z, logits, y)
                mechanism_report["historical_slot_reconstructed"] = any("slot" not in row for row in base_rows)
                if "local_logits" in prior:
                    local = np.asarray(prior["local_logits"])
                    if local.shape != logits.shape or not np.isfinite(local).all():
                        raise ValueError("invalid historical local reference")
                    b, a = local.argmax(1) == y, prior_z.argmax(1) == y
                    mechanism_report["historical_correctness_groups"] = {
                        f"{int(i)}{int(j)}": move(prior_z, logits, y, (b == i) & (a == j))
                        for i in (False, True) for j in (False, True)}
            scope = {"arm": ARM, "seed": 100, "endpoint": tag, "population": population}
            if "prototype" in end:
                mechanism_report["prototype"] = end["prototype"]
            predictions.append((ARM, tag, population, rows))
            for key, values in zip(keys, details):
                evidence.append({**scope, "checkpoint_sha256": checkpoint_sha256s[tag], **dict(zip(KEYS, key)), **values})
            for truth, (row, per_class) in enumerate(zip(checked["confusion_matrix"], checked["per_class"])):
                support = sum(row)
                confusion.append({**scope, "truth": truth, "counts": row,
                                  "row_fraction": [n / support if support else 0. for n in row]})
                classes.append({**scope, **per_class, "correct": row[truth], "predicted": sum(
                    c[truth] for c in checked["confusion_matrix"]),
                    "weighted_f1_contribution": per_class["f1"] * support / len(rows)})
            report["endpoints"][tag][population] = {**checked, **scores, **mechanism_report}
    if any({key[index] for key in identities["Fit"]} & {key[index] for key in identities["Dev"]} for index in (0, 1)):
        raise ValueError("Fit and Dev populations overlap")
    report["best_to_endpoint_nll_partitions"] = {p: decomposition(endpoint_data["Best"][p][0],
        endpoint_data["E30"][p][0], endpoint_data["Best"][p][1]) for p in ("Dev", "Fit")}
    report["gate"] = screen(result["Best"]["predictions"], best["dev"], synthetic=synthetic)
    report["gate"]["wf_threshold"] = .7109162689688828
    if not synthetic:
        report["gate"]["wf_met"] = best["dev"]["weighted_f1"] >= report["gate"]["wf_threshold"]
    update_columns = sorted({name for row in updates for name in row})
    return report, {"predictions.csv": prediction_csv(predictions), "mechanism.csv": table(evidence),
                    "trajectory.csv": table(curves), "updates.csv": table([{k: row.get(k) for k in update_columns}
                                                                           for row in updates]),
                    "per_class.csv": table(classes), "confusion.csv": table(confusion)}


def plot_curves(directory, *, synthetic):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with (directory / "trajectory.csv").open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    epoch = [int(r["epoch"]) for r in records]
    best = next(int(r["epoch"]) for r in records if r["best"] == "True")
    for ax, (field_name, label) in zip(figure.subplots(2, 2).flat, (("accuracy", "Accuracy"),
            ("weighted_f1", "Weighted F1"), ("loss", "Hard-label CE"), ("uar", "Unweighted recall"))):
        for pop in ("fit", "dev"):
            ax.plot(epoch, [float(row[f"{pop}_{field_name}"]) for row in records], label=pop.title())
        ax.axvline(best, color=".3", linestyle="--", label="Best")
        ax.axvline(epoch[-1], color=".5", linestyle=":", label="Endpoint")
        for boundary in (5, 10):
            if boundary < epoch[-1]:
                ax.axvline(boundary, color=".8", linestyle="-")
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    figure.suptitle(f"{ARM} · SYNTHETIC_ONLY" if synthetic else f"{ARM} · Protocol A")
    for suffix in ("png", "svg"):
        figure.savefig(directory / f"curves.{suffix}")
