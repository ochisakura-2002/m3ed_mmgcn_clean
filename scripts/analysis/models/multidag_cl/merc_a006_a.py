"""Reconstruct A006-A endpoint evidence from the committed rows, without inference."""

import csv
from hashlib import sha256
from itertools import groupby
from math import isclose, isfinite

import numpy as np

from models.experimental.merc_a006_a.model import ARM, PARAMETERS
from scripts.analysis.models.multidag_cl.co_design import evaluate_endpoint, group_scores, migrations
from scripts.analysis.models.multidag_cl.merc_c004 import ENDPOINTS, prediction_csv, screen, slots
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import table
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import BATCH
from scripts.runtime.multidag_cl_group_isolated.evaluation import hard_label_scores
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

KEYS = ("dialogue_id", "utterance_id", "position", "speaker", "slot", "true_label")
METRICS = ("accuracy", "weighted_f1", "macro_f1", "uar")
MECHANISM = "a006_a"
FIELDS = ("availability", "valid", "main_denominator", "layer_norms",
          "q", "a", "abs_current", "abs_history", "signed_history_l1", "abs_history_l1",
          "logits_without_abs", "logits_without_abs_history")


def paired(prior, rows, *, synthetic):
    """Use the native interval and a separately labelled common multinomial draw."""
    comparison = compare_population(prior["predictions"], rows, bootstrap=not synthetic)
    ids, y, before, _, _, _ = vector(prior["predictions"])
    after = vector(rows)[2]
    order = sorted({k[0] for k in ids})
    index = {did: i for i, did in enumerate(order)}
    dialogue = np.array([index[k[0]] for k in ids])
    comparison["by_class"] = [migrations(y, before, after, y == i) for i in range(6)]
    comparison["by_dialogue"] = {did: migrations(y, before, after, dialogue == j)
                                  for j, did in enumerate(order)}
    if "local_logits" in prior:  # The historical certificate only supplies this for Best.
        local = np.asarray(prior["local_logits"])
        if local.shape != (len(y), 6) or not np.isfinite(local).all():
            raise ValueError("invalid historical local logits")
        comparison["v1_local_full_correct"] = {
            f"{a}{b}": migrations(y, before, after, ((local.argmax(1) == y) == a) & ((before == y) == b))
            for a in range(2) for b in range(2)}
    if not synthetic:
        if len(order) != 20 or len(y) != 980:
            raise ValueError("Protocol A paired interval requires the certified Dev population")
        draws = np.random.Generator(np.random.PCG64(20261216)).multinomial(20, [1 / 20] * 20, 20000)

        def resampled(picked):
            cm = np.zeros((20, 6, 6), dtype=np.int64)
            np.add.at(cm, (dialogue, y, picked), 1)
            return group_scores((draws @ cm.reshape(20, 36)).reshape(-1, 6, 6))

        delta = resampled(after) - resampled(before)
        comparison["native_interval_method"] = "PCG64(20261212) choice x 10000, percentage points"
        comparison["common_interval"] = {
            "method": "PCG64(20261216) multinomial x 20000, candidate minus V1, percentage points",
            "dialogue_order": order, "draws_sha256": sha256(draws.astype("<i8").tobytes()).hexdigest(),
            "columns": ["accuracy", "weighted_f1"], "percentiles": [2.5, 97.5],
            "ci_pp": np.percentile(delta * 100, [2.5, 97.5], axis=0).tolist()}
        comparison["scope"] = ("Dev has been reused for selection and actors overlap. These paired intervals "
                               "describe fixed models on the current population only. Independent confirmation "
                               "requires another population.")
    return comparison


def population_keys(rows, expected):
    """Bind the six row keys, original dialogue order and per-batch denominator."""
    examples = [(did, [r["utterance_id"] for r in group])
                for did, group in groupby(rows, lambda r: r["dialogue_id"])]
    if (len(examples) != len({d for d, _ in examples})
            or expected != {"sha256": json_identity(examples), "dialogues": len(examples), "utterances": len(rows)}):
        raise ValueError("endpoint identity or dialogue order differs from the committed population")
    counts = {}
    for i in range(0, len(examples), BATCH):
        batch = examples[i:i + BATCH]
        count = sum(len(ids) for _, ids in batch)
        counts.update(dict.fromkeys((did for did, _ in batch), count))
    keys = []
    for row, slot in zip(rows, slots(rows)):
        item = row[MECHANISM]
        position = keys[-1][2] + 1 if keys and keys[-1][0] == row["dialogue_id"] else 0
        if (set(item) != set(FIELDS) or item["valid"] is not True or any(v is not True for v in item["availability"])
                or len(item["availability"]) != 3 or type(item["main_denominator"]) is not int
                or item["main_denominator"] != counts[row["dialogue_id"]]
                or type(row["true_label"]) is not int or type(row["predicted_label"]) is not int
                or row["slot"] != slot or row["position"] != position):
            raise ValueError("invalid slot, position, label, denominator or availability")
        keys.append(tuple(row[k] for k in KEYS))
    return keys


def field(rows, key, shape):
    x = np.asarray([r[MECHANISM][key] for r in rows])
    if x.shape != (len(rows), *shape) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"invalid {ARM} evidence field {key}")
    return x


def view_stats(y, logits, view):
    """Fixed readout arithmetic, with transitions measured from full logits to the view."""
    full, base = hard_label_scores(logits, y)
    p, scores = hard_label_scores(view, y)
    return {**migrations(y, logits.argmax(1), view.argmax(1), np.ones(len(y), dtype=bool)),
            "nll": float(scores["nll"].mean()), "delta_nll": float((scores["nll"] - base["nll"]).mean()),
            "delta_confidence": float((p.max(1) - full.max(1)).mean())}


def strict_history(rows, q):
    """Replay only the two 64-coordinate streams in FP64, with no learned weights."""
    norms = np.empty((len(rows), 4, 2, 2), dtype=np.float64)
    first = 0
    for _, group in groupby(rows, lambda r: r["dialogue_id"]):
        slot = np.asarray([r["slot"] for r in group])
        end = first + len(slot)
        sequence = q[first:end]
        t = np.arange(1, len(slot) + 1)
        x = np.stack((sequence, np.abs(sequence)), axis=1)
        initial = np.eye(2)[slot, :, None, None] * x[:, None]
        messages = initial
        alpha = np.ones(len(slot))
        for depth in range(4):
            messages = messages.cumsum(axis=0) / t[:, None, None, None] + .1 * initial
            alpha = alpha / t + .1
            strict = messages - alpha[:, None, None, None] * initial
            relative = np.stack((slot, 1 - slot), axis=1)
            norms[first:end, depth] = np.abs(strict[(t - 1)[:, None], relative]).sum(-1)
        first = end
    return norms


def mechanisms(rows, y, z):
    q, a = field(rows, "q", (64,)), field(rows, "a", (300,)).astype(np.float32)
    current = field(rows, "abs_current", (300,)).astype(np.float32)
    history = field(rows, "abs_history", (300,)).astype(np.float32)
    signed_l1 = field(rows, "signed_history_l1", (4, 2))
    abs_l1 = field(rows, "abs_history_l1", (4, 2))
    layers = field(rows, "layer_norms", (4,))
    expected = strict_history(rows, q)
    recorded = np.stack((signed_l1, abs_l1), -1)
    # A small strict-past residue can remain after subtracting the FP32 diagonal.
    # Bound this cancellation term using the current input and the unsigned mass.
    q_l1 = np.abs(q).sum(1)
    error = np.abs(recorded - expected)
    bound = 2e-5 * (1 + expected[..., 1] + q_l1[:, None, None])
    if (np.any(layers < 0) or np.any(recorded < 0) or np.any(error > bound[..., None])):
        raise ValueError("strict signed or absolute history differs from the four prefix recurrences")
    delta = current + history
    norms = np.stack([np.linalg.norm(x, axis=1) for x in (current, history, delta)], axis=1)
    logits = {"without_abs": field(rows, "logits_without_abs", (6,)),
              "without_abs_history": field(rows, "logits_without_abs_history", (6,))}
    flips = np.stack([((a >= 0) != (a - d >= 0)).sum(1) for d in (delta, history)], axis=1)
    first = np.asarray([r["position"] == 0 for r in rows])
    if (not np.allclose(logits["without_abs_history"][first], z[first], atol=2e-5, rtol=2e-5)
            or not np.allclose(history[first], 0, rtol=0, atol=2e-5)):
        raise ValueError("first utterance has a nonzero absolute-history effect")
    summary = {
        "source_order": ["same", "other"], "history_l1_max_error": float(error.max()),
        "mean_signed_history_l1": signed_l1.mean(0).tolist(),
        "mean_abs_history_l1": abs_l1.mean(0).tolist(), "mean_current_l1": float(q_l1.mean()),
        "mean_layer_l2": layers.mean(0).tolist(), "abs_l2_order": ["current", "strict_past", "combined"],
        "mean_abs_l2_at_first_affine": norms.mean(0).tolist(), "flip_order": list(logits),
        "nonnegative_flips": flips.sum(0).tolist(),
        "fixed_readout_full_to_view": {k: view_stats(y, z, v) for k, v in logits.items()},
        "scope": "Absolute coordinates depend on the learned Q basis. Fixed readout changes do not establish specificity."}
    derived = [{"current_q_l1": float(q_l1[i]), "abs_l2_at_first_affine": norms[i].tolist(),
                "nonnegative_flips": flips[i].tolist()} for i in range(len(rows))]
    return summary, derived


def trajectory(result, *, synthetic):
    history, recipe = result["history"], result["experiment"]
    population = result["batch_pairing"]["population"]
    if (recipe["arm"] != ARM or recipe["seed"] != 100 or recipe["enabled"] is not True
            or recipe["test"] != "HOLD" or recipe["scope"] != ("synthetic" if synthetic else "formal")
            or result["synthetic_only"] is not synthetic
            or (result["parameter_count"], result["deployment_parameter_count"]) != PARAMETERS
            or recipe["screen"] != {"minimum_correct": 701, "ideal_correct": 706,
                                    "minimum_weighted_f1": .7109162689688828}
            or not history or result["endpoint_epoch"] != len(history) or recipe["endpoint_epoch"] != len(history)):
        raise ValueError("result identity, parameters, gate or schedule differs")
    if not synthetic and (len(history), population["train"]["utterances"], population["train"]["dialogues"],
                          population["dev"]["utterances"], population["dev"]["dialogues"]) != (30, 4830, 100, 980, 20):
        raise ValueError("formal schedule or population mismatch")
    curves, updates = [], []
    previous = json_identity(result["initialization"]["first_update_rng"])
    for epoch, row in enumerate(history, 1):
        if type(row["epoch"]) is not int or row["epoch"] != epoch:
            raise ValueError("noncontiguous epoch history")
        curve = {"arm": ARM, "seed": 100, "epoch": epoch, "best": result["best_epoch"] == epoch,
                 **{k: row[k] for k in ("seconds", "fit_seconds", "dev_seconds", "gpu_peak_bytes",
                                         "gpu_peak_reserved_bytes")}}
        for split, name in (("fit", "train"), ("dev", "dev")):
            metric = row[split]
            if (metric["valid_target_count"] != population[name]["utterances"]
                    or not all(0 <= metric[k] <= 1 for k in METRICS)
                    or not isfinite(metric["loss"]) or metric["loss"] < 0):
                raise ValueError("invalid epoch scores or population")
            curve.update({f"{split}_{k}": metric[k] for k in (*METRICS, "loss", "valid_target_count")})
        curves.append(curve)
        if (not row["steps"] or not synthetic and len(row["steps"]) != 7
                or sum(s["valid_targets"] for s in row["steps"]) != population["train"]["utterances"]):
            raise ValueError("incomplete Train exposure")
        for step in row["steps"]:
            n, groups = step["valid_targets"], step["gradient_groups"]
            expected = step["hard_ce"] + .1 * (step["text_ce"] + step["extra_ce"])
            if (step["step"] != len(updates) + 1 or type(n) is not int or n < 1
                    or step["denominators"] != {"hard_ce": n, "text_ce": n, "extra_ce": n}
                    or any(not isclose(step[f"weighted_{k}"], .1 * step[k], rel_tol=1e-6)
                           for k in ("text_ce", "extra_ce"))
                    or not isclose(step["objective"], expected, rel_tol=1e-6)
                    or not groups or sorted(groups) != result["initialization"]["gradient_keys"]
                    or step["gradient_none"] != []
                    or not all(isfinite(v) and v >= 0 for v in groups.values())
                    or not isclose(step["gradient_norm"], sum(v * v for v in groups.values()) ** .5,
                                   rel_tol=2e-5, abs_tol=1e-6)
                    or step["clipped"] is not (step["gradient_norm"] > 5)
                    or step["rng_before_sha256"] != previous):
                raise ValueError("invalid L0 update, clipping, gradient or random stream")
            previous = step["rng_after_sha256"]
            updates.append({"arm": ARM, "seed": 100, "epoch": epoch, **dict(sorted(step.items())),
                            "objective_residual": step["objective"] - expected})
    best = min(history, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))
    if (type(result["best_epoch"]) is not int or best["epoch"] != result["best_epoch"]
            or result["optimizer_steps"] != len(updates)):
        raise ValueError("selected checkpoint or optimizer step count differs")
    return curves, updates, best


def artifacts(result, baseline, *, synthetic):
    validate_hold(result)
    curves, updates, best = trajectory(result, synthetic=synthetic)
    if not synthetic and "local_logits" not in baseline["Best"]:
        raise ValueError("missing certified V1 local/full reference")
    resources = {
        "train_parameters": PARAMETERS[0], "deploy_parameters": PARAMETERS[1],
        "theoretical_dense_linear_mac_per_padded_utterance": 2844248,
        "theoretical_direct_state_bytes": 14336, "theoretical_graph_mac_per_batch": "3584 * B * L^2",
        "run_seconds": result["run_seconds"], "disk_bytes": result["disk_bytes"],
        "epoch_seconds": sum(c["seconds"] for c in curves),
        "gpu_peak_bytes": None if synthetic else max(c["gpu_peak_bytes"] for c in curves),
        "gpu_peak_reserved_bytes": None if synthetic else max(c["gpu_peak_reserved_bytes"] for c in curves)}
    report = {**HOLD, "arm": ARM, "seed": 100, "best_epoch": best["epoch"], "endpoint_epoch": len(curves),
              "optimizer_steps": len(updates), "main_targets": sum(u["valid_targets"] for u in updates),
              "endpoints": {}, "resources": resources,
              "evidence_scope": "SYNTHETIC_ONLY" if synthetic else "PROTOCOL_A_DEV"}
    predictions, details, confusion, classes = [], [], [], []
    identities = {}
    for tag, epoch in zip(ENDPOINTS, (best, result["history"][-1])):
        end = result[tag]
        report["endpoints"][tag] = {}
        for population, split, rows, metrics in (("Dev", "dev", end["predictions"], end["metrics"]),
                                                 ("Fit", "train", end["fit_predictions"], end["fit_metrics"])):
            keys = population_keys(rows, result["batch_pairing"]["population"][split])
            if identities.setdefault(population, keys) != keys or metrics != epoch[population.lower()]:
                raise ValueError("endpoint population or metrics disagree with committed history")
            checked = evaluate_endpoint({"metrics": metrics, "predictions": rows})
            _, y, _, z, _, _ = vector(rows)
            summary, derived = mechanisms(rows, y, z)
            if population == "Dev" and baseline:
                summary["vs_v1"] = paired(baseline[tag], rows, synthetic=synthetic)
                predictions.append(("V1", tag, population, baseline[tag]["predictions"]))
            scope = {"arm": ARM, "seed": 100, "endpoint": tag, "population": population}
            predictions.append((ARM, tag, population, rows))
            _, terms = hard_label_scores(z, y)
            for i, row in enumerate(rows):
                details.append({**scope, **{k: row[k] for k in KEYS}, "logits": row["logits"],
                                "main_nll": float(terms["nll"][i]), **{k: row[MECHANISM][k] for k in FIELDS},
                                **derived[i]})
            for truth, counts in enumerate(checked["confusion_matrix"]):
                checked["per_class"][truth]["correct"] = counts[truth]
                confusion.append({**scope, "truth": truth, "counts": counts,
                                  "row_fraction": [n / sum(counts) if sum(counts) else 0. for n in counts]})
            classes.extend({**scope, **row} for row in checked["per_class"])
            report["endpoints"][tag][population] = {**checked, **summary}
    if any({k[i] for k in identities["Dev"]} & {k[i] for k in identities["Fit"]} for i in (0, 1)):
        raise ValueError("Fit and Dev populations overlap")
    report["gate"] = screen(result["Best"]["predictions"], best["dev"], synthetic=synthetic)
    tables = {"predictions.csv": prediction_csv(predictions), "mechanism.csv": table(details),
              "trajectory.csv": table(curves), "updates.csv": table(updates),
              "confusion.csv": table(confusion), "per_class.csv": table(classes)}
    return report, tables


def plot_curves(directory, *, synthetic):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    def records(name):
        with (directory / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    epochs, updates = records("trajectory.csv"), records("updates.csv")
    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flatten()
    best = next(int(r["epoch"]) for r in epochs if r["best"] == "True")
    for ax, key, label in zip(axes, ("accuracy", "weighted_f1", "loss"), ("Accuracy", "Weighted F1", "Hard CE")):
        for split, color in (("fit", "#164b73"), ("dev", "#c25518")):
            ax.plot([int(r["epoch"]) for r in epochs], [float(r[f"{split}_{key}"]) for r in epochs],
                    label=split.capitalize(), color=color, marker=".", lw=1.8)
        ax.axvline(best, color="#667085", ls="--", lw=1)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend(frameon=False)
    axes[3].plot([int(r["step"]) for r in updates], [float(r["objective"]) for r in updates],
                 color="#087767", marker=".", lw=1.5)
    axes[3].set(xlabel="Optimizer step", ylabel="Train objective")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{ARM} · {'CPU synthetic' if synthetic else 'Protocol A'} · Best epoch {best}")
    for extension in ("svg", "png"):
        fig.savefig(directory / f"curves.{extension}", dpi=140)
