"""Validate committed evidence and recompute fixed-weight label-pair diagnostics."""

import csv

import numpy as np

from models.experimental.merc_c005.model import ARM, CONDITIONAL_WEIGHT, helmert
from scripts.analysis.models.multidag_cl.co_design import evaluate_endpoint, migrations
from scripts.analysis.models.multidag_cl.merc_c004 import ENDPOINTS, prediction_csv, slots
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import table
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector

J = np.eye(6) - np.full((6, 6), 1 / 6)
ATOL = 2e-5  # Absolute comparison of saved FP32 scores with stable FP64 reconstruction.


def log_prob(logits, axis=-1):
    return logits - np.logaddexp.reduce(logits, axis=axis, keepdims=True)


def evaluate_pairs(u, previous, potential, y, previous_y):
    association = log_prob(previous)[:, :, None] + potential
    correction = np.logaddexp.reduce(association, axis=1)
    z = u + correction
    scores = association + u[:, None, :]
    shape = scores.shape
    joint = log_prob(scores.reshape(len(z), 36)).reshape(shape)
    i = np.arange(len(y))
    conditional = log_prob(association[i, :, y])
    return z, np.exp(joint), -log_prob(z)[i, y], -conditional[i, previous_y], -joint[i, previous_y, y]


def persistence_slopes(pi, y, previous_y):
    i = np.arange(len(y))
    column_mass = pi.sum(axis=1)[i, y]
    diagonal = pi[i, y, y] / column_mass
    main = np.trace(pi, axis1=1, axis2=2) - diagonal
    conditional = diagonal - (y == previous_y)
    return np.stack((main, conditional, main + CONDITIONAL_WEIGHT * conditional), axis=1)


def validate_previous(rows, mechanism):
    seen, utterances = {}, set()
    for i, (row, recorded_slot) in enumerate(zip(rows, slots(rows))):
        did, uid, pos = (row[key] for key in ("dialogue_id", "utterance_id", "position"))
        indices, latest = seen.setdefault(did, ([], {}))
        if pos != len(indices) or (did, uid) in utterances:
            raise ValueError("endpoint order or utterance key is invalid")
        utterances.add((did, uid))
        r = latest.get(recorded_slot)
        item = mechanism[i]
        previous = rows[r] if r is not None else None
        if ((item["previous_utterance_id"], item["previous_position"], item["previous_label"])
                != tuple(previous[k] if previous else None for k in ("utterance_id", "position", "true_label"))
                or item["has_previous"] is not (previous is not None) or item["valid"] is not True):
            raise ValueError("endpoint previous key differs from the last same-speaker utterance")
        available = np.asarray(item["availability"], dtype=bool)
        both = available & (mechanism[r]["availability"] if r is not None else [False] * 3)
        if item["edge_support"] != (both[:2] & both[2]).tolist():
            raise ValueError("endpoint modality support differs from the two endpoint masks")
        yield -1 if r is None else r
        indices.append(i)
        latest[recorded_slot] = i


def mechanism_evidence(rows, *, endpoint, population, static_potential, synthetic):
    _, y, picked, actual, probability, _ = vector(rows)
    keys = [row["c005"] for row in rows]
    previous = np.asarray(list(validate_previous(rows, keys)))
    edges = previous >= 0
    index, r = np.flatnonzero(edges), previous[edges]
    ye, yr = y[edges], y[r]

    def array(key):
        a = np.asarray([row[key] for row in keys], dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite endpoint field {key}")
        return a

    def close(observed, expected):
        if not np.allclose(observed, expected, atol=ATOL, rtol=0):
            raise ValueError("committed C005 mechanism does not reconstruct")

    u, potential = array("u"), array("potential")
    close(array("z"), actual)
    close(u[~edges], actual[~edges])
    close(array("u_r")[edges], u[r])
    close(array("d")[~np.asarray([k["edge_support"] for k in keys]).any(1)], 0)
    close(array("main_nll"), -log_prob(actual)[np.arange(len(y)), y])
    if any(keys[i][k] is not None for i in np.flatnonzero(~edges)
           for k in ("pi", "conditional_nll", "joint_nll", "chain_residual")):
        raise ValueError("a no-edge row has pair evidence")
    basis = helmert().numpy().astype(np.float64)
    close(potential, basis @ array("coefficients").reshape(-1, 5, 5) @ basis.T)
    close(potential.sum(-1), 0)
    close(potential.sum(-2), 0)
    learned = potential[edges]
    static = np.broadcast_to(np.asarray(static_potential, dtype=np.float64), learned.shape)
    views = {"zero": np.zeros_like(learned), "static": static, "uniform_previous": learned,
             "static_J": (static * J).sum((1, 2), keepdims=True) * J / 5,
             "edge_J": (learned * J).sum((1, 2), keepdims=True) * J / 5, "learned": learned}
    if not synthetic and (len(y), len(r)) != ((4830, 4630) if population == "Fit" else (980, 940)):
        raise ValueError("formal endpoint utterance or edge population differs")
    gap = np.zeros(len(y), dtype=np.int64)
    gap[edges] = [rows[i]["position"] - rows[j]["position"] for i, j in zip(index, r)]
    stable = np.zeros(len(y), dtype=bool)
    stable[edges] = ye == yr
    truth_transition = np.zeros((6, 6), dtype=np.int64)
    np.add.at(truth_transition, (yr, ye), 1)
    masks = {"ALL": np.ones(len(y), dtype=bool), "FIRST": ~edges, "SHIFT": edges & ~stable, "STABLE": stable,
             "GAP_1": gap == 1, "GAP_GT_1": gap > 1}
    for name, correct in (("u", u.argmax(1) == y), ("z", picked == y)):
        for state in (False, True):
            group = np.zeros(len(y), dtype=bool)
            group[edges] = correct[r] == state
            masks[f"previous_{name}_{'correct' if state else 'wrong'}"] = group
    summary = {"n": len(y), "edges": len(r), "true_pair_counts": truth_transition.tolist(), "views": {}, "slopes": {}}
    pair_views, slopes = {}, {}
    for name, force in views.items():
        edge_z, pi, main, conditional, joint = evaluate_pairs(u[edges], np.zeros_like(u[r]) if name == "uniform_previous"
                                                            else u[r], force, ye, yr)
        logits = u.copy()
        logits[edges] = edge_z
        counterfactual = logits.argmax(1)
        pair_views[name] = (logits, conditional, joint)
        # Use the committed prediction for the learned view in the event of an exact FP32 tie.
        if name == "learned":
            close(logits, actual)
            close(pi.sum(1), probability[edges])
            for key, expected in (("pi", pi), ("main_nll", main), ("joint_nll", joint),
                                  ("conditional_nll", conditional), ("chain_residual", joint - main - conditional)):
                close(np.asarray([keys[i][key] for i in index]).reshape(expected.shape), expected)
            close(array("correction")[edges], edge_z - u[edges])
            counterfactual = picked
        summary["views"][name] = {k: migrations(y, u.argmax(1), counterfactual, group) for k, group in masks.items()}
        if name in ("zero", "learned"):
            slope = persistence_slopes(pi, ye, yr)
            slopes[name] = slope
            summary["slopes"][name] = {k: {"edge_mean": slope[group[edges]].mean(0).tolist() if (group & edges).any() else None,
                                               "per_population_utterance": (slope[group[edges]].sum(0) / len(y)).tolist()}
                                           for k, group in masks.items()}

    summary["slope_order"] = ["main", "conditional", "main_plus_half_conditional"]
    q, d = array("q"), array("d")
    q_norm, d_norm = np.linalg.norm(q, axis=1), np.linalg.norm(d, axis=1)
    summary["representation"] = {"q_rms": float(np.sqrt(np.mean(q ** 2))), "d_rms": float(np.sqrt(np.mean(d ** 2))),
                                 "q_zero": int((q_norm == 0).sum()), "d_zero": int((d_norm == 0).sum()),
                                 "supported_edges_TA_TV": np.sum([k["edge_support"] for k in keys], axis=0).tolist(),
                                 "pair_rms": {k: float(np.sqrt(np.mean(array(k) ** 2)))
                                              for k in ("TA", "TV", "g_TA", "g_TV")}}
    summary["static_potential"] = np.asarray(static_potential).tolist()
    scope = {"endpoint": endpoint, "population": population}
    edge_number = {i: j for j, i in enumerate(index)}
    details = []
    for i, row in enumerate(rows):
        e = edge_number.get(i)
        saved = {}
        for name, (logits, conditional, joint) in pair_views.items():
            saved[name] = {"z": logits[i].tolist(), "main_nll": float(-log_prob(logits[i])[y[i]]),
                           "conditional_nll": float(conditional[e]) if e is not None else None,
                           "joint_nll": float(joint[e]) if e is not None else None}
        norm = q_norm[i] * d_norm[i]
        details.append({**scope, **{k: row[k] for k in ("dialogue_id", "utterance_id", "position", "speaker", "slot", "true_label")},
                        **keys[i], "edge_gap": int(gap[i]) if e is not None else None,
                        "truth_group": "FIRST" if e is None else "STABLE" if stable[i] else "SHIFT",
                        "q_norm": float(q_norm[i]), "d_norm": float(d_norm[i]),
                        "q_d_cosine": float(q[i] @ d[i] / norm) if norm else None,
                        "views": saved, "persistence_slopes": {k: s[e].tolist() for k, s in slopes.items()}
                        if e is not None else None})
    return summary, details


def artifacts(result, baseline, *, synthetic):
    validate_hold(result)
    if result["experiment"]["arm"] != ARM or result["synthetic_only"] is not synthetic:
        raise ValueError("wrong C005 result identity")
    epochs = result["history"]
    best = min(epochs, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))
    if best["epoch"] != result["best_epoch"]:
        raise ValueError("Best disagrees with the frozen selector")
    rows, metrics = result["Best"]["predictions"], result["Best"]["metrics"]
    correct = sum(r["true_label"] == r["predicted_label"] for r in rows)
    limits = result["experiment"]["screen"]
    passed = correct >= limits["minimum_correct"] and metrics["weighted_f1"] >= limits["minimum_weighted_f1"]
    decision = "SYNTHETIC_ONLY" if synthetic else "GO_TO_CONFIRM" if passed else "PERFORMANCE_STOP"
    report = {**HOLD, "gate": {"decision": decision, "correct": correct, "targets": len(rows),
                              "weighted_f1": metrics["weighted_f1"],
                              "ideal_correct_reached": not synthetic and correct >= limits["ideal_correct"]},
              "endpoints": {}, "evidence_scope": "SYNTHETIC_ONLY" if synthetic else "PROTOCOL_A_DEV"}
    predictions, detail, confusion, classes = [], [], [], []
    for endpoint, epoch in zip(ENDPOINTS, (best, epochs[-1])):
        end = result[endpoint]
        report["endpoints"][endpoint] = {}
        for population, rows, metrics in (("Dev", end["predictions"], end["metrics"]),
                                          ("Fit", end["fit_predictions"], end["fit_metrics"])):
            if metrics != epoch[population.lower()]:
                raise ValueError("endpoint metrics differ from the original epoch")
            checked = evaluate_endpoint({"metrics": metrics, "predictions": rows})
            summary, records = mechanism_evidence(rows, endpoint=endpoint, population=population,
                                                  static_potential=end["static_potential"], synthetic=synthetic)
            if population == "Dev" and baseline:
                prior = baseline[endpoint]["predictions"]
                summary["vs_v1"] = compare_population(prior, rows, bootstrap=not synthetic)
                predictions.append(("V1", endpoint, population, prior))
            report["endpoints"][endpoint][population] = {**checked, **summary}
            predictions.append((ARM, endpoint, population, rows))
            detail.extend(records)
            for truth, counts in enumerate(checked["confusion_matrix"]):
                confusion.append({"endpoint": endpoint, "population": population, "truth": truth, "counts": counts,
                                  "row_fraction": [n / sum(counts) if sum(counts) else 0. for n in counts]})
            classes.extend({"endpoint": endpoint, "population": population, **row} for row in checked["per_class"])
    trajectory = [{"epoch": row["epoch"], "best": row["epoch"] == result["best_epoch"], "seconds": row["seconds"],
                   "fit_seconds": row["fit_seconds"], "dev_seconds": row["dev_seconds"],
                   "gpu_peak_bytes": row["gpu_peak_bytes"], "gpu_peak_reserved_bytes": row["gpu_peak_reserved_bytes"],
                   **{f"{s}_{k}": v for s in ("fit", "dev") for k, v in row[s].items()}} for row in epochs]
    updates = [dict(epoch=row["epoch"], **step) for row in epochs for step in row["steps"]]
    return report, {"predictions.csv": prediction_csv(predictions), "mechanism.csv": table(detail),
                    "trajectory.csv": table(trajectory), "updates.csv": table(updates),
                    "confusion.csv": table(confusion), "per_class.csv": table(classes)}


def plot_curves(directory, *, synthetic):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with (directory / "trajectory.csv").open(encoding="utf-8", newline="") as handle:
        epochs = list(csv.DictReader(handle))
    with (directory / "updates.csv").open(encoding="utf-8", newline="") as handle:
        updates = list(csv.DictReader(handle))
    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flat
    for ax, key, label in zip(axes, ("accuracy", "weighted_f1", "loss"), ("Accuracy", "Weighted F1", "Hard CE")):
        for split in ("fit", "dev"):
            ax.plot([int(r["epoch"]) for r in epochs], [float(r[f"{split}_{key}"]) for r in epochs], label=split)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    axes[3].plot([int(r["step"]) for r in updates], [float(r["objective"]) for r in updates])
    axes[3].set(xlabel="Optimizer step", ylabel="Train objective")
    fig.suptitle(f"{ARM} · {'CPU synthetic' if synthetic else 'Protocol A'}")
    for extension in ("svg", "png"):
        fig.savefig(directory / f"curves.{extension}", dpi=140)
