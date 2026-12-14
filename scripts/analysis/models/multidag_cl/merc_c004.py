"""Recompute C004 endpoint diagnostics from saved Fit/Dev rows."""

import csv
import io
import json

import numpy as np

from models.experimental.merc_c004.model import ARM
from scripts.analysis.models.multidag_cl.co_design import evaluate_endpoint, migrations
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import table
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector

ENDPOINTS = ("Best", "E30")
PREDICTION_COLUMNS = ("seed", "mode", "endpoint", "population", "utterance_id", "dialogue_id", "position",
                      "speaker", "slot", "true_label", "predicted_label", "logits", "probabilities")
VIEWS = ("z0", "zC", "zL", "zStar")


def slots(rows):
    trackers = {}
    for row in rows:
        speaker_slots = trackers.setdefault(row["dialogue_id"], {})
        if type(row["speaker"]) is not int or type(row["position"]) is not int:
            raise ValueError("prediction speaker/position must be integer")
        slot = speaker_slots.setdefault(row["speaker"], len(speaker_slots))
        if len(speaker_slots) > 2 or ("slot" in row and (type(row["slot"]) is not int or row["slot"] != slot)):
            raise ValueError("prediction slot differs from dialogue speaker order")
        yield slot


def prediction_csv(entries):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=PREDICTION_COLUMNS)
    writer.writeheader()
    for mode, endpoint, population, rows in entries:
        for row, slot in zip(rows, slots(rows)):
            record = {**row, "seed": 100, "mode": mode, "endpoint": endpoint, "population": population, "slot": slot}
            for key in ("logits", "probabilities"):
                record[key] = json.dumps(row[key], allow_nan=False)
            writer.writerow({k: record[k] for k in PREDICTION_COLUMNS})
    return stream.getvalue().encode()


def screen(rows, metrics, *, synthetic):
    correct = sum(row["true_label"] == row["predicted_label"] for row in rows)
    if not synthetic and len(rows) != 980:
        raise ValueError("the frozen Dev population is required for the C004 performance decision")
    passed = not synthetic and correct >= 701 and metrics["weighted_f1"] >= .7109162689688828
    decision = "SYNTHETIC_ONLY" if synthetic else "GO_TO_CONFIRM" if passed else "PERFORMANCE_STOP"
    return {"decision": decision, "correct": correct, "targets": len(rows),
            "weighted_f1": metrics["weighted_f1"], "ideal_correct_reached": not synthetic and correct >= 706}


def mechanisms(rows, *, endpoint, population, v1=None):
    _, y, picked, actual, _, _ = vector(rows)
    arrays = {k: np.asarray([r["c004"][k] for r in rows], dtype=np.float64)
              for k in (*VIEWS, "history_term", "joint_term", "product_term")}
    if any(v.shape != actual.shape or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("invalid mechanism logits")
    z0, zc, zl, zs, h, j, p = arrays.values()
    if not np.array_equal(zs, actual):
        raise ValueError("zStar differs from the actual prediction")
    errors = {key: float(np.max(np.abs(delta))) for key, delta in
              (("zC", zc - (z0 + p)), ("zL", zl - (zc + h)), ("zStar", zs - (zl + j)))}
    activity = np.asarray([r["c004"]["corner_activity"] for r in rows])
    crossings = np.asarray([r["c004"]["corner_crossings"] for r in rows])
    if (activity.shape != (len(y), 8) or crossings.shape != (len(y), 6)
            or not np.issubdtype(activity.dtype, np.integer) or not np.issubdtype(crossings.dtype, np.integer)
            or any(np.any((v < 0) | (v > 300)) for v in (activity, crossings))):
        raise ValueError("invalid four-corner activation counts")
    h_centered, j_centered = (a - a.mean(1, keepdims=True) for a in (h, j))
    h_norm, j_norm = (np.linalg.norm(a, axis=1) for a in (h_centered, j_centered))
    direction = h_norm > 0
    control = zl + h_centered * np.divide(j_norm, h_norm, out=np.zeros_like(j_norm), where=direction)[:, None]
    logits = {**{name: arrays[name] for name in VIEWS}, "direction_matched": control}
    decisions = {name: v.argmax(1) for name, v in logits.items()}
    others = np.arange(6)[None, :] != y[:, None]
    margins = {k: v[np.arange(len(y)), y] - np.where(others, v, -np.inf).max(1) for k, v in logits.items()}
    agree = decisions["z0"] == decisions["zC"]
    selections = {"all": np.ones(len(y), dtype=bool), "strict_past": np.array([r["position"] > 0 for r in rows]),
                  "local_agree": agree, "local_disagree": ~agree, "direction_available": direction}
    if v1 is not None:
        v1_rows, local = v1["predictions"], np.asarray(v1["local_logits"])
        ids, _, full, _, _, _ = vector(v1_rows)
        if ids != vector(rows)[0] or local.shape != actual.shape or not np.isfinite(local).all():
            raise ValueError("V1 local/readout rows differ from the C004 Dev keys")
        selections["v1_00_11_agree"] = local.argmax(1) == full
        selections["v1_00_11_disagree"] = ~selections["v1_00_11_agree"]
    shifts = {group: {f"{a}->{b}": migrations(y, decisions[a], decisions[b], selected)
                      for a, b in (("z0", "zC"), ("zC", "zStar"), ("zL", "zStar"), ("zL", "direction_matched"))}
              for group, selected in selections.items()}
    records = [{"endpoint": endpoint, "population": population, "utterance_id": row["utterance_id"],
                "dialogue_id": row["dialogue_id"], "position": row["position"], "speaker": row["speaker"],
                "slot": row["slot"], "true_label": row["true_label"], "strict_past": bool(selections["strict_past"][i]),
                "joint_centered_l2": float(j_norm[i]), "history_centered_l2": float(h_norm[i]),
                "direction_available": bool(direction[i]), "margins": {k: float(v[i]) for k, v in margins.items()},
                "direction_matched_logits": control[i].tolist(), **row["c004"]} for i, row in enumerate(rows)]
    return {"max_additive_reconstruction_error": errors, "direction_coverage": int(direction.sum()),
            "fraction_joint_nonzero": float((j_norm > 0).mean()), "mean_corner_active_fraction": (activity.mean(0) / 300).tolist(),
            "migrations": shifts}, records


def artifacts(result, baseline, *, synthetic):
    validate_hold(result)
    if result["experiment"]["arm"] != ARM or result["synthetic_only"] is not synthetic:
        raise ValueError("wrong C004 result identity")
    epochs = result["history"]
    best = min(epochs, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))
    if best["epoch"] != result["best_epoch"]:
        raise ValueError("Best disagrees with the frozen selector")
    report = {**HOLD, "gate": screen(result["Best"]["predictions"], result["Best"]["metrics"], synthetic=synthetic),
              "endpoints": {}, "evidence_scope": "SYNTHETIC_ONLY" if synthetic else "PROTOCOL_A_DEV"}
    predictions, diagnostic, confusion, classes = [], [], [], []
    for tag, epoch in zip(ENDPOINTS, (best, epochs[-1])):
        end = result[tag]
        report["endpoints"][tag] = {}
        for population, rows, metrics in (("Dev", end["predictions"], end["metrics"]),
                                          ("Fit", end["fit_predictions"], end["fit_metrics"])):
            if metrics != epoch[population.lower()]:
                raise ValueError("endpoint metrics differ from the original epoch")
            checked = evaluate_endpoint({"metrics": metrics, "predictions": rows})
            prior = baseline[tag] if population == "Dev" and baseline else None
            summary, details = mechanisms(rows, endpoint=tag, population=population,
                                          v1=prior if prior and "local_logits" in prior else None)
            if prior:
                summary["vs_v1"] = compare_population(prior["predictions"], rows, bootstrap=not synthetic)
                predictions.append(("V1", tag, population, prior["predictions"]))
            report["endpoints"][tag][population] = {**summary, **checked}
            predictions.append((ARM, tag, population, rows))
            diagnostic.extend(details)
            for truth, counts in enumerate(checked["confusion_matrix"]):
                confusion.append({"endpoint": tag, "population": population, "truth": truth, "counts": counts,
                                  "row_fraction": [n / sum(counts) if sum(counts) else 0. for n in counts]})
            classes.extend({"endpoint": tag, "population": population, **r} for r in checked["per_class"])
    trajectory = [{"epoch": r["epoch"], "best": r["epoch"] == result["best_epoch"], "seconds": r["seconds"],
                   "gpu_peak_bytes": r["gpu_peak_bytes"], "gpu_peak_reserved_bytes": r["gpu_peak_reserved_bytes"],
                   **{f"{s}_{k}": v for s in ("fit", "dev") for k, v in r[s].items()}} for r in epochs]
    updates = [dict(epoch=r["epoch"], **step) for r in epochs for step in r["steps"]]
    return report, {"predictions.csv": prediction_csv(predictions), "mechanism.csv": table(diagnostic),
                    "trajectory.csv": table(trajectory), "updates.csv": table(updates),
                    "confusion.csv": table(confusion), "per_class.csv": table(classes)}


def plot_curves(directory, *, synthetic):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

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
