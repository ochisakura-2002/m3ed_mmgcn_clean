"""Export and verify E1 Train/Dev evidence using the frozen classification metrics."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

import numpy as np

from models.multidag_cl.ta_v0 import LABEL_VOCAB
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, transitions
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import METRICS, plot_tables, write_table
from scripts.analysis.models.multidag_cl.post_ph.metrics import reliability
from scripts.runtime.multidag_cl_group_isolated.evaluation import hard_label_scores, validate_predictions
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report


SCHEMA = "ct_multidag_e1_analysis_v1"
PROTOCOL = "ORIGINAL_CT_MULTIDAG_DEV"
MATCHED = (("A", "A0"), ("B", "B0"))
CANDIDATES = {arm for pair in MATCHED for arm in pair}
ENDPOINTS = ("Best", "E30")
GROUPS = ("SHIFT", "STABLE", "NO_HISTORY")
CLASSES = tuple(LABEL_VOCAB)
A_FIELDS = {f"{modality}_{field}" for modality in ("audio", "visual") for field in (
    "available", "reference_seen", "first_observation", "missing", "reference_norm", "change_norm", "projected_norm",
)} | {f"depth{level}_{track}_norm" for level in (2, 4) for track in ("same", "other")} | {
    "residual_norm", "residual_to_main_logits",
}
B_FIELDS = {"text_confidence", "text_margin", "extra_residual_norm", "extra_saturation_fraction"}
TABLES = ("trajectory", "training_objective", "optimizer_steps", "overall_metrics", "predictions", "per_class",
          "confusion", "reliability", "subgroups", "paired_bootstrap", "paired_bootstrap_e30", "r_d_net", "verdicts", "resources",
          "mechanism", "mechanism_summary", "diagnostic_losses", "gradient_routing", "checkpoint_identity")
FIGURES = {
    "01_accuracy": "trajectory", "02_weighted_f1": "trajectory", "03_hard_label_loss": "trajectory",
    "04_training_objective_loss": "training_objective", "05_overall": "overall_metrics",
    "06_classwise": "per_class", "07_history_subgroups": "subgroups", "08_confusion": "confusion",
    "09_paired_bootstrap": "paired_bootstrap", "10_macro_f1": "trajectory", "11_uar": "trajectory",
    "12_mechanism": "mechanism_summary", "13_auxiliary_losses": "training_objective",
}


def apply_verdict(f1_pp, acc_pp, matched_f1_pp):
    if f1_pp < 0.50 or acc_pp < 0:
        return "STOP"
    return "GO" if matched_f1_pp >= 0.25 else "REVIEW"


def _endpoint(predictions, expected, runtime_loss):
    validate_predictions(predictions, expected)
    labels = np.array([label for _, _, label in expected], dtype=int)
    logits = np.array([row["logits"] for row in predictions], dtype=np.float64)
    probs, details = hard_label_scores(logits, labels)
    actual_probs = np.array([row["probabilities"] for row in predictions], dtype=np.float64)
    if (actual_probs.shape != probs.shape or np.any(actual_probs < 0) or np.any(actual_probs > 1)
            or not np.allclose(probs, actual_probs, atol=1e-7, rtol=1e-6)):
        raise ValueError("Dev probabilities differ from the checked six-class softmax")
    picked = logits.argmax(axis=1)
    if not np.array_equal(picked, [row["predicted_label"] for row in predictions]):
        raise ValueError("Dev prediction differs from logit argmax")
    nll = float(details["nll"].mean())
    if not isclose(nll, runtime_loss, abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError("Recomputed NLL differs from the runtime hard-label CE")
    ece, bins = reliability(details["confidence"], picked == labels, 10)
    report = classification_report(labels, picked, loss=runtime_loss)
    auxiliary = {"nll": nll, "brier": float(details["brier"].mean()), "ece10": ece}
    return report, auxiliary, details, bins


def _collect_epochs(tables, arm, history, best, *, epochs, fit_count, dev_count, formal):
    if [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise ValueError(f"{arm}: incomplete or unordered epoch history")
    selected = min(history, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))["epoch"]
    if selected != best:
        raise ValueError(f"{arm}: Best differs from the frozen selector")
    step_number = 0
    sampled_steps = []
    for row in history:
        epoch, steps = row["epoch"], row["steps"]
        for population, count in (("Fit", fit_count), ("Dev", dev_count)):
            values = row[population.lower()]
            if (values["valid_target_count"] != count or not all(isfinite(values[key]) for key in (*METRICS, "loss"))):
                raise ValueError(f"{arm}: invalid {population} metrics at epoch {epoch}")
            tables["trajectory"].append({"arm": arm, "epoch": epoch, "population": population,
                                         **values, "is_best_epoch": epoch == best})
        objective = {"arm": arm, "epoch": epoch, "actual_update_objective": None, "update_hard_ce": None,
                     "text_ce": None, "extra_ce": None, "aux_bce_per_valid": None,
                     "epoch_seconds": row.get("seconds"), "gpu_peak_bytes": row.get("gpu_peak_bytes"),
                     "gpu_peak_reserved_bytes": row.get("gpu_peak_reserved_bytes")}
        # A blank legacy field keeps the unchanged PIL plot reader usable for E1.
        fit_steps = sum(s["valid_targets"] for s in steps)
        if steps:
            if (fit_steps != fit_count or (formal and len(steps) != 7)
                    or [s["step"] for s in steps] != list(range(step_number + 1, step_number + 1 + len(steps)))):
                raise ValueError(f"{arm}: invalid optimizer updates or Train denominator at epoch {epoch}")
            for target, source in (("actual_update_objective", "objective"), ("update_hard_ce", "hard_ce"),
                                   ("text_ce", "text_ce"), ("extra_ce", "extra_ce")):
                scalars = [s.get(source) for s in steps]
                if source in {"text_ce", "extra_ce"} and arm not in {"B", "B0"}:
                    if any(value is not None for value in scalars):
                        raise ValueError(f"{arm}: spurious auxiliary objective")
                    continue
                if any(value is None or not isfinite(value) for value in scalars):
                    raise ValueError(f"{arm}: missing or nonfinite update component {source}")
                objective[target] = sum(s["valid_targets"] * value for s, value in zip(steps, scalars)) / fit_steps
            wanted = objective["update_hard_ce"] + .10 * (objective["text_ce"] or 0) + .15 * (objective["extra_ce"] or 0)
            if not isclose(wanted, objective["actual_update_objective"], abs_tol=1e-6, rel_tol=1e-6):
                raise ValueError(f"{arm}: observed update objective differs from the registered CE weights")
            step_number += len(steps)
            for step in steps:
                identity = {"arm": arm, "epoch": epoch, "step": step["step"]}
                sample = step.get("gradient_routing_sample")
                if sample is not None:
                    sampled_steps.append(step["step"])
                    for group, quantities in sample.items():
                        if any(value is not None and not isfinite(value) for value in quantities.values()):
                            raise ValueError(f"{arm}: nonfinite sampled gradient routing")
                        tables["gradient_routing"].append({**identity, "parameter_group": group, **quantities})
                tables["optimizer_steps"].append({**identity, **{key: value for key, value in step.items()
                                                    if key != "gradient_routing_sample"}})
        elif arm in CANDIDATES or not isfinite(row["historical_train_update_loss"]):
            raise ValueError(f"{arm}: missing update objective")
        else:
            objective["actual_update_objective"] = objective["update_hard_ce"] = row["historical_train_update_loss"]
        tables["training_objective"].append(objective)
    expected_samples = list(range(1, min(step_number, 2) + 1)) if arm in {"B", "B0"} else []
    if sampled_steps != expected_samples:
        raise ValueError(f"{arm}: sampled objective gradient routing steps disagree")
    return step_number


def _collect_endpoint(tables, arm, endpoint, official, metrics, expected, turns, epoch):
    predictions = official["predictions"]
    report, auxiliary, details, bins = _endpoint(predictions, expected, metrics["loss"])
    if report["metrics"] != official["metrics"] or report["metrics"] != metrics:
        raise ValueError(f"{arm} {endpoint}: Dev metrics differ from the restored checkpoint or trajectory")
    for key in ("per_class", "confusion_matrix"):
        if key in official and official[key] != report[key]:
            raise ValueError(f"{arm} {endpoint}: mismatched evaluator {key}")
    prefix = {"arm": arm, "endpoint": endpoint}
    tables["overall_metrics"].append({**prefix, "epoch": epoch, **metrics, **auxiliary,
        "correct": sum(row["true_label"] == row["predicted_label"] for row in predictions)})
    rows = []
    for index, (turn, raw) in enumerate(zip(turns, predictions)):
        if any(raw.get(key, turn[key]) != turn[key] for key in ("speaker", "position")):
            raise ValueError(f"{arm} {endpoint}: Dev speaker or position changed")
        truth, predicted, previous = raw["true_label"], raw["predicted_label"], turn["previous"]
        rows.append({**prefix, "utterance_id": raw["utterance_id"], "dialogue_id": raw["dialogue_id"],
                     "position": turn["position"], "speaker": turn["speaker"],
                     "true_label_id": truth, "true_label": CLASSES[truth],
                     "predicted_label_id": predicted, "predicted_label": CLASSES[predicted],
                     "shift_group": "NO_HISTORY" if previous is None else "STABLE" if previous[2] == truth else "SHIFT",
                     "predecessor_id": previous[1] if previous else None, "is_error": truth != predicted,
                     **{k: float(details[k][index]) for k in ("confidence", "nll", "brier")},
                     **{f"logit_{k}": v for k, v in zip(CLASSES, raw["logits"])},
                     **{f"prob_{k}": v for k, v in zip(CLASSES, raw["probabilities"])}})
    tables["predictions"].extend(rows)
    for name, records in (("per_class", report["per_class"]), ("reliability", bins)):
        tables[name].extend({**prefix, **row} for row in records)
    for i, counts in enumerate(report["confusion_matrix"]):
        tables["confusion"].extend({**prefix, "true": CLASSES[i], "predicted": CLASSES[j], "count": count,
                                    "row_fraction": count / sum(counts) if sum(counts) else 0.0}
                                   for j, count in enumerate(counts))
    return rows


def _collect_mechanism(tables, arm, endpoint, official, expected):
    if arm not in CANDIDATES:
        return
    rows = official.get("mechanism", [])
    if [r["utterance_id"] for r in rows] != [uid for uid, _, _ in expected]:
        raise ValueError(f"{arm} {endpoint}: incomplete or unordered mechanism coverage")
    fields = A_FIELDS if arm in {"A", "A0"} else B_FIELDS
    for row in rows:
        if not fields.issubset(row) or any(not isfinite(row[key]) for key in fields):
            raise ValueError(f"{arm} {endpoint}: missing or nonfinite mechanism quantities")
    tables["mechanism"].extend({"arm": arm, "endpoint": endpoint, **row} for row in rows)
    for field in sorted(fields):
        values = [row[field] for row in rows]
        tables["mechanism_summary"].append({"arm": arm, "endpoint": endpoint, "field": field,
            "support": len(rows), "mean": float(np.mean(values)), "min": min(values), "max": max(values)})
    if arm in {"B", "B0"}:
        losses = official.get("diagnostic_losses")
        if not losses or any(not isfinite(value) for value in losses.values()):
            raise ValueError(f"{arm} {endpoint}: missing or nonfinite auxiliary diagnostics")
        tables["diagnostic_losses"].append({"arm": arm, "endpoint": endpoint, "population": "Dev", **losses})


def _comparisons(tables, observations, expected, control):
    inverse, weights, draws = bootstrap_draws(expected)
    scores = {(r["arm"], r["endpoint"]): r for r in tables["overall_metrics"]}
    pairs = [(arm, control) for arm in ("A0", "A", "B0", "B")] + list(MATCHED)
    for endpoint in ENDPOINTS:
        sampled = {arm: resampled_metrics(rows, inverse, weights) for (arm, edge), rows in observations.items()
                   if edge == endpoint}
        for arm, ref in pairs:
            after, before = observations[arm, endpoint], observations[ref, endpoint]
            after_wrong, before_wrong = (np.array([row["is_error"] for row in rows]) for rows in (after, before))
            labels = np.array([row["true_label_id"] for row in before])
            groups = np.array([row["shift_group"] for row in before])
            masks = {"ALL": np.ones(len(expected), dtype=bool), **{group: groups == group for group in GROUPS},
                     **{label: labels == index for index, label in enumerate(CLASSES)}}
            for name, mask in masks.items():
                tables["r_d_net"].append({"arm": arm, "control": ref, "endpoint": endpoint, "group": name,
                                           **transitions(before_wrong, after_wrong, mask)})
            for metric in (*METRICS, "nll", "brier", "ece10"):
                scale = 100 if metric in METRICS else 1
                delta = scale * (scores[arm, endpoint][metric] - scores[ref, endpoint][metric])
                lower, upper = np.quantile(scale * (sampled[arm][metric] - sampled[ref][metric]), (.025, .975))
                name = "paired_bootstrap" if endpoint == "Best" else "paired_bootstrap_e30"
                tables[name].append({"arm": arm, "control": ref, "endpoint": endpoint,
                    "metric": metric, "unit": "pp" if scale == 100 else "native", "delta": float(delta),
                    "lower_95": float(lower), "upper_95": float(upper), "delta_pp": float(delta) if scale == 100 else None,
                    "lower_95_pp": float(lower) if scale == 100 else None, "upper_95_pp": float(upper) if scale == 100 else None})
    for arm, match in MATCHED:
        f1, acc = (100 * (scores[arm, "Best"][key] - scores[control, "Best"][key])
                   for key in ("weighted_f1", "accuracy"))
        matched_f1 = 100 * (scores[arm, "Best"]["weighted_f1"] - scores[match, "Best"]["weighted_f1"])
        match_ctrl = 100 * (scores[match, "Best"]["weighted_f1"] - scores[control, "Best"]["weighted_f1"])
        match_acc = 100 * (scores[match, "Best"]["accuracy"] - scores[control, "Best"]["accuracy"])
        decision = apply_verdict(f1, acc, matched_f1)
        tables["verdicts"].append({"arm": arm, "matched": match, "decision": decision, "priority": decision == "GO" and f1 >= 1.0,
            "weighted_f1_pp_vs_ctrl": f1, "accuracy_pp_vs_ctrl": acc, "weighted_f1_pp_vs_matched": matched_f1,
            "matched_weighted_f1_pp_vs_ctrl": match_ctrl, "matched_accuracy_pp_vs_ctrl": match_acc,
            "matched_meets_ctrl_threshold": match_ctrl >= .50 and match_acc >= 0})
    for (arm, endpoint), rows in observations.items():
        for group in GROUPS:
            subset = [row for row in rows if row["shift_group"] == group]
            values = classification_report([r["true_label_id"] for r in subset], [r["predicted_label_id"] for r in subset],
                                           loss=float(np.mean([r["nll"] for r in subset])))["metrics"] if subset else {}
            tables["subgroups"].append({"arm": arm, "endpoint": endpoint, "group": group, "support": len(subset), **values})
    return sha256(draws.astype("<i8").tobytes()).hexdigest()


def render_figures(directory):
    """Rebuild the PIL-compatible core figures and E1-only supplement from CSV."""
    plot_tables(directory)
    import matplotlib.pyplot as plt

    def read(name):
        with (directory / "tables" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(directory / "figures" / f"{name}.{suffix}", dpi=180)
        plt.close(fig)

    rows = read("trajectory")
    arms = tuple(dict.fromkeys(row["arm"] for row in rows))
    colors = dict(zip(arms, plt.get_cmap("tab10").colors))
    for figure, field, label in (("10_macro_f1", "macro_f1", "Macro F1 (%)"), ("11_uar", "uar", "UAR (%)")):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for arm in arms:
            for population in ("Fit", "Dev"):
                selected = [r for r in rows if r["arm"] == arm and r["population"] == population]
                ax.plot([int(r["epoch"]) for r in selected], [100 * float(r[field]) for r in selected],
                        label=f"{arm} {population}", color=colors[arm], linestyle="--" if population == "Fit" else "-")
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend(ncol=2, fontsize=8)
        save(fig, figure)
    mechanism = read("mechanism_summary")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, field in zip(axes.flat, ("audio_change_norm", "visual_change_norm", "text_margin", "extra_residual_norm")):
        selected = [r for r in mechanism if r["field"] == field and r["endpoint"] == "Best"]
        ax.bar([r["arm"] for r in selected], [float(r["mean"]) for r in selected],
               color=[colors[r["arm"]] for r in selected])
        ax.set_title(field.replace("_", " "))
    save(fig, "12_mechanism")
    rows = read("training_objective")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for arm in ("B0", "B"):
        selected = [r for r in rows if r["arm"] == arm]
        for field, label, style in (("text_ce", "Text", "--"), ("extra_ce", "AV extra", "-")):
            ax.plot([int(r["epoch"]) for r in selected], [float(r[field]) for r in selected],
                    label=f"{arm} {label}", color=colors[arm], linestyle=style)
    ax.set(xlabel="Epoch", ylabel="Auxiliary hard-label CE")
    ax.legend(fontsize=8)
    save(fig, "13_auxiliary_losses")
    figure_source = {f"figures/{figure}.{suffix}": f"tables/{table}.csv"
                     for figure, table in FIGURES.items() for suffix in ("png", "svg")}
    write_json_atomic(directory / "figure_sources.json", figure_source)
    with (directory / "FIGURE_INDEX.md").open("a", encoding="utf-8") as stream:
        for figure in tuple(FIGURES)[9:]:
            stream.write(f"- `{figure}.png` / `{figure}.svg` · `tables/{FIGURES[figure]}.csv`\n")


def export_bundle(directory, archive, results, entries, dev, state):
    """Write a staged analysis directory and publish a verified package to a fresh path."""
    directory, archive = Path(directory), Path(archive)
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(archive)
    directory.mkdir(parents=True, exist_ok=True)
    validate_hold(state)
    control = set(results) - CANDIDATES
    if not CANDIDATES.issubset(results) or len(control) != 1 or not control <= {"CTRL", "OFF", "D0"}:
        raise ValueError("E1 analysis requires a certified control and A0/A/B0/B")
    control = control.pop()
    mode, epochs = state["mode"], state["expected_epochs"]
    if mode not in {"synthetic", "formal"} or type(epochs) is not int or not 1 <= epochs <= 30:
        raise ValueError("Invalid E1 analysis mode or epoch count")
    formal = mode == "formal"
    expected = [tuple(row) for row in entries]
    if not expected or len({uid for uid, _, _ in expected}) != len(expected):
        raise ValueError("Dev population is empty or contains duplicate IDs")
    turns = [row for index in range(len(dev)) for row in dialogue_history(dev[index])]
    if [(row["utterance_id"], row["dialogue_id"], row["true_label"]) for row in turns] != expected:
        raise ValueError("Dev metadata differs from the authenticated prediction order")
    fit_count = results[control]["history"][0]["fit"]["valid_target_count"]
    if formal and (len(expected), len(dev), fit_count, epochs) != (980, 20, 4830, 30):
        raise ValueError("Formal E1 population or budget differs from the frozen protocol")

    tables, observations = defaultdict(list), {}
    for arm in (control, "A0", "A", "B0", "B"):
        result = results[arm]
        validate_hold(result, legacy=arm == "D0")
        history, best = result["history"], result["best_epoch"]
        performed = _collect_epochs(tables, arm, history, best, epochs=epochs, fit_count=fit_count,
                                    dev_count=len(expected), formal=formal)
        if (arm != "D0" or performed) and performed != result["optimizer_steps"]:
            raise ValueError(f"{arm}: optimization evidence count does not match the run")
        for endpoint, epoch in (("Best", best), ("E30", epochs)):
            official = result[endpoint]
            observations[arm, endpoint] = _collect_endpoint(tables, arm, endpoint, official,
                history[epoch - 1]["dev"], expected, turns, epoch)
            _collect_mechanism(tables, arm, endpoint, official, expected)
        checkpoint_items = result["checkpoints"]
        if not checkpoint_items or any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in checkpoint_items.values()):
            raise ValueError(f"{arm}: missing or malformed checkpoint identity")
        checkpoints = result.get("checkpoint_paths", {})
        tables["checkpoint_identity"].extend({"arm": arm, "checkpoint": name, "path": checkpoints.get(name, name), "sha256": digest}
                                             for name, digest in checkpoint_items.items())
        train_params = result["parameter_count"]
        deploy_params = result.get("deployment_parameter_count", train_params)
        if formal and (train_params, deploy_params) != {
            "A": (1660578, 1660578), "A0": (1660578, 1660578),
            "B": (1666896, 1638306), "B0": (1666896, 1638306),
        }.get(arm, (1638306, 1638306)):
            raise ValueError(f"{arm}: model parameter count differs from the science contract")
        tables["resources"].append({"arm": arm, "train_parameters": train_params, "deploy_parameters": deploy_params,
            "new_optimizer_updates": performed, "total_epoch_seconds": sum(r["seconds"] for r in history) if performed else None,
            "train_update_seconds": sum(s["update_seconds"] for r in history for s in r["steps"]) if performed else None,
            "gpu_peak_allocated_bytes": max((r.get("gpu_peak_bytes") or 0 for r in history), default=0) or None,
            "gpu_peak_reserved_bytes": max((r.get("gpu_peak_reserved_bytes") or 0 for r in history), default=0) or None})
    draw_sha = _comparisons(tables, observations, expected, control)
    if not formal:
        for record in tables["verdicts"]:
            record.update(threshold_fixture=record["decision"], decision="SYNTHETIC_ONLY", priority=False)
    table_dir = directory / "tables"
    table_dir.mkdir(exist_ok=False)
    for table in TABLES:
        write_table(table_dir / f"{table}.csv", tables[table])
    population = {"fit_utterances": fit_count, "dev_utterances": len(expected), "dev_dialogues": len(dev)}
    protocol = {**HOLD, "schema": SCHEMA, "protocol": PROTOCOL, "mode": mode, "epochs": epochs, "control": control,
                "population": population, "labels": list(CLASSES), "endpoint_alias": "E30" if formal else f"E{epochs}",
                "population_sha256": _population_digest(expected), "classification_units": "fractions; differences in pp",
                "nll_definition": "float64 logsumexp hard label mean; evaluator CE from valid-target weighted batches",
                "brier_definition": "mean summed squared six-class probability error", "ece_bins": 10,
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_draws_sha256": draw_sha, "bootstrap_unit": "whole Dev dialogue"}
    write_json_atomic(directory / "analysis_protocol.json", protocol)
    write_json_atomic(directory / "analysis_state.json", state)
    write_json_atomic(directory / "run_identity.json", {arm: {
        key: result[key] for key in ("experiment", "initialization", "batch_pairing", "optimizer_steps", "checkpoints", "checkpoint_paths")
        if key in result} for arm, result in results.items()})
    report = ["# E1 分析回传", "", f"运行类型为 `{mode}`，共享对照为 `{control}`。",
              f"终点字段 `E30` 对应实际第 {epochs} 轮。Test 保持 HOLD。", "",
              "| 候选 | 首筛建议 | 相对 CTRL 的 W-F1 pp | 相对匹配臂的 W-F1 pp |", "|---|---|---:|---:|"]
    report.extend(f"| {r['arm']} | {r['decision']} | {r['weighted_f1_pp_vs_ctrl']:+.6f} | "
                  f"{r['weighted_f1_pp_vs_matched']:+.6f} |" for r in tables["verdicts"])
    report.extend(["", "正式对话簇区间描述已反复开发的 Ses04 原 Dev 固定模型。更多种子与跨演员结论需要独立证据。",
                   "合成结果只用于工程验收。" if not formal else "首筛建议由 GPT 和用户最终裁决。"])
    (directory / "RESULTS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    shutil.copyfile(Path(__file__), directory / "e1_analysis.py")
    shutil.copyfile(Path(__file__).with_name("pil_screen_analysis.py"), directory / "pil_screen_analysis.py")
    render_figures(directory)
    inventory = _inventory(directory)
    with (directory / "SHA256SUMS.txt").open("x", encoding="utf-8", newline="\n") as stream:
        stream.writelines(f"{digest}  {name}\n" for name, digest in sorted(inventory.items()))
    inventory["SHA256SUMS.txt"] = sha256_file(directory / "SHA256SUMS.txt")
    write_json_atomic(directory / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "protocol": PROTOCOL,
                                                   "mode": mode, "status": "PASS", "files": inventory})
    digest = pack_verified(directory, archive, inventory)
    verdicts = verify_bundle(archive)
    if verdicts["archive_sha256"] != digest:
        raise ValueError("E1 archive SHA changed after packaging")
    return {**verdicts, "verdicts": tables["verdicts"]}


def _population_digest(rows):
    return sha256(json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _inventory(directory):
    inventory = {}
    forbidden = {".pt", ".pth", ".pkl", ".npy", ".npz", ".ckpt", ".pickle"}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or path.suffix in forbidden or "checkpoints" in path.relative_to(directory).parts:
            raise ValueError(f"Unexpected weights, features or link in lightweight bundle: {path.name}")
        if path.is_file():
            inventory[path.relative_to(directory).as_posix()] = sha256_file(path)
    return inventory


def _verify_predictions(read_csv, protocol, arms):
    overall = read_csv("overall_metrics")
    endpoints = {(arm, endpoint) for arm in arms for endpoint in ENDPOINTS}
    if len(overall) != len(endpoints) or {(r["arm"], r["endpoint"]) for r in overall} != endpoints:
        raise ValueError("Missing or repeated E1 endpoint metrics")
    predictions, classes, confusion = (read_csv(name) for name in ("predictions", "per_class", "confusion"))
    count = protocol["population"]["dev_utterances"]
    if (len(predictions), len(classes), len(confusion)) != (count * len(endpoints), 6 * len(endpoints), 36 * len(endpoints)):
        raise ValueError("Archived E1 prediction, class or confusion row count changed")
    for scores in overall:
        arm, endpoint = scores["arm"], scores["endpoint"]

        def selected(rows):
            return [r for r in rows if (r["arm"], r["endpoint"]) == (arm, endpoint)]

        rows = selected(predictions)
        entries = [(r["utterance_id"], r["dialogue_id"], int(r["true_label_id"])) for r in rows]
        if (len(rows) != count or len({uid for uid, _, _ in entries}) != count
                or _population_digest(entries) != protocol["population_sha256"]):
            raise ValueError(f"{arm} {endpoint}: archived Dev population differs from the frozen order")
        recovered = [{"utterance_id": uid, "dialogue_id": did, "true_label": label,
                      "predicted_label": int(row["predicted_label_id"]),
                      "logits": [float(row[f"logit_{k}"]) for k in CLASSES],
                      "probabilities": [float(row[f"prob_{k}"]) for k in CLASSES]}
                     for (uid, did, label), row in zip(entries, rows)]
        report, diagnostic, _, _ = _endpoint(recovered, entries, float(scores["loss"]))
        for key, actual in {**report["metrics"], **diagnostic}.items():
            if not isclose(actual, float(scores[key]), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{arm} {endpoint}: archived predictions do not reproduce {key}")
        if sum(row["true_label"] == row["predicted_label"] for row in recovered) != int(scores["correct"]):
            raise ValueError(f"{arm} {endpoint}: archived correct count changed")
        per_class = selected(classes)
        if len(per_class) != len(CLASSES) or any(
            row["label"] != expected["label"] or any(float(row[k]) != expected[k] for k in ("precision", "recall", "f1", "support"))
            for row, expected in zip(per_class, report["per_class"])
        ):
            raise ValueError(f"{arm} {endpoint}: archived class metrics changed")
        matrix = report["confusion_matrix"]
        archived = selected(confusion)
        expected = [(CLASSES[i], CLASSES[j], n, n / sum(matrix[i]) if sum(matrix[i]) else 0.0)
                    for i in range(6) for j, n in enumerate(matrix[i])]
        if [(r["true"], r["predicted"], int(r["count"]), float(r["row_fraction"])) for r in archived] != expected:
            raise ValueError(f"{arm} {endpoint}: archived confusion counts or row denominator changed")


def verify_bundle(archive):
    """Verify the archive inventory, replot file bindings and exported predictions."""
    archive = Path(archive)
    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()
        names = {item.name for item in members}
        if len(members) != len(names) or any(not item.isfile() or "\\" in item.name or ":" in item.name
                or PurePosixPath(item.name).is_absolute() or ".." in PurePosixPath(item.name).parts for item in members):
            raise ValueError("E1 archive contains non-regular, unsafe or duplicate members")

        def read(name):
            with package.extractfile(name) as stream:
                return stream.read()

        def read_csv(name):
            reader = csv.DictReader(StringIO(read(f"tables/{name}.csv").decode("utf-8")))
            rows = list(reader)
            if not rows or len(set(reader.fieldnames)) != len(reader.fieldnames) or any(None in row for row in rows):
                raise ValueError(f"E1 archive table is empty or malformed: {name}")
            return rows

        raw_manifest = read(MANIFEST_NAME)
        manifest = json.loads(raw_manifest)
        protocol = json.loads(read("analysis_protocol.json"))
        state = json.loads(read("analysis_state.json"))
        for record in (manifest, protocol, state):
            validate_hold(record)
        if manifest["schema"] != SCHEMA or protocol["schema"] != SCHEMA or manifest["status"] != "PASS":
            raise ValueError("Unsupported or incomplete E1 archive schema")
        mode = protocol["mode"]
        if manifest["mode"] != mode or state["mode"] != mode or mode not in {"synthetic", "formal"}:
            raise ValueError("Inconsistent E1 archive run mode")
        expected_figures = {f"figures/{figure}.{suffix}": f"tables/{table}.csv"
                            for figure, table in FIGURES.items() for suffix in ("png", "svg")}
        required = set(expected_figures) | {f"tables/{table}.csv" for table in TABLES} | {
            "analysis_protocol.json", "analysis_state.json", "run_identity.json", "figure_sources.json",
            "FIGURE_INDEX.md", "RESULTS.md", "e1_analysis.py", "pil_screen_analysis.py", "SHA256SUMS.txt", MANIFEST_NAME,
        }
        inventory = manifest["files"]
        if (not required <= names or set(inventory) | {MANIFEST_NAME} != names
                or any(sha256(read(name)).hexdigest() != digest for name, digest in inventory.items())):
            raise ValueError("E1 archive inventory, required artifacts or member SHA-256 mismatch")
        if read("SHA256SUMS.txt").decode("utf-8") != "".join(
            f"{digest}  {name}\n" for name, digest in sorted(inventory.items()) if name != "SHA256SUMS.txt"
        ):
            raise ValueError("E1 archive checksum report differs from the sealed inventory")
        if json.loads(read("figure_sources.json")) != expected_figures or any(not read(name) for name in expected_figures):
            raise ValueError("E1 archive lacks figures or structured figure sources")
        if protocol["labels"] != list(CLASSES) or protocol["bootstrap_seed"] != BOOTSTRAP_SEED or protocol[
            "bootstrap_resamples"
        ] != BOOTSTRAP_RESAMPLES or protocol["epochs"] != state["expected_epochs"]:
            raise ValueError("E1 archive evaluation contract changed")
        epochs = protocol["epochs"]
        arms = CANDIDATES | {protocol["control"]}
        if set(json.loads(read("run_identity.json"))) != arms:
            raise ValueError("Incomplete E1 arm identity")
        trajectory = read_csv("trajectory")
        expected_grid = {(arm, str(epoch), pop) for arm in arms for epoch in range(1, epochs + 1) for pop in ("Fit", "Dev")}
        if len(trajectory) != len(expected_grid) or {(r["arm"], r["epoch"], r["population"]) for r in trajectory} != expected_grid:
            raise ValueError("E1 archive has incomplete or repeated learning curve rows")
        _verify_predictions(read_csv, protocol, arms)
    return {"archive_sha256": sha256_file(archive), "manifest_sha256": sha256(raw_manifest).hexdigest(),
            "archive_bytes": archive.stat().st_size, "mode": mode}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "replot"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--destination", type=Path, help="fresh destination required for replot")
    args = parser.parse_args(argv)
    if args.action == "verify":
        if args.destination is not None:
            parser.error("--destination only applies to replot")
        print(json.dumps(verify_bundle(args.path), sort_keys=True))
    else:
        if args.destination is None or args.destination.exists() or args.destination.is_symlink():
            parser.error("replot requires a fresh --destination directory")
        source = (args.path / "tables").resolve(strict=True)
        if source in args.destination.resolve().parents:
            parser.error("replot destination cannot be inside its source tables")
        shutil.copytree(source, args.destination / "tables")
        render_figures(args.destination)


if __name__ == "__main__":
    main()
