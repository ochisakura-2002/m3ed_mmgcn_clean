"""Produce and revalidate a lightweight PM Train/Dev return."""

from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import tarfile

import numpy as np

from models.experimental.multidag_cl_design006_pair_moment import ARM, PARAMETERS, PRODUCT
from scripts.analysis.models.multidag_cl.deep_integrated_003_analysis import CLASSIFICATION, _campaign_epochs
from scripts.analysis.models.multidag_cl.design003_p2_analysis import trajectory_endpoints
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _inventory, _population_digest, _verify_predictions
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, pair_confusions, transitions
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members, require
from scripts.runtime.multidag_cl_design003_p2.history import F0
from scripts.runtime.multidag_cl_design006_pair_moment.runtime import Runtime
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report

from . import design006_pair_moment_plots as plots


SCHEMA = "merc_design006_pm_plot_ready_v1"
ENDPOINTS = ("Best", "E30")


def first_screen(best, reference):
    require(best["valid_target_count"] == 980 and reference["valid_target_count"] == 980
            and reference["correct"] == 695, "formal screen populations or certified P correct count differ")
    correct, f1 = best["correct"], best["weighted_f1"]
    gain = f1 - reference["weighted_f1"]
    signal = (correct >= 696 and f1 >= .71) or (correct >= reference["correct"] and
                                               f1 >= reference["weighted_f1"] + .005)
    return {"status": "RESEARCH_REVIEW_REQUIRED", "positive_best_signal": signal,
            "acc_correct": correct, "weighted_f1": f1, "delta_weighted_f1_vs_p": gain,
            "next_training_authorized": False}


def add_comparisons(tables, observations, expected):
    inverse, weights, draws = bootstrap_draws(expected)
    scores = {(r["arm"], r["endpoint"]): r for r in tables["overall_metrics"] + tables["historical_endpoints"]}
    for (arm, endpoint), rows in observations.items():
        truth = np.array([r["true_label_id"] for r in rows])
        pred = np.array([r["predicted_label_id"] for r in rows])
        groups = np.array([r["shift_group"] for r in rows])
        for group in ("SHIFT", "STABLE", "NO_HISTORY"):
            mask = groups == group
            nll = [r["nll"] for r, picked in zip(rows, mask) if picked]
            metrics = classification_report(truth[mask].tolist(), pred[mask].tolist(),
                                            loss=float(np.mean(nll)))["metrics"] if nll else {}
            tables["subgroups"].append({"arm": arm, "endpoint": endpoint, "group": group,
                                        "support": len(nll), **metrics})
        if arm != ARM:
            continue
        paired = [k for k in (PRODUCT, F0) if (k, endpoint) in observations]
        boot = resampled_metrics(rows, inverse, weights) if paired else None
        for control in paired:
            reference = observations[control, endpoint]
            ref_boot = resampled_metrics(reference, inverse, weights)
            old = np.array([r["predicted_label_id"] for r in reference])
            identity = {"arm": ARM, "control": control, "endpoint": endpoint}
            for group in ("ALL", "SHIFT", "STABLE", "NO_HISTORY"):
                mask = np.ones(len(rows), dtype=bool) if group == "ALL" else groups == group
                tables["r_d_net"].append({**identity, "group": group, **transitions(old != truth, pred != truth, mask)})
            tables["confusion_migrations"].extend({**identity, **r} for r in pair_confusions(truth, old, pred))
            for metric in (*CLASSIFICATION, "nll", "brier", "ece10"):
                lo, hi = np.quantile(boot[metric] - ref_boot[metric], (.025, .975))
                tables["paired_bootstrap"].append({**identity, "metric": metric, "unit": "fraction",
                    "delta": scores[ARM, endpoint][metric] - scores[control, endpoint][metric],
                    "lower_95": float(lo), "upper_95": float(hi)})
    return sha256(draws.astype("<i8").tobytes()).hexdigest()


def collect_history(tables, observations, sources, history, expected, turns):
    for control in (PRODUCT, F0):
        refs = history["references"][control]
        sources[control] = refs["trajectory"]
        tables["historical_trajectory"].extend({**row, "arm": control} for row in refs["trajectory"])
        for endpoint in ENDPOINTS:
            report = refs[endpoint]
            if "predictions" in report:
                scratch = defaultdict(list)
                observations[control, endpoint] = _collect_endpoint(scratch, control, endpoint, report,
                    report["metrics"], expected, turns, report["epoch"])
                for name, rows in scratch.items():
                    key = "historical_endpoints" if name == "overall_metrics" else f"historical_{name}"
                    if name == "overall_metrics":
                        rows = [{**r, "predictions_status": "PRESENT"} for r in rows]
                    tables[key].extend(rows)
            else:
                tables["historical_endpoints"].append({"arm": control, "endpoint": endpoint,
                    "epoch": report["epoch"], **report["metrics"], "predictions_status": "NA",
                    "reason": "No authenticated utterance predictions for this endpoint"})
    tables["historical_availability"] = [
        {"arm": PRODUCT, "fit_trajectory": "PRESENT", "Best_predictions": "PRESENT", "E30_predictions": "PRESENT"},
        {"arm": F0, "fit_trajectory": "NA", "Best_predictions": "PRESENT",
         "E30_predictions": "PRESENT" if (F0, "E30") in observations else "NA"},
    ]
    return next(r for r in tables["historical_endpoints"] if (r["arm"], r["endpoint"]) == (PRODUCT, "Best"))


def export(directory, archive, *, result, dev, expected, state, receipt, tape, history):
    for record in (state, result, receipt):
        validate_hold(record)
    formal = state["mode"] == "formal"
    turns = [row for sample in dev for row in dialogue_history(sample)]
    require([(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in turns] == list(expected),
            "PM analysis Dev identity differs")
    tables, observations = defaultdict(list), {}
    _campaign_epochs(tables, ARM, result, state["epochs"])
    steps = [s for row in result["history"] for s in row["steps"]]
    batches = [b for epoch in sorted(tape["train"], key=int) for b in tape["train"][epoch]]
    require([(s["batch_sha256"], s["dialogue_ids_json"], s["valid_targets"]) for s in steps]
            == [(b["sha256"], b["dialogue_ids"], b["valid_targets"]) for b in batches]
            and Runtime.signature_from_row(steps[0]) == receipt["pairing"]["dropout_rng"],
            "PM actual updates differ from approved tape or first update")
    for endpoint, epoch in zip(ENDPOINTS, (result["best_epoch"], state["epochs"])):
        observations[ARM, endpoint] = _collect_endpoint(tables, ARM, endpoint, result[endpoint],
            result["history"][epoch - 1]["dev"], expected, turns, epoch)
    sources = {ARM: tables["trajectory"]}
    verdict = {"status": "SYNTHETIC_NO_SCIENTIFIC_DECISION"}
    if formal:
        reference = collect_history(tables, observations, sources, history, expected, turns)
        verdict = first_screen(tables["overall_metrics"][0], reference)
    trajectory_endpoints(tables, sources, formal)
    draws_sha = add_comparisons(tables, observations, expected)
    tables["checkpoint_identity"] = [{"arm": ARM, "checkpoint": name, "sha256": digest,
                                      "path": result["checkpoint_paths"][name]}
                                     for name, digest in sorted(result["checkpoints"].items())]
    protocol = {**HOLD, "schema": SCHEMA, "mode": state["mode"], "epochs": state["epochs"], "arms": [ARM],
                "endpoint_alias": "E30" if formal else f"E{state['epochs']}",
                "population": {"fit_utterances": result["history"][0]["fit"]["valid_target_count"],
                               "dev_utterances": len(expected), "dev_dialogues": len(dev)},
                "population_sha256": _population_digest(expected), "identity_sha256": state["identity_sha256"],
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_draws_sha256": draws_sha, "bootstrap_unit": "whole Dev dialogue", "verdict": verdict}
    table_dir = directory / "tables"
    table_dir.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        if rows:
            write_table(table_dir / f"{key}.csv", rows)
    run = {**{k: v for k, v in result.items() if k not in (*ENDPOINTS, "history")},
           "result_sha256": state["result_sha256"]}
    mechanism = {endpoint: result[endpoint]["mechanism"] for endpoint in ENDPOINTS}
    mechanism["E0"] = receipt["mechanism"]
    for key, value in (("analysis_protocol", protocol), ("batch_state", state), ("run_identity", run),
                       ("preflight", receipt), ("sampler_tape", tape), ("mechanism", mechanism)):
        write_json_atomic(directory / f"{key}.json", value)
    plot_script = Path(plots.__file__)
    (directory / plot_script.name).write_bytes(plot_script.read_bytes())
    (directory / "FIGURE_INDEX.md").write_text("# PM 轨迹图\n\n" + "".join(
        f"- figures/{key}.png 和 figures/{key}.svg 读取 tables/{table}.csv。\n"
        for key, table in plots.FIGURES.items()), encoding="utf-8")
    (directory / "REPORT.md").write_text(
        f"# PM Train/Dev 回传\n\n模式为 {state['mode']}。完成 {result['optimizer_steps']} 次更新，"
        f"Best 为第 {result['best_epoch']} 轮。Test 保持 HOLD。\n\n"
        "Fit 和 Dev 曲线使用各轮固定权重。目标表保留总损失和各支持集合的硬 CE。"
        "历史字段的可用性见历史端点表，同人口预测才进入对话级配对区间。\n", encoding="utf-8")
    plots.render(directory)
    inventory = _inventory(directory)
    sums = directory / "SHA256SUMS.txt"
    sums.write_bytes("".join(f"{v}  {k}\n" for k, v in sorted(inventory.items())).encode())
    inventory[sums.name] = sha256_file(sums)
    write_json_atomic(directory / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "files": inventory, "status": "PASS"})
    staged = directory / "verified.tar.gz"
    pack_verified(directory, staged, inventory)
    verified = verify(staged)
    os.link(staged, archive)
    return verified


def verify(archive, *, redraw=None):
    archive = Path(archive)
    initial_sha = sha256_file(archive)
    with tarfile.open(archive, "r:gz") as bundle:
        index = members(bundle)
        require(all(item.isfile() for item in index.values()), "PM archive contains a non-file member")

        def raw(name):
            return bundle.extractfile(index[name]).read()

        def table(name):
            return csv_rows(raw(f"tables/{name}.csv"))

        manifest, protocol, state, receipt, run, tape, mechanism = [
            json.loads(raw(name)) for name in (MANIFEST_NAME, "analysis_protocol.json", "batch_state.json",
                "preflight.json", "run_identity.json", "sampler_tape.json", "mechanism.json")]
        for record in (manifest, protocol, state, receipt, run):
            validate_hold(record)
        needed = {f"figures/{name}.{ext}" for name in plots.FIGURES for ext in ("png", "svg")}
        require(manifest["schema"] == protocol["schema"] == SCHEMA and manifest["status"] == "PASS"
                and set(index) == {MANIFEST_NAME, *manifest["files"]} and needed <= set(index),
                "PM archive schema or inventory differs")
        require(all(sha256(raw(name)).hexdigest() == digest for name, digest in manifest["files"].items()),
                "PM archive member SHA differs")
        require(raw("SHA256SUMS.txt").decode() == "".join(f"{v}  {k}\n" for k, v in sorted(manifest["files"].items())
                    if k != "SHA256SUMS.txt"), "PM archive text manifest differs")
        require(protocol["arms"] == [ARM] and protocol["bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
                and protocol["bootstrap_seed"] == BOOTSTRAP_SEED and set(mechanism) == {"E0", *ENDPOINTS}
                and protocol["identity_sha256"] == state["identity_sha256"] == receipt["identity_sha256"]
                == json_identity(state["identity"]) == run["experiment"]["prepared_identity_sha256"]
                and protocol["mode"] == state["mode"] and protocol["epochs"] == run["endpoint_epoch"] == state["epochs"]
                and state["batch_id"] == receipt["batch_id"] == run["experiment"]["batch_id"]
                and state["experiment_date"] == receipt["experiment_date"] == run["experiment"]["experiment_date"]
                and state["phase"] == "ANALYSIS"
                and state["result_sha256"] == run["result_sha256"]
                and receipt["tape_sha256"] == json_identity(tape) and receipt["optimizer_updates"] == 0
                and receipt["status"] == "PASS" and state["preflight_sha256"] == sha256(raw("preflight.json")).hexdigest()
                and (run["parameter_count"], run["deployment_parameter_count"]) == PARAMETERS
                and {r["checkpoint"]: r["sha256"] for r in table("checkpoint_identity")} == run["checkpoints"],
                "PM plot-ready runtime identity differs")
        _verify_predictions(table, protocol, (ARM,))
        trajectory = table("trajectory")
        epochs = list(range(1, protocol["epochs"] + 1))
        fit = [r for r in trajectory if r["population"] == "Fit"]
        dev = [r for r in trajectory if r["population"] == "Dev"]
        best = min(dev, key=lambda r: (-float(r["weighted_f1"]), float(r["loss"]), int(r["epoch"])))
        require(all([int(r["epoch"]) for r in rows] == epochs for rows in (fit, dev))
                and len(trajectory) == 2 * len(epochs) and int(best["epoch"]) == run["best_epoch"],
                "PM trajectory or Best selector does not reproduce")
        overall = {r["endpoint"]: r for r in table("overall_metrics")}
        for endpoint, source in (("Best", best), ("E30", dev[-1])):
            require(all(float(overall[endpoint][key]) == float(source[key])
                        for key in ("epoch", *CLASSIFICATION, "loss", "valid_target_count")),
                    f"PM archived {endpoint} differs from Dev trajectory")
        updates = table("optimizer_steps")
        expected = [r for epoch in sorted(tape["train"], key=int) for r in tape["train"][epoch]]
        require([int(r["step"]) for r in updates] == list(range(1, run["optimizer_steps"] + 1))
                and [(r["batch_sha256"], int(r["valid_targets"])) for r in updates]
                == [(r["sha256"], r["valid_targets"]) for r in expected]
                and all(a["rng_after_sha256"] == b["rng_before_sha256"] for a, b in zip(updates, updates[1:]))
                and all(isclose(float(r["objective"]), sum(float(r[k]) for k in
                    ("hard_ce", "weighted_text_ce", "weighted_extra_ce")), abs_tol=1e-6) for r in updates),
                "PM archived update schedule, RNG or objective differs")
        if protocol["mode"] == "formal":
            require((len(epochs), len(updates), protocol["population"]) == (
                30, 210, {"fit_utterances": 4830, "dev_utterances": 980, "dev_dialogues": 20})
                and receipt["scope"] == "CUDA_FORMAL", "PM formal archive population or budget differs")
        else:
            require(protocol["mode"] == "synthetic" and receipt["scope"] == "SYNTHETIC_CPU",
                    "PM synthetic bundle scope differs")
        if redraw is not None:
            source = Path(redraw) / "source"
            (source / "tables").mkdir(parents=True, exist_ok=False)
            for name in set(plots.FIGURES.values()):
                (source / "tables" / f"{name}.csv").write_bytes(raw(f"tables/{name}.csv"))
            plots.render(source, destination=Path(redraw) / "figures")
    require(sha256_file(archive) == initial_sha, "PM archive changed during verification")
    return {**protocol, "batch_id": state["batch_id"], "experiment_date": state["experiment_date"],
            "preflight_sha256": state["preflight_sha256"], "result_sha256": state["result_sha256"],
            "archive_sha256": initial_sha, "archive_bytes": archive.stat().st_size,
            "training": "COMPLETE", "analysis_export": "COMPLETE", "analysis_bundle": "PASS", "plot_ready": "YES"}
