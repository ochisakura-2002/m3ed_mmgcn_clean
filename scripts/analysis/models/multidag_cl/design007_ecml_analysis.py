"""Produce and revalidate a lightweight A1 Train/Dev return."""

from collections import defaultdict
from hashlib import sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import tarfile

import numpy as np

from models.experimental.multidag_cl_design007_ecml import ARM, PARAMETERS, WEIGHT
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.deep_integrated_003_analysis import CLASSIFICATION
from scripts.analysis.models.multidag_cl.design006_pair_moment_analysis import collect_history
from scripts.analysis.models.multidag_cl.design003_p2_analysis import trajectory_endpoints
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _inventory, _population_digest, _verify_predictions
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, pair_confusions, transitions
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members, require
from scripts.runtime.multidag_cl_design003_p2.history import F0
from scripts.runtime.multidag_cl_design007_ecml.runtime import Runtime, target_at
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report

from . import design006_pair_moment_plots as plots


SCHEMA = "merc_design007_ecml_plot_ready_v1"
ENDPOINTS = ("Best", "E30")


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
        paired = [k for k in (PRODUCT, F0, "P_E0_FIXTURE") if (k, endpoint) in observations]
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


def campaign_epochs(tables, result, epochs):
    history = result["history"]
    require([row["epoch"] for row in history] == list(range(1, epochs + 1)), "A1 epoch order differs")
    for row in history:
        epoch, steps = row["epoch"], row["steps"]
        key = {"arm": ARM, "epoch": epoch}
        for split in ("Fit", "Dev"):
            metrics = row[split.lower()]
            require(all(isfinite(metrics[k]) for k in (*CLASSIFICATION, "loss")), "nonfinite epoch metrics")
            tables["trajectory"].append({**key, "population": split, **metrics,
                                         "is_best_epoch": epoch == result["best_epoch"]})
        tables["epoch_resources"].append({**key, **{k: row[k] for k in (
            "seconds", "fit_seconds", "dev_seconds", "gpu_peak_bytes", "gpu_peak_reserved_bytes")}})
        for target, counts in row["condition_by_target"].items():
            tables["condition_by_target"].append({**key, "target": target, **counts})
        for step in steps:
            tables["optimizer_steps"].append({**key, **{k: v for k, v in step.items()
                if k not in ("denominators", "dropout", "dialogue_ids_json")},
                "hard_ce_denominator": step["denominators"]["hard_ce"],
                "dialogue_ids_json": json.dumps(step["dialogue_ids_json"]), "dropout_json": json.dumps(step["dropout"])})
        n = sum(step["valid_targets"] for step in steps)
        tables["training_objective"].append({**key,
            "hard_ce": sum(step["hard_ce"] * step["valid_targets"] for step in steps) / n,
            "objective": sum(step["objective"] for step in steps) / len(steps),
            "condition_average": sum(step["condition"] for step in steps) / len(steps),
            "updates": len(steps), "valid_targets": n})
    for split in ("Fit", "Dev"):
        tail = history[-min(10, len(history)):]
        tables["tail_metrics"].append({"arm": ARM, "population": split, "first_epoch": tail[0]["epoch"],
            "last_epoch": tail[-1]["epoch"], "best_dev_epoch": result["best_epoch"],
            **{key: float(np.mean([row[split.lower()][key] for row in tail])) for key in (*CLASSIFICATION, "loss")}})


def _mechanism_tables(tables, mechanism):
    for endpoint, diagnostic in mechanism.items():
        identity = {"endpoint": endpoint}
        for name, groups in diagnostic["gradients"].items():
            tables["gradient_routing"].extend({**identity, "loss": name, "parameter_group": group, **value}
                                               for group, value in groups.items())
        for name, fields in diagnostic["targets"].items():
            tables["mechanism_summary"].append({**identity, "target": name, **{
                k: v for k, v in fields.items() if k not in ("rows", "supported_mask", "labels")}})
            tables["mechanism_margins"].extend({**identity, "target": name, **row} for row in fields["rows"])


def export(directory, archive, *, result, dev, expected, state, receipt, tape, history, interrupt=False):
    for record in (state, result, receipt):
        validate_hold(record)
    formal = state["mode"] == "formal"
    turns = [row for sample in dev for row in dialogue_history(sample)]
    require([(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in turns] == list(expected),
            "A1 analysis Dev identity differs")
    tables, observations = defaultdict(list), {}
    campaign_epochs(tables, result, state["epochs"])
    steps = [s for row in result["history"] for s in row["steps"]]
    batches = [b for epoch in sorted(tape["train"], key=int) for b in tape["train"][epoch]]
    require([(s["batch_sha256"], s["dialogue_ids_json"], s["valid_targets"]) for s in steps]
            == [(b["sha256"], b["dialogue_ids"], b["valid_targets"]) for b in batches]
            and Runtime.signature_from_row(steps[0]) == receipt["pairing"]["dropout_rng"],
            "A1 actual updates differ from approved tape or first update")
    for endpoint, epoch in zip(ENDPOINTS, (result["best_epoch"], state["epochs"])):
        observations[ARM, endpoint] = _collect_endpoint(tables, ARM, endpoint, result[endpoint],
            result["history"][epoch - 1]["dev"], expected, turns, epoch)
    sources = {ARM: tables["trajectory"]}
    verdict = {"status": "SYNTHETIC_NO_SCIENTIFIC_DECISION"}
    if formal:
        collect_history(tables, observations, sources, history, expected, turns)
    trajectory_endpoints(tables, sources, formal)
    if not formal:
        fixture = receipt["synthetic_e0_predictions"]
        for endpoint in ENDPOINTS:
            scratch = defaultdict(list)
            observations["P_E0_FIXTURE", endpoint] = _collect_endpoint(
                scratch, "P_E0_FIXTURE", endpoint, fixture, fixture["metrics"], expected, turns, 0)
            tables["historical_endpoints"].extend(scratch["overall_metrics"])
            tables["fixture_predictions"].extend(scratch["predictions"])
    draws_sha = add_comparisons(tables, observations, expected)
    mechanism = {"E0": receipt["mechanism"], **{endpoint: result[endpoint]["mechanism"] for endpoint in ENDPOINTS}}
    _mechanism_tables(tables, mechanism)
    if formal:
        verdict = screen_result(tables)
    tables["checkpoint_identity"] = [{"arm": ARM, "checkpoint": name, "sha256": digest,
                                      "path": result["checkpoint_paths"][name]}
                                     for name, digest in sorted(result["checkpoints"].items())]
    protocol = {**HOLD, "schema": SCHEMA, "mode": state["mode"], "epochs": state["epochs"], "arms": [ARM],
                "endpoint_alias": "E30" if formal else f"E{state['epochs']}",
                "population": {"fit_utterances": result["history"][0]["fit"]["valid_target_count"],
                               "dev_utterances": len(expected), "dev_dialogues": len(dev)},
                "population_sha256": _population_digest(expected), "identity_sha256": state["identity_sha256"],
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_draws_sha256": draws_sha, "bootstrap_unit": "whole Dev dialogue", "verdict": verdict,
                "update_counts": {target: sum(step["target"] == target for step in steps) for target in ("q", "h")}}
    table_dir = directory / "tables"
    table_dir.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        if rows:
            write_table(table_dir / f"{key}.csv", rows)
    run = {**{k: v for k, v in result.items() if k not in (*ENDPOINTS, "history")},
           "result_sha256": state["result_sha256"]}
    for key, value in (("analysis_protocol", protocol), ("batch_state", state), ("run_identity", run),
                       ("preflight", receipt), ("sampler_tape", tape), ("mechanism", mechanism)):
        write_json_atomic(directory / f"{key}.json", value)
    recovery = [event for event in state["events"] if "recovery" in event or "failure_kind" in event]
    write_json_atomic(directory / "recovery_events.json", recovery)
    if interrupt:
        raise RuntimeError("synthetic interruption after staging analysis tables and identities")
    plot_script = Path(plots.__file__)
    (directory / plot_script.name).write_bytes(plot_script.read_bytes())
    (directory / "FIGURE_INDEX.md").write_text("# A1 轨迹图\n\n" + "".join(
        f"- figures/{key}.png 和 figures/{key}.svg 读取 tables/{table}.csv。\n"
        for key, table in plots.FIGURES.items()), encoding="utf-8")
    (directory / "REPORT.md").write_text(
        f"# A1 Train/Dev 回传\n\n模式 {state['mode']}，共 {result['optimizer_steps']} 次更新。"
        f"Best 为第 {result['best_epoch']} 轮，Test 保持 HOLD。\n\n"
        "Fit/Dev 用各轮固定权重和原 P dense 前向。条件统计按轮和目标汇总。"
        "合成配对使用同一次初始化的 E0 预测作为数据管线夹具。"
        "正式配对仅使用已认证的同人口历史预测。归档内状态记录于 ANALYSIS，发布回执另存。\n",
        encoding="utf-8")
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
        require(all(item.isfile() for item in index.values()), "A1 archive contains a non-file member")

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
                "A1 archive schema or inventory differs")
        require(all(sha256(raw(name)).hexdigest() == digest for name, digest in manifest["files"].items()),
                "A1 archive member SHA differs")
        require(raw("SHA256SUMS.txt").decode() == "".join(f"{v}  {k}\n" for k, v in sorted(manifest["files"].items())
                    if k != "SHA256SUMS.txt"), "A1 archive text manifest differs")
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
                "A1 plot-ready runtime identity differs")
        _verify_predictions(table, protocol, (ARM,))
        trajectory = table("trajectory")
        epochs = list(range(1, protocol["epochs"] + 1))
        fit = [r for r in trajectory if r["population"] == "Fit"]
        dev = [r for r in trajectory if r["population"] == "Dev"]
        best = min(dev, key=lambda r: (-float(r["weighted_f1"]), float(r["loss"]), int(r["epoch"])))
        require(all([int(r["epoch"]) for r in rows] == epochs for rows in (fit, dev))
                and len(trajectory) == 2 * len(epochs) and int(best["epoch"]) == run["best_epoch"],
                "A1 trajectory or Best selector does not reproduce")
        overall = {r["endpoint"]: r for r in table("overall_metrics")}
        for endpoint, source in (("Best", best), ("E30", dev[-1])):
            require(all(float(overall[endpoint][key]) == float(source[key])
                        for key in ("epoch", *CLASSIFICATION, "loss", "valid_target_count")),
                    f"A1 archived {endpoint} differs from Dev trajectory")
        updates = table("optimizer_steps")
        expected = [r for epoch in sorted(tape["train"], key=int) for r in tape["train"][epoch]]
        require([int(r["step"]) for r in updates] == list(range(1, run["optimizer_steps"] + 1))
                and [(r["batch_sha256"], int(r["valid_targets"])) for r in updates]
                == [(r["sha256"], r["valid_targets"]) for r in expected]
                and all(a["rng_after_sha256"] == b["rng_before_sha256"] for a, b in zip(updates, updates[1:]))
                and all(r["target"] == target_at(i) and float(r["condition"]) >= 0
                    and r["valid_targets"] == r["hard_ce_denominator"]
                    and json.loads(r["dialogue_ids_json"]) == expected[i]["dialogue_ids"]
                    and dropout_matches(json.loads(r["dropout_json"]), expected[i])
                    and all(isfinite(float(r[k])) for k in ("objective", "condition", "hard_ce", "gradient_norm"))
                    and isclose(float(r["objective"]), float(r["hard_ce"]) + WEIGHT * float(r["condition"]),
                                abs_tol=1e-12) for i, r in enumerate(updates)),
                "A1 archived update schedule, RNG or objective differs")
        verify_condition_summary(table, updates, protocol)
        verify_pairs(table, protocol)
        verify_deployment_and_recovery(run, receipt, state, json.loads(raw("recovery_events.json")))
        verify_mechanism(mechanism, formal=protocol["mode"] == "formal")
        if protocol["mode"] == "formal":
            scoring = {name: table(name) for name in ("overall_metrics", "historical_endpoints", "r_d_net")}
            require(protocol["verdict"] == screen_result(scoring), "A1 Best screen does not reproduce")
            require((len(epochs), len(updates), protocol["population"]) == (
                30, 210, {"fit_utterances": 4830, "dev_utterances": 980, "dev_dialogues": 20})
                and receipt["scope"] == "CUDA_FORMAL" and protocol["update_counts"] == {"q": 105, "h": 105}, "A1 formal archive population or budget differs")
        else:
            require(protocol["mode"] == "synthetic" and receipt["scope"] == "SYNTHETIC_CPU",
                    "A1 synthetic bundle scope differs")
        if redraw is not None:
            source = Path(redraw) / "source"
            (source / "tables").mkdir(parents=True, exist_ok=False)
            for name in set(plots.FIGURES.values()):
                (source / "tables" / f"{name}.csv").write_bytes(raw(f"tables/{name}.csv"))
            plots.render(source, destination=Path(redraw) / "figures")
    require(sha256_file(archive) == initial_sha, "A1 archive changed during verification")
    return {**protocol, "batch_id": state["batch_id"], "experiment_date": state["experiment_date"],
            "preflight_sha256": state["preflight_sha256"], "result_sha256": state["result_sha256"],
            "archive_sha256": initial_sha, "archive_phase": state["phase"], "archive_bytes": archive.stat().st_size,
            "training": "COMPLETE", "analysis_export": "COMPLETE", "analysis_bundle": "PASS", "plot_ready": "YES"}


def verify_condition_summary(table, updates, protocol):
    for epoch in range(1, protocol["epochs"] + 1):
        rows = [r for r in table("condition_by_target") if int(r["epoch"]) == epoch]
        require(len(rows) == 2 and {r["target"] for r in rows} == {"q", "h"}, "missing A1 target summary")
        for row in rows:
            target = row["target"]
            steps = [r for r in updates if int(r["epoch"]) == epoch and r["target"] == target]
            n = int(row["updates"])
            nonzero = sum(float(r["condition"]) > 0 for r in steps)
            require(n == len(steps) and nonzero == int(row["loss_nonzero"])
                    and int(row["effective_denominator"]) >= max(n, int(row["supported"]))
                    and 0 <= int(row["common_utterances"]) <= int(row["reference_utterances"]) <= int(row["supported"])
                    and 0 <= int(row["common_pairs"]) <= int(row["reference_pairs"]) <= 5 * int(row["supported"])
                    and (isclose(float(row["loss_average"]), np.mean([float(r["condition"]) for r in steps]),
                                 abs_tol=1e-12) if steps else not row["loss_average"]), "invalid A1 target summary")
    require(protocol["update_counts"] == {t: sum(r["target"] == t for r in updates) for t in ("q", "h")},
            "A1 total routing counts differ")


def verify_pairs(table, protocol):
    def typed(name):
        return [{**r, **{k: int(r[k]) for k in ("true_label_id", "predicted_label_id")},
                 **{k: float(v) for k, v in r.items() if k.startswith("prob_") or k in ("nll", "brier", "confidence")}}
                for r in table(name)]

    trial = typed("predictions")
    expected = [(r["utterance_id"], r["dialogue_id"], r["true_label_id"]) for r in trial if r["endpoint"] == "Best"]
    baseline = "historical_predictions" if protocol["mode"] == "formal" else "fixture_predictions"
    observations = defaultdict(list)
    for row in trial + typed(baseline):
        observations[row["arm"], row["endpoint"]].append(row)
    scratch = defaultdict(list)
    for name in ("overall_metrics", "historical_endpoints"):
        scratch[name] = [{**r, **{k: float(r[k]) for k in (*CLASSIFICATION, "nll", "brier", "ece10") if r.get(k)}}
                         for r in table(name)]
    require(add_comparisons(scratch, observations, expected) == protocol["bootstrap_draws_sha256"],
            "A1 archived bootstrap draws hash differs")
    for name in ("subgroups", "r_d_net", "confusion_migrations", "paired_bootstrap"):
        actual = table(name)
        keyed = scratch[name]
        require(len(actual) == len(keyed) and all(
            all(isclose(float(row[k]), value, abs_tol=1e-12) if isinstance(value, (float, int))
                else row[k] == ("" if value is None else str(value)) for k, value in expected_row.items())
            for row, expected_row in zip(actual, keyed)), f"A1 archived {name} differs")


def verify_deployment_and_recovery(run, receipt, state, recovery):
    require(recovery == [event for event in state["events"] if "recovery" in event or "failure_kind" in event],
            "A1 recovery evidence differs from the recorded transaction")
    for event in recovery:
        if "recovery" in event:
            entry = event["recovery"]
            require(state["identity"]["files_lf_sha256"][entry["source"]] == entry["script_lf_sha256"],
                    "A1 recovery source SHA differs")
    require(isfinite(receipt["pairing"]["main_ce_gradient_max_error"]), "missing A1 main CE gradient comparison")
    for sample in (receipt["causality"], *run["deployment_identity"].values()):
        require(sample["cache_tensor_bytes"] == 12288 and sample["history_max"] > 0
                and sample["lengths"] == [128, 13] and sample["third_speaker_rejected"]
                and sample["weight_sha256"] and sample["mixed_missing"], "A1 deployment audit is incomplete")
    require(set(run["deployment_identity"]) == set(ENDPOINTS)
            and run["deployment_identity"]["Best"]["file_sha256"] == run["checkpoints"]["deploy_state_dict.pt"]
            and run["deployment_identity"]["E30"]["file_sha256"] == state["e30_deploy_sha256"],
            "A1 exported endpoint checkpoint hashes differ")


def screen_result(tables):
    best = next(row for row in tables["overall_metrics"] if row["endpoint"] == "Best")
    references = {row["arm"]: row for row in tables["historical_endpoints"] if row["endpoint"] == "Best"}
    p = references[PRODUCT]
    require(int(best["valid_target_count"]) == 980 and int(p["valid_target_count"]) == 980
            and int(p["correct"]) == 695, "A1 Best or certified P population is invalid")
    correct, wf1 = int(best["correct"]), float(best["weighted_f1"])
    positive = (correct >= 696 and wf1 >= .71) or (correct >= 695 and wf1 >= .710916268969)
    comparison = next(row for row in tables["r_d_net"]
                      if (row["endpoint"], row["control"], row["group"]) == ("Best", PRODUCT, "ALL"))
    return {"status": "RESEARCH_REVIEW_REQUIRED", "positive_best_signal": positive,
            "mixed_overall_signal": (not positive and wf1 > float(p["weighted_f1"])
                                     and correct >= 695 and int(comparison["net"]) >= 0),
            "both_below_p": correct < 695 and wf1 < float(p["weighted_f1"]),
            "acc_correct": correct, "weighted_f1": wf1, "next_training_authorized": False,
            "delta_pp": {arm: {key: 100 * (float(best[key]) - float(references[arm][key]))
                               for key in ("accuracy", "weighted_f1")} for arm in (PRODUCT, F0)}}


def dropout_matches(calls, batch):
    if len(calls) != 1:
        return False
    shape = calls[0]["shape"]
    return (calls[0]["training"] is True and len(shape) == 3
            and shape[0] == len(batch["dialogue_ids"]) and shape[2] == 300
            and shape[0] * shape[1] >= batch["valid_targets"])


def verify_mechanism(mechanism, *, formal):
    fixed = mechanism["E0"]["utterance_ids"]
    rows = [uid for sequence in fixed for uid in sequence]
    require(rows and len(set(rows)) == len(rows) and (not formal or len(rows) == 39),
            "A1 mechanism fixed Dev population differs")
    for diagnostic in mechanism.values():
        require(diagnostic["utterance_ids"] == fixed and set(diagnostic["targets"]) == {"q", "h"}
                and set(diagnostic["gradients"]) == {"hard_ce", "q", "h"}
                and set(diagnostic["preactivation"]) == {"p", "q", "h"},
                "A1 mechanism decomposition or target identity differs")
        for values in diagnostic["preactivation"].values():
            require(np.shape(values) == (len(rows), 300) and np.isfinite(values).all(),
                    "A1 mechanism preactivations differ")
        for target in diagnostic["targets"].values():
            support = target["supported_mask"]
            subset = target["rows"]
            require(len(support) == len(rows) and len(target["labels"]) == len(rows)
                    and len(subset) == sum(support) == target["supported"]
                    and [r["utterance_id"] for r in subset] == [uid for uid, ok in zip(rows, support) if ok],
                    "A1 diagnostic support and ordering differ")
            ref, full = (np.array([r[key] for r in subset]) for key in ("reference_margin", "full_margin"))
            repaired = int(((ref < 0) & (full >= 0)).sum())
            damaged = int(((ref >= 0) & (full < 0)).sum())
            require((repaired, damaged, repaired - damaged, int((ref == 0).sum()), int((full == 0).sum()))
                    == tuple(target[k] for k in ("repaired", "damaged", "net", "reference_ties", "full_ties")),
                    "A1 diagnostic margin transitions differ")
