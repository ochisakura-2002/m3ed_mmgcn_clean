"""Publish and read back the single-arm CIE plot-ready bundle."""

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tarfile

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.experimental.multidag_cl_design005_cie import ARM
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
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report


SCHEMA = "merc_design005_cie_plot_ready_v1"
FIGURES = {**dict.fromkeys((*CLASSIFICATION, "loss"), "trajectory"), "objective": "training_objective"}
ENDPOINTS = ("Best", "E30")


def first_screen(best):
    require(best["valid_target_count"] == 980, "formal screen requires 980 Dev targets")
    correct, f1 = best["correct"], best["weighted_f1"]
    signal = (correct >= 696 and f1 >= .71) or (correct >= 695 and f1 >= .710916268969)
    return {"status": "RESEARCH_REVIEW_REQUIRED", "positive_best_signal": signal,
            "acc_correct": correct, "weighted_f1": f1, "next_training_authorized": False}


def comparisons(tables, observations, expected):
    inverse, weights, draws = bootstrap_draws(expected)
    scores = {(row["arm"], row["endpoint"]): row
              for row in tables["overall_metrics"] + tables["historical_endpoints"]}
    for endpoint in ENDPOINTS:
        data = {arm: rows for (arm, label), rows in observations.items() if label == endpoint}
        boot = {arm: resampled_metrics(rows, inverse, weights) for arm, rows in data.items()}
        rows = data[ARM]
        truth = np.array([row["true_label_id"] for row in rows])
        new = np.array([row["predicted_label_id"] for row in rows])
        groups = np.array([row["shift_group"] for row in rows])
        for name, sample in data.items():
            for group in ("SHIFT", "STABLE", "NO_HISTORY"):
                picked = [row for row in sample if row["shift_group"] == group]
                metrics = {}
                if picked:
                    metrics = classification_report([r["true_label_id"] for r in picked],
                        [r["predicted_label_id"] for r in picked],
                        loss=float(np.mean([r["nll"] for r in picked])))["metrics"]
                tables["subgroups"].append({"arm": name, "endpoint": endpoint, "group": group,
                                             "support": len(picked), **metrics})
        for control in (PRODUCT, F0):
            if control not in data:
                continue
            old = np.array([row["predicted_label_id"] for row in data[control]])
            identity = {"arm": ARM, "control": control, "endpoint": endpoint, "pairing": "same_population_historical"}
            for group in ("ALL", "SHIFT", "STABLE", "NO_HISTORY"):
                mask = np.ones(len(truth), dtype=bool) if group == "ALL" else groups == group
                tables["r_d_net"].append({**identity, "group": group, **transitions(old != truth, new != truth, mask)})
            tables["confusion_migrations"].extend({**identity, **row} for row in pair_confusions(truth, old, new))
            for metric in (*CLASSIFICATION, "nll", "brier", "ece10"):
                lo, hi = np.quantile(boot[ARM][metric] - boot[control][metric], (.025, .975))
                tables["paired_bootstrap"].append({**identity, "metric": metric, "unit": "fraction",
                    "delta": scores[ARM, endpoint][metric] - scores[control, endpoint][metric],
                    "lower_95": float(lo), "upper_95": float(hi)})
    return sha256(draws.astype("<i8").tobytes()).hexdigest()


def render(directory, *, destination=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = destination or directory / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for metric, table in FIGURES.items():
        rows = csv_rows((directory / "tables" / f"{table}.csv").read_bytes())
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for pop in ("Fit", "Dev") if table == "trajectory" else ("Update",):
            subset = [r for r in rows if r.get("population", "Update") == pop]
            ax.plot([int(r["epoch"]) for r in subset], [float(r[metric]) for r in subset],
                    marker=".", label=pop)
        ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "))
        ax.legend()
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(output / f"{metric}.{suffix}", dpi=150)
        plt.close(fig)


def export(directory, archive, *, result, dev, expected, state, receipt, tape, history):
    validate_hold(state)
    validate_hold(result)
    formal = state["mode"] == "formal"
    turns = [row for sample in dev for row in dialogue_history(sample)]
    require([(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in turns] == list(expected),
            "CIE analysis Dev identity differs")
    tables, observations = defaultdict(list), {}
    _campaign_epochs(tables, ARM, result, state["epochs"])
    steps = [s for row in result["history"] for s in row["steps"]]
    batches = [b for epoch in sorted(tape["train"], key=int) for b in tape["train"][epoch]]
    require([(s["batch_sha256"], s["dialogue_ids_json"], s["valid_targets"]) for s in steps]
            == [(b["sha256"], b["dialogue_ids"], b["valid_targets"]) for b in batches],
            "CIE actual updates differ from sampler tape")
    require([steps[0]["rng_before_sha256"], steps[0]["rng_after_sha256"],
             [{**steps[0]["dropout"][0], "visible_mask_sha256": steps[0]["dropout_visible_mask_sha256"]}]]
            == receipt["pairing"]["dropout_rng"], "CIE first update differs from preflight dropout signature")
    for endpoint, epoch in zip(ENDPOINTS, (result["best_epoch"], state["epochs"])):
        observations[ARM, endpoint] = _collect_endpoint(tables, ARM, endpoint, result[endpoint],
            result["history"][epoch - 1]["dev"], expected, turns, epoch)
    sources = {ARM: tables["trajectory"]}
    if formal:
        require(history is not None and [[s["rng_before_sha256"], s["rng_after_sha256"], s["dropout"]]
                for s in steps] == history["rng_chain"], "CIE update RNG chain differs from certified P")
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
                        tables["historical_endpoints" if name == "overall_metrics" else "historical_" + name].extend(rows)
                else:
                    tables["historical_endpoints"].append({"arm": control, "endpoint": endpoint,
                        "epoch": report["epoch"], **report["metrics"], "predictions_status": "NA",
                        "reason": "Certified historical archive lacks this endpoint's utterance predictions"})
    trajectory_endpoints(tables, sources, formal)
    draws_sha = comparisons(tables, observations, expected)

    protocol = {**HOLD, "schema": SCHEMA, "mode": state["mode"], "epochs": state["epochs"], "arms": [ARM],
                "population": {"dev_utterances": len(expected), "dev_dialogues": len(dev)},
                "population_sha256": _population_digest(expected), "identity_sha256": state["identity_sha256"],
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_draws_sha256": draws_sha, "verdict": first_screen(tables["overall_metrics"][0]) if formal
                else {"status": "SYNTHETIC_NO_SCIENTIFIC_DECISION"}}
    table_dir = directory / "tables"
    table_dir.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        if rows:
            write_table(table_dir / f"{key}.csv", rows)
    run_identity = {k: v for k, v in result.items() if k not in (*ENDPOINTS, "history")}
    mechanisms = {endpoint: result[endpoint]["mechanism"] for endpoint in ENDPOINTS}
    mechanisms["epoch_fixed_dev"] = [{"epoch": r["epoch"], **r["diagnostic"]} for r in result["history"]]
    for key, value in (("analysis_protocol", protocol), ("batch_state", state), ("run_identity", run_identity),
                       ("preflight", receipt), ("sampler_tape", tape), ("mechanism", mechanisms)):
        write_json_atomic(directory / f"{key}.json", value)
    shutil.copyfile(__file__, directory / Path(__file__).name)
    (directory / "FIGURE_INDEX.md").write_text("# CIE 图表\n\n" + "".join(
        f"- figures/{key}.png 和 .svg 读取 tables/{table}.csv\n" for key, table in FIGURES.items()), encoding="utf-8")
    (directory / "REPORT.md").write_text(
        "# CIE Train/Dev 回传\n\n"
        f"运行模式 {state['mode']}，更新 {result['optimizer_steps']} 次，Best E{result['best_epoch']}。\n\n"
        "曲线的 Fit 和 Dev 使用各轮固定权重。训练目标表记录更新时目标。校准使用 ECE10。"
        "历史端点及缺失原因见历史端点表和批次身份。Test 保持 HOLD。\n", encoding="utf-8")
    render(directory)
    inventory = _inventory(directory)
    (directory / "SHA256SUMS.txt").write_bytes("".join(
        f"{digest}  {name}\n" for name, digest in sorted(inventory.items())).encode("utf-8"))
    inventory["SHA256SUMS.txt"] = sha256_file(directory / "SHA256SUMS.txt")
    write_json_atomic(directory / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "files": inventory, "status": "PASS"})
    staged = directory / "verified.tar.gz"
    pack_verified(directory, staged, inventory)
    verified = verify(staged)
    archive.parent.mkdir(parents=True, exist_ok=True)
    os.link(staged, archive)
    return verified


def verify(archive, *, redraw=None):
    archive = Path(archive)
    initial_sha = sha256_file(archive)
    with tarfile.open(archive, "r:gz") as bundle:
        index = members(bundle)

        def read(name):
            return bundle.extractfile(index[name]).read()

        def table(name):
            return csv_rows(read(f"tables/{name}.csv"))

        manifest = json.loads(read(MANIFEST_NAME))
        protocol = json.loads(read("analysis_protocol.json"))
        state = json.loads(read("batch_state.json"))
        receipt = json.loads(read("preflight.json"))
        run = json.loads(read("run_identity.json"))
        tape = json.loads(read("sampler_tape.json"))
        for record in (manifest, protocol, state, receipt, run):
            validate_hold(record)
        required = {f"figures/{name}.{ext}" for name in FIGURES for ext in ("png", "svg")}
        require(manifest["schema"] == protocol["schema"] == SCHEMA and manifest["status"] == "PASS"
                and set(index) == {MANIFEST_NAME, *manifest["files"]} and required <= set(index)
                and all(item.isfile() for item in index.values()), "CIE archive schema or inventory differs")
        require(all(sha256(read(name)).hexdigest() == digest for name, digest in manifest["files"].items()),
                "CIE archive member SHA differs")
        require(protocol["arms"] == [ARM] and protocol["bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
                and protocol["identity_sha256"] == state["identity_sha256"] == receipt["identity_sha256"]
                == json_identity(state["identity"]) == run["experiment"]["prepared_identity_sha256"]
                and protocol["mode"] == state["mode"] and protocol["epochs"] == run["endpoint_epoch"] == state["epochs"]
                and state["batch_id"] == receipt["batch_id"] == run["experiment"]["batch_id"]
                and state["experiment_date"] == receipt["experiment_date"] == run["experiment"]["experiment_date"]
                and receipt["tape_sha256"] == json_identity(tape) and receipt["optimizer_updates"] == 0
                and receipt["status"] == "PASS" and state["preflight_sha256"] == sha256(read("preflight.json")).hexdigest(),
                "CIE plot-ready runtime identity differs")
        _verify_predictions(table, protocol, (ARM,))
        trajectory = table("trajectory")
        epochs = list(range(1, protocol["epochs"] + 1))
        dev = [r for r in trajectory if r["population"] == "Dev"]
        best = min(dev, key=lambda r: (-float(r["weighted_f1"]), float(r["loss"]), int(r["epoch"])))
        require(all([int(r["epoch"]) for r in trajectory if r["population"] == split] == epochs
                    for split in ("Fit", "Dev")) and int(best["epoch"]) == run["best_epoch"],
                "CIE trajectory or Best selector does not reproduce")
        overall = {r["endpoint"]: r for r in table("overall_metrics")}
        for endpoint, source in (("Best", best), ("E30", dev[-1])):
            require(all(float(overall[endpoint][key]) == float(source[key])
                        for key in ("epoch", *CLASSIFICATION, "loss", "valid_target_count")),
                    f"CIE archived {endpoint} differs from Dev trajectory")
        updates = table("optimizer_steps")
        expected = [r for epoch in sorted(tape["train"], key=int) for r in tape["train"][epoch]]
        require([int(r["step"]) for r in updates] == list(range(1, run["optimizer_steps"] + 1))
                and [r["batch_sha256"] for r in updates] == [r["sha256"] for r in expected],
                "CIE archived update schedule differs")
        if redraw is not None:
            source = Path(redraw) / "source"
            (source / "tables").mkdir(parents=True, exist_ok=False)
            for name in set(FIGURES.values()):
                (source / "tables" / f"{name}.csv").write_bytes(read(f"tables/{name}.csv"))
            render(source, destination=Path(redraw) / "figures")
    require(sha256_file(archive) == initial_sha, "CIE archive changed during verification")
    return {**protocol, "archive_sha256": initial_sha, "archive_bytes": archive.stat().st_size,
            "analysis_export": "COMPLETE", "analysis_bundle": "PASS", "plot_ready": "YES"}
