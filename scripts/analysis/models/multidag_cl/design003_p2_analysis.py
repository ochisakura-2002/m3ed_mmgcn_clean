"""A1 endpoints, exact R2 gates and verified plot-ready return."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import shutil
import tarfile

import numpy as np

from models.experimental.multidag_cl_p2 import ARMS
from models.multidag_cl.deep_integrated_003.model import ADDITIVE, PRODUCT
from scripts.analysis.models.multidag_cl.deep_integrated_003_analysis import CLASSIFICATION, _campaign_epochs
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _inventory, _population_digest, _verify_predictions
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, pair_confusions, transitions
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members, require
from scripts.runtime.multidag_cl_design003_p2.history import F0
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report

SCHEMA = "merc_design003_p2_plot_ready_r2_v1"
FIGURES = {"accuracy": "trajectory", "weighted_f1": "trajectory", "macro_f1": "trajectory",
           "uar": "trajectory", "loss": "trajectory", "objective": "training_objective", "q_rms": "mechanism"}
MINIMUMS = {"best_wf1": .7046266275396117, "best_correct": 694, "best_macro_f1": .6851809304215631,
            "best_uar": .6897167604253186, "e30_wf1": .6480489995267447, "tail_wf1": .6674845674303683}
MAXIMUMS = {"best_ce": 1.0744021353672961, "e30_gap": .34203463744345847, "e30_ce": 2.020647330186805,
            "e30_ece10": .2737780680737082, "e30_brier": .6381166352091526, "tail_ce": 1.6841954932164171}


def decision(best, e30, fit, tail):
    values = {"best_wf1": best["weighted_f1"], "best_correct": best["correct"],
              "best_macro_f1": best["macro_f1"], "best_uar": best["uar"], "best_ce": best["loss"],
              "e30_wf1": e30["weighted_f1"], "e30_gap": fit["weighted_f1"] - e30["weighted_f1"],
              "e30_ce": e30["loss"], "e30_ece10": e30["ece10"], "e30_brier": e30["brier"],
              "tail_wf1": tail["weighted_f1"], "tail_ce": tail["loss"]}
    require(all(isfinite(v) for v in values.values()) and best["valid_target_count"] == 980,
            "formal decision requires finite scores on the fixed 980 Dev targets")
    gates = {**{name: values[name] >= bound for name, bound in MINIMUMS.items()},
             **{name: values[name] <= bound for name, bound in MAXIMUMS.items()}}
    return {"values": values, "hard_lines": gates, "all_hard_lines": all(gates.values()),
            "underfit_review": fit["weighted_f1"] < .9675836369702031,
            "f0_competitive_e30": e30["weighted_f1"] >= .6576924066285673,
            "f0_competitive_tail": tail["weighted_f1"] >= .6759817008571022}


def comparisons(tables, observations, expected):
    inverse, weights, draws = bootstrap_draws(expected)
    pairs = [("P2", arm) for arm in ARMS if arm != "P2"]
    pairs += [(arm, ref) for arm in ARMS for ref in (PRODUCT, ADDITIVE, F0)]
    for endpoint in ("Best", "E30"):
        data = {arm: rows for (arm, point), rows in observations.items() if point == endpoint}
        boot = {arm: resampled_metrics(rows, inverse, weights) for arm, rows in data.items()}
        overall = {r["arm"]: r for r in tables["overall_metrics"] + tables["historical_endpoints"]
                   if r["endpoint"] == endpoint}
        for arm, rows in data.items():
            for group in ("SHIFT", "STABLE", "NO_HISTORY"):
                subset = [r for r in rows if r["shift_group"] == group]
                results = (classification_report([r["true_label_id"] for r in subset],
                    [r["predicted_label_id"] for r in subset], loss=float(np.mean([r["nll"] for r in subset])))
                    ["metrics"] if subset else {})
                tables["subgroups"].append({"arm": arm, "endpoint": endpoint, "group": group,
                                             "support": len(subset), **results})
        for arm, control in pairs:
            if arm not in data or control not in data:
                continue
            after, before = data[arm], data[control]
            truth = np.array([r["true_label_id"] for r in before])
            old, new = (np.array([r["predicted_label_id"] for r in rows]) for rows in (before, after))
            identity = {"arm": arm, "control": control, "endpoint": endpoint}
            groups = np.array([r["shift_group"] for r in before])
            for group in ("ALL", "SHIFT", "STABLE", "NO_HISTORY"):
                mask = np.ones(len(truth), dtype=bool) if group == "ALL" else groups == group
                tables["r_d_net"].append({**identity, "group": group, **transitions(old != truth, new != truth, mask)})
            tables["confusion_migrations"].extend({**identity, **r} for r in pair_confusions(truth, old, new))
            common = (old != truth) & (new != truth)
            for name, rows in ((control, before), (arm, after)):
                conf = np.array([r["confidence"] for r in rows])
                picked = old if name == control else new
                tables["wrong_confidence"].append({**identity, "measured_arm": name, "common_wrong": int(common.sum()),
                    "common_wrong_mean_confidence": float(conf[common].mean()) if common.any() else None,
                    "wrong_ge_0_90": int(((picked != truth) & (conf >= .9)).sum())})
            for metric in (*CLASSIFICATION, "nll", "brier", "ece10"):
                lo, hi = np.quantile(boot[arm][metric] - boot[control][metric], (.025, .975))
                tables["paired_bootstrap"].append({**identity, "metric": metric, "unit": "fraction" if metric in CLASSIFICATION else "native",
                    "delta": overall[arm][metric] - overall[control][metric], "lower_95": float(lo), "upper_95": float(hi)})
    return sha256(draws.astype("<i8").tobytes()).hexdigest()


def trajectory_endpoints(tables, sources, formal):
    result = {}
    for arm, rows in sources.items():
        for population in ("Fit", "Dev"):
            track = {int(r["epoch"]): r for r in rows if r["population"] == population}
            if not track:
                continue
            points = {f"E{e}": [track[e]] for e in (10, 15, 30) if e in track}
            if formal:
                points["Tail"] = [track[e] for e in range(21, 31)]
            for endpoint, selected in points.items():
                values = {key: float(np.mean([r[key] for r in selected])) for key in (*CLASSIFICATION, "loss")}
                result[arm, population, endpoint] = values
                tables["fixed_and_tail"].append({"arm": arm, "population": population,
                                                 "endpoint": endpoint, **values})
    return result


def render(directory, *, destination=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = destination or directory / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for metric, table in FIGURES.items():
        with (directory / "tables" / (table + ".csv")).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for arm in ARMS:
            for population in (("Fit", "Dev") if table == "trajectory" else ("",)):
                subset = [row for row in rows if row["arm"] == arm
                          and (not population or row["population"] == population)
                          and (table != "mechanism" or row["quantity"] == "q")]
                if subset:
                    ax.plot([int(r["epoch"]) for r in subset],
                            [float(r["rms" if table == "mechanism" else metric]) for r in subset],
                            marker=".", linestyle="--" if population == "Fit" else "-",
                            label=f"{arm} {population}".strip())
        ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "))
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(output / f"{metric}.{suffix}", dpi=150)
        plt.close(fig)


def export(directory, archive, *, results, dev, expected, state, receipt, tapes, e0, history=None):
    validate_hold(state)
    require(set(results) == set(ARMS), "A1 analysis needs all five complete arms")
    turns = [row for sample in dev for row in dialogue_history(sample)]
    require([(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in turns] == list(expected),
            "A1 analysis Dev identity differs")
    tables, observations, distributions, identity = defaultdict(list), {}, {}, {}
    formal = state["mode"] == "formal"
    for arm, result in results.items():
        validate_hold(result)
        _campaign_epochs(tables, arm, result, state["epochs"])
        updates = [s for e in result["history"] for s in e["steps"]]
        expected_batches = [b for e in sorted(tapes[arm]["train"], key=int) for b in tapes[arm]["train"][e]]
        require([s["batch_sha256"] for s in updates] == [b["sha256"] for b in expected_batches]
                and [s["dialogue_ids_json"] for s in updates] == [b["dialogue_ids"] for b in expected_batches],
                f"{arm}: observed updates differ from the registered tape")
        if formal:
            require([[r["rng_before_sha256"], r["rng_after_sha256"], r["dropout"]] for r in updates]
                    == history["rng_chain"], f"{arm}: historical P training/Dropout RNG differs")
        identity[arm] = {k: result[k] for k in ("experiment", "initialization", "batch_pairing", "checkpoints",
                "checkpoint_paths", "curriculum_membership_sha256", "parameter_count", "deployment_parameter_count",
                "optimizer_steps", "endpoint_epoch", "best_epoch")}
        distributions[arm] = {"E0": e0[arm], "fixed_Best": result["Best"]["fixed"], "fixed_E30": result["E30"]["fixed"]}
        for label, epoch in (("Best", result["best_epoch"]), ("E30", state["epochs"])):
            report = result[label]
            observations[arm, label] = _collect_endpoint(tables, arm, label, report,
                result["history"][epoch-1]["dev"], expected, turns, epoch)
            distributions[arm][label] = report["distributions"]
    sources = {arm: [r for r in tables["trajectory"] if r["arm"] == arm] for arm in ARMS}
    if history:
        for arm, refs in history["references"].items():
            sources[arm] = refs["trajectory"]
            tables["historical_trajectory"].extend({**r, "arm": arm} for r in refs["trajectory"])
            for label in ("Best", "E30"):
                report = refs[label]
                if "predictions" in report:
                    scratch = defaultdict(list)
                    observations[arm, label] = _collect_endpoint(scratch, arm, label, report, report["metrics"],
                                                                 expected, turns, report["epoch"])
                    for name, values in scratch.items():
                        tables["historical_endpoints" if name == "overall_metrics" else "historical_" + name].extend(values)
                else:
                    tables["historical_endpoints"].append({"arm": arm, "endpoint": label,
                        "epoch": report["epoch"], **report["metrics"], "predictions_status": "UNAVAILABLE"})
        tables["b0_descriptive"] = history["b0"]
        b0_dev = [r for r in history.get("b0_trajectory", []) if r["population"] == "Dev"]
        if b0_dev:
            tail = [float(r["weighted_f1"]) for r in b0_dev if 21 <= int(r["epoch"]) <= 30]
            require(len(tail) == 10, "B0 descriptive tail is incomplete")
            tables["b0_descriptive"] = [*history["b0"], {"arm": "E1 B0", "endpoint": "Tail",
                "weighted_f1": float(np.mean(tail)), "evidence": "CERTIFIED_E1_DESCRIPTIVE"}]
    fixed = trajectory_endpoints(tables, sources, formal)
    draw_sha = comparisons(tables, observations, expected)
    verdict = {"status": "SYNTHETIC_NO_SCIENTIFIC_DECISION"}
    if formal:
        scores = {(r["arm"], r["endpoint"]): r for r in tables["overall_metrics"] + tables["historical_endpoints"]}
        verdict = {"status": "RESEARCH_REVIEW_REQUIRED", "arms": {}}
        for arm in ARMS:
            verdict["arms"][arm] = decision(scores[arm, "Best"], scores[arm, "E30"],
                                            fixed[arm, "Fit", "E30"], fixed[arm, "Dev", "Tail"])
            for endpoint in ("E30", "Tail"):
                for control in (PRODUCT, ADDITIVE, F0):
                    verdict["arms"][arm][f"{endpoint}_wf1_minus_{control}"] = (
                        fixed[arm, "Dev", endpoint]["weighted_f1"] - fixed[control, "Dev", endpoint]["weighted_f1"])
                b0 = next((r for r in tables["b0_descriptive"] if r["endpoint"] == endpoint), None)
                if b0:
                    verdict["arms"][arm][f"{endpoint}_wf1_minus_B0_descriptive"] = (
                        fixed[arm, "Dev", endpoint]["weighted_f1"] - float(b0["weighted_f1"]))
                elif endpoint == "Tail":
                    verdict["arms"][arm]["B0_tail_status"] = "E1_TRAJECTORY_UNAVAILABLE"
            verdict["arms"][arm]["best_wf1_minus_B0_descriptive"] = scores[arm, "Best"]["weighted_f1"] - float(
                next(r for r in tables["b0_descriptive"] if r["endpoint"] == "Best")["weighted_f1"])
        for endpoint in ("Best", "E30", "Tail"):
            points = {a: fixed[a, "Dev", "Tail"] if endpoint == "Tail" else scores[a, endpoint]
                      for a in ("P2", "G1L0", "G0L1", PRODUCT)}
            for metric in (*CLASSIFICATION, "loss"):
                values = {a: r[metric] for a, r in points.items()}
                tables["factorial"].append({"endpoint": endpoint, "metric": metric,
                    "better": "lower" if metric == "loss" else "higher", **values,
                    "geometry_only_minus_p": values["G1L0"] - values[PRODUCT],
                    "learning_only_minus_p": values["G0L1"] - values[PRODUCT],
                    "p2_minus_p": values["P2"] - values[PRODUCT],
                    "interaction": values["P2"] - values["G1L0"] - values["G0L1"] + values[PRODUCT]})
    table_dir = directory / "tables"
    table_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        if rows:
            write_table(table_dir / (name + ".csv"), rows)
    protocol = {**HOLD, "schema": SCHEMA, "mode": state["mode"], "epochs": state["epochs"], "arms": list(ARMS),
                "population": {"dev_utterances": len(expected), "dev_dialogues": len(dev)},
                "population_sha256": _population_digest(expected), "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws_sha256": draw_sha, "verdict": verdict}
    for name, value in (("analysis_protocol", protocol), ("batch_state", state), ("run_identity", identity),
                        ("preflight", receipt), ("sampler_tapes", tapes), ("mechanism_distributions", distributions)):
        write_json_atomic(directory / (name + ".json"), value)
    shutil.copyfile(__file__, directory / Path(__file__).name)
    (directory / "FIGURE_INDEX.md").write_text("# P2 A1 图表\n\n" + "".join(
        f"- figures/{key}.png 和 .svg 读取 tables/{value}.csv\n" for key, value in FIGURES.items()), encoding="utf-8")
    render(directory)
    inventory = _inventory(directory)
    (directory / "SHA256SUMS.txt").write_bytes(
        "".join(f"{digest}  {path}\n" for path, digest in sorted(inventory.items())).encode("utf-8"))
    inventory["SHA256SUMS.txt"] = sha256_file(directory / "SHA256SUMS.txt")
    write_json_atomic(directory / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "files": inventory, "status": "PASS"})
    return pack_verified(directory, archive, inventory)


def verify(archive, *, redraw=None):
    archive = Path(archive)
    with tarfile.open(archive, "r:gz") as package:
        index = members(package)

        def read(name):
            return package.extractfile(index[name]).read()

        manifest = json.loads(read(MANIFEST_NAME))
        validate_hold(manifest)
        require(manifest["schema"] == SCHEMA and manifest["status"] == "PASS"
                and set(index) == {MANIFEST_NAME, *manifest["files"]}
                and all(item.isfile() for item in index.values()), "A1 bundle inventory differs")
        require(all(sha256(read(name)).hexdigest() == digest for name, digest in manifest["files"].items()),
                "A1 bundle member SHA mismatch")
        protocol = json.loads(read("analysis_protocol.json"))
        validate_hold(protocol)
        require(protocol["arms"] == list(ARMS) and protocol["bootstrap_resamples"] == 2000,
                "A1 analysis arm grid or bootstrap count differs")
        _verify_predictions(lambda n: csv_rows(read("tables/" + n + ".csv")), protocol, ARMS)
        if redraw:
            temp = Path(redraw) / "source"
            tables = temp / "tables"
            tables.mkdir(parents=True, exist_ok=False)
            for table in set(FIGURES.values()):
                name = table + ".csv"
                (tables / name).write_bytes(read("tables/" + name))
            render(temp, destination=Path(redraw) / "figures")
    return {**protocol, "archive_sha256": sha256_file(archive), "archive_bytes": archive.stat().st_size}
