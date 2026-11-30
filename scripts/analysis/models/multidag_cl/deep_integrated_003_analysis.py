"""Export, independently verify and plot DESIGN_003 Train/Dev evidence."""

from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import shutil
import tarfile

import numpy as np

from models.multidag_cl.deep_integrated_003.model import ADDITIVE, ARMS, ORIGINAL, PRODUCT, WIDE
from models.multidag_cl.ta_v0 import LABEL_VOCAB
from scripts.analysis.models.multidag_cl.e1_analysis import (
    _collect_endpoint, _population_digest, _verify_predictions,
)
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import (
    BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, pair_confusions, transitions,
)
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report

SCHEMA = "deep_integrated_003_analysis_v1"
CLASSIFICATION = ("accuracy", "weighted_f1", "macro_f1", "uar")
ENDPOINTS = ("Best", "E30")
LOSS_KEYS = ("hard_ce", "objective", "text_ce", "extra_ce", "weighted_text_ce", "weighted_extra_ce")
FIGURES = {**{k: "trajectory" for k in (*CLASSIFICATION, "loss")},
           "objective": "training_objective", "q_rms": "mechanism",
           "best_wf1": "overall_metrics", "class_f1": "per_class",
           "confusion": "confusion", "paired_wf1": "paired_bootstrap"}


def _campaign_epochs(tables, arm, result, epochs):
    history, best = result["history"], result["best_epoch"]
    if [row["epoch"] for row in history] != list(range(1, epochs + 1)):
        raise ValueError(f"{arm}: missing or out of order epochs")
    expected = min(history, key=lambda row: (-row["dev"]["weighted_f1"], row["dev"]["loss"], row["epoch"]))
    if expected["epoch"] != best:
        raise ValueError(f"{arm}: archived Best differs from the selector")
    nsteps = 0
    for row in history:
        epoch, fit, dev = row["epoch"], row["fit"], row["dev"]
        prefix = {"arm": arm, "epoch": epoch}
        for split, values in (("Fit", fit), ("Dev", dev)):
            if not all(isfinite(values[key]) for key in (*CLASSIFICATION, "loss")):
                raise ValueError(f"{arm}: nonfinite metrics")
            tables["trajectory"].append({**prefix, "population": split, **values, "is_best_epoch": epoch == best})
        tables["fit_dev_gap"].append({**prefix, **{key: fit[key] - dev[key] for key in (*CLASSIFICATION, "loss")}})
        tables["epoch_resources"].append({**prefix, **{k: row[k] for k in
            ("seconds", "fit_seconds", "dev_seconds", "diagnostic_seconds", "gpu_peak_bytes", "gpu_peak_reserved_bytes")}})
        for diagnostic_epoch, diagnostic in ((0, row["initial_diagnostic"]), (epoch, row["diagnostic"])):
            if diagnostic is None:
                continue
            identity = {"arm": arm, "epoch": diagnostic_epoch}
            tables["diagnostic_samples"].append({**identity,
                "utterance_ids_json": json.dumps(diagnostic["utterance_ids"]),
                "readout_components_applicable": diagnostic["track_readout_applicable"]})
            tables["mechanism"].extend({**identity, "quantity": key, **value} for key, value in diagnostic["scale"].items())
            tables["diagnostic_losses"].append({**identity,
                **diagnostic["loss"], **{f"{k}_denominator": v for k, v in diagnostic["denominators"].items()}})
            for group, stats in diagnostic["gradient"].items():
                flat = {f"{key}_{metric}": v for key, entry in stats.items() if isinstance(entry, dict)
                        for metric, v in entry.items()}
                flat.update({key: value for key, value in stats.items() if not isinstance(value, dict)})
                tables["gradient_routing"].append({**identity, "parameter_group": group, **flat})
        steps = row["steps"]
        nsteps += len(steps)
        count = sum(step["valid_targets"] for step in steps)
        if count != fit["valid_target_count"] or not steps:
            raise ValueError(f"{arm}: invalid update population")
        for step in steps:
            desired = step["hard_ce"] + step.get("weighted_text_ce", 0.0) + step.get("weighted_extra_ce", 0.0)
            if not isclose(step["objective"], desired, abs_tol=1e-6) or not all(
                isclose(step[f"weighted_{key}"], .1 * step[key], abs_tol=1e-6)
                for key in ("text_ce", "extra_ce") if key in step):
                raise ValueError(f"{arm}: logged objective does not equal frozen CE weights")
            tables["optimizer_steps"].append({**prefix,
                **{key: value for key, value in step.items() if key not in ("denominators", "dropout")},
                **{f"{key}_denominator": value for key, value in step["denominators"].items()},
                "dropout_json": json.dumps(step["dropout"])})
        objective = {}
        for key in LOSS_KEYS:
            denominator = ("text_ce" if key.endswith("text_ce") else
                           "extra_ce" if key.endswith("extra_ce") else "hard_ce")
            weights = [step["denominators"].get(denominator, 0) for step in steps]
            objective[key] = (sum(step.get(key, 0) * n for step, n in zip(steps, weights)) / sum(weights)
                              if sum(weights) else None)
        tables["training_objective"].append({**prefix, **objective})
    if nsteps != result["optimizer_steps"]:
        raise ValueError(f"{arm}: full update count mismatch")
    tail = history[-min(10, len(history)):]
    for pop in ("fit", "dev"):
        tables["tail_metrics"].append({"arm": arm, "population": pop, "first_epoch": tail[0]["epoch"],
            "last_epoch": tail[-1]["epoch"], "peak_wf1_epoch": max(history, key=lambda r: r[pop]["weighted_f1"])["epoch"],
            "best_dev_epoch": best, **{k: float(np.mean([row[pop][k] for row in tail])) for k in (*CLASSIFICATION, "loss")},
            "endpoint_minus_best_wf1": history[-1][pop]["weighted_f1"] - history[best - 1][pop]["weighted_f1"]})


def _add_comparisons(tables, observations, expected):
    inverse, weights, draws = bootstrap_draws(expected)
    pairs = [(PRODUCT, ADDITIVE), (PRODUCT, WIDE), (PRODUCT, ORIGINAL)]
    if ("F0/D0", "Best") in observations:
        pairs.extend((arm, "F0/D0") for arm in ARMS)
    if ("E1 B0", "Best") in observations:
        pairs.append((PRODUCT, "E1 B0"))
    scores = {(r["arm"], r["endpoint"]): r for r in tables["overall_metrics"]}
    for endpoint in ENDPOINTS:
        data = {arm: rows for (arm, point), rows in observations.items() if endpoint == point}
        boot = {arm: resampled_metrics(rows, inverse, weights) for arm, rows in data.items()}
        for arm, ref in pairs:
            if arm not in data or ref not in data:
                continue
            after, before = data[arm], data[ref]
            labels = np.asarray([row["true_label_id"] for row in before])
            updated, baseline = (np.asarray([row["predicted_label_id"] for row in rows]) for rows in (after, before))
            groups = np.asarray([row["shift_group"] for row in before])
            positions = np.asarray([row["position"] for row in before])
            previous = np.asarray([row["predecessor_id"] is not None for row in before])
            masks = {"ALL": np.ones(len(expected), dtype=bool), "FIRST_TURN": positions == 0,
                     "LATER_TURN": positions > 0, "HAS_SPEAKER_HISTORY": previous,
                     **{group: groups == group for group in ("SHIFT", "STABLE", "NO_HISTORY")},
                     **{name: labels == i for i, name in enumerate(LABEL_VOCAB)}}
            identity = {"arm": arm, "control": ref, "endpoint": endpoint,
                        "pairing": "same_population_historical" if ref not in ARMS else "prospective"}
            for group, mask in masks.items():
                tables["r_d_net"].append({**identity, "group": group,
                                          **transitions(baseline != labels, updated != labels, mask)})
            tables["confusion_migrations"].extend({**identity, **record}
                for record in pair_confusions(labels, baseline, updated))
            for metric in (*CLASSIFICATION, "nll", "brier", "ece10"):
                scale = 100 if metric in CLASSIFICATION else 1
                lower, upper = np.quantile(scale * (boot[arm][metric] - boot[ref][metric]), (.025, .975))
                delta = scale * (scores[arm, endpoint][metric] - scores[ref, endpoint][metric])
                tables["paired_bootstrap"].append({**identity, "metric": metric,
                    "unit": "pp" if scale == 100 else "native", "delta": delta,
                    "lower_95": float(lower), "upper_95": float(upper)})
        for arm, rows in data.items():
            for name in ("SHIFT", "STABLE", "NO_HISTORY", "FIRST_TURN", "LATER_TURN"):
                if name in ("FIRST_TURN", "LATER_TURN"):
                    subgroup = [row for row in rows if (row["position"] == 0) == (name == "FIRST_TURN")]
                else:
                    subgroup = [row for row in rows if row["shift_group"] == name]
                metrics = (classification_report([r["true_label_id"] for r in subgroup],
                            [r["predicted_label_id"] for r in subgroup], loss=float(np.mean([r["nll"] for r in subgroup])))
                            ["metrics"] if subgroup else {})
                tables["subgroups"].append({"arm": arm, "endpoint": endpoint, "group": name,
                                             "support": len(subgroup), **metrics})
    return sha256(draws.astype("<i8").tobytes()).hexdigest()


def render_figures(directory):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure_dir = directory / "figures"
    figure_dir.mkdir(exist_ok=True)
    for metric, name in FIGURES.items():
        with (directory / "tables" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        fig, ax = plt.subplots(figsize=(8, 4.6))
        if metric in ("best_wf1", "class_f1", "confusion", "paired_wf1"):
            _endpoint_figure(metric, rows, fig, ax)
        else:
            _curve_figure(metric, name, rows, ax)
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(figure_dir / f"{metric}.{suffix}", dpi=160)
        plt.close(fig)


def _curve_figure(metric, name, rows, ax):
    for arm in ARMS:
        candidates = [row for row in rows if row["arm"] == arm]
        for pop in (("Fit", "Dev") if name == "trajectory" else (None,)):
            if name == "mechanism":
                points = [(int(row["epoch"]), float(row["rms"])) for row in candidates if row["quantity"] == "q"]
            else:
                points = [(int(row["epoch"]), float(row[metric])) for row in candidates
                          if pop is None or row["population"] == pop]
            if points:
                ax.plot(*zip(*points), label=f"{arm} {pop or ''}".rstrip(), marker=".",
                        linestyle="--" if pop == "Fit" else "-")
    ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "))
    ax.legend(fontsize=8, ncol=2)


def _endpoint_figure(metric, rows, fig, ax):
    best = [row for row in rows if row["endpoint"] == "Best"]
    if metric == "best_wf1":
        ax.barh([row["arm"] for row in best], [100 * float(row["weighted_f1"]) for row in best])
        ax.set_xlabel("Best Dev weighted F1 (%)")
    elif metric == "class_f1":
        for arm in dict.fromkeys(row["arm"] for row in best):
            values = [float(row["f1"]) for row in best if row["arm"] == arm]
            ax.plot(LABEL_VOCAB, values, marker=".", label=arm)
        ax.set_ylabel("Best Dev class F1")
        ax.legend(fontsize=8)
    elif metric == "confusion":
        ax.remove()
        axes = fig.subplots(2, 2, sharex=True, sharey=True).flatten()
        for arm, panel in zip(ARMS, axes):
            values = np.array([float(row["row_fraction"]) for row in best if row["arm"] == arm]).reshape(6, 6)
            panel.imshow(values, vmin=0, vmax=1, cmap="Blues")
            panel.set_title(arm)
            panel.set_xticks(range(6), LABEL_VOCAB)
            panel.set_yticks(range(6), LABEL_VOCAB)
        fig.supxlabel("Predicted class")
        fig.supylabel("True class")
    else:
        values = [row for row in best if row["metric"] == "weighted_f1"]
        for i, row in enumerate(values):
            ax.plot([float(row["lower_95"]), float(row["upper_95"])], [i, i], color="#286090")
            ax.scatter(float(row["delta"]), i, color="#286090")
        ax.set_yticks(range(len(values)), [f"{row['arm']} vs {row['control']}" for row in values], fontsize=8)
        ax.axvline(0, linestyle=":", color="gray")
        ax.set_xlabel("Best Dev weighted F1 difference (pp)")


def export_bundle(directory, archive, *, results, dev, expected, state, evidence, historical=None):
    validate_hold(state)
    if set(results) != set(ARMS):
        raise ValueError("DESIGN_003 analysis requires the committed four-arm batch")
    epochs = state["epochs"]
    turns = [row for sample in dev for row in dialogue_history(sample)]
    expected = [tuple(entry) for entry in expected]
    if [(row["utterance_id"], row["dialogue_id"], row["true_label"]) for row in turns] != expected:
        raise ValueError("analysis Dev population order differs from the certified split")
    tables, observations = defaultdict(list), {}
    identities = {}
    for arm in ARMS:
        result = results[arm]
        validate_hold(result)
        _campaign_epochs(tables, arm, result, epochs)
        identities[arm] = {k: result[k] for k in ("experiment", "initialization", "batch_pairing", "checkpoints",
                                                  "curriculum_membership_sha256")}
        tables["resource_identity"].append({"arm": arm, "parameters": result["parameter_count"],
            "deployment_parameters": result["deployment_parameter_count"], "optimizer_updates": result["optimizer_steps"]})
        tables["checkpoint_identity"].extend({"arm": arm, "checkpoint": name, "sha256": digest,
            "path": result["checkpoint_paths"][name]} for name, digest in result["checkpoints"].items())
        for label, epoch in (("Best", result["best_epoch"]), ("E30", epochs)):
            observations[arm, label] = _collect_endpoint(tables, arm, label, result[label],
                result["history"][epoch - 1]["dev"], expected, turns, epoch)
    for arm, endpoints in (historical or {}).items():
        if "history" in endpoints:
            for row in endpoints["history"]:
                for pop in ("fit", "dev"):
                    tables["historical_trajectory"].append({"arm": arm, "epoch": row["epoch"],
                                                            "population": pop.capitalize(), **row[pop]})
        else:
            tables["historical_trajectory"].extend({**row, "arm": arm} for row in endpoints["trajectory"])
        for label in ENDPOINTS:
            report = endpoints[label]
            metrics = {**report["metrics"], "valid_target_count": len(expected)}
            epoch = (21 if arm == "F0/D0" else 13) if label == "Best" else 30
            observations[arm, label] = _collect_endpoint(tables, arm, label, {**report, "metrics": metrics},
                                                         metrics, expected, turns, epoch)
    draw_sha = _add_comparisons(tables, observations, expected)
    if state["mode"] == "formal":
        best = {r["arm"]: r for r in tables["overall_metrics"] if r["endpoint"] == "Best"}
        matched = 100 * (best[PRODUCT]["weighted_f1"] - best[ADDITIVE]["weighted_f1"])
        for arm in ARMS:
            row = best[arm]
            meets = row["weighted_f1"] >= .70462663 and row["correct"] >= 693
            tables["verdicts"].append({"arm": arm, "full_method_gate": meets,
                "priority_gate": row["weighted_f1"] >= .70962663 and row["correct"] >= 693,
                "product_vs_additive_pp": matched if arm == PRODUCT else None,
                "mechanism_gate": matched >= .25 if arm == PRODUCT else None,
                "b0_delta_pp": 100 * (row["weighted_f1"] - best["E1 B0"]["weighted_f1"]) if "E1 B0" in best else None})
    table_dir = directory / "tables"
    table_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in sorted(tables.items()):
        write_table(table_dir / f"{name}.csv", rows)
    write_json_atomic(directory / "analysis_protocol.json", {**HOLD, "schema": SCHEMA, "mode": state["mode"],
        "epochs": epochs, "population": {"dev_utterances": len(expected), "dev_dialogues": len(dev)},
        "population_sha256": _population_digest(expected), "labels": list(LABEL_VOCAB),
        "arms": list(ARMS), "historical_arms": sorted(historical or {}), "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_draws_sha256": draw_sha})
    write_json_atomic(directory / "run_identity.json", identities)
    write_json_atomic(directory / "batch_state.json", state)
    for name, path in evidence.items():
        shutil.copyfile(path, directory / name)
    write_json_atomic(directory / "figure_sources.json",
                      {f"figures/{metric}.{ext}": f"tables/{table}.csv" for metric, table in FIGURES.items()
                       for ext in ("png", "svg")})
    (directory / "FIGURE_INDEX.md").write_text(
        "# DESIGN_003 图表索引\n\n" + "".join(
            f"- `figures/{metric}.png`、`figures/{metric}.svg` · `tables/{table}.csv`\n"
            for metric, table in FIGURES.items()), encoding="utf-8")
    shutil.copyfile(__file__, directory / Path(__file__).name)
    render_figures(directory)
    inventory = {path.relative_to(directory).as_posix(): sha256_file(path)
                 for path in sorted(directory.rglob("*")) if path.is_file()}
    (directory / "SHA256SUMS.txt").write_bytes(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(inventory.items())).encode())
    inventory["SHA256SUMS.txt"] = sha256_file(directory / "SHA256SUMS.txt")
    write_json_atomic(directory / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "files": inventory, "status": "PASS"})
    return pack_verified(directory, archive, inventory)


def verify_bundle(archive):
    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()
        names = {member.name for member in members}
        if len(names) != len(members) or any(not m.isfile() or "\\" in m.name or ":" in m.name
                or PurePosixPath(m.name).is_absolute() or ".." in PurePosixPath(m.name).parts for m in members):
            raise ValueError("unsafe DESIGN_003 archive inventory")

        def read(path):
            return package.extractfile(path).read()

        def rows(table):
            parser = csv.DictReader(StringIO(read(f"tables/{table}.csv").decode()))
            result = list(parser)
            if not result or len(set(parser.fieldnames)) != len(parser.fieldnames) or any(
                    None in row or None in row.values() for row in result):
                raise ValueError(f"invalid archived table {table}")
            return result

        manifest = json.loads(read(MANIFEST_NAME))
        protocol = json.loads(read("analysis_protocol.json"))
        state = json.loads(read("batch_state.json"))
        for item in (manifest, protocol, state):
            validate_hold(item)
        if manifest["schema"] != SCHEMA or protocol["schema"] != SCHEMA or manifest["status"] != "PASS":
            raise ValueError("unsupported DESIGN_003 analysis version")
        inventory = manifest["files"]
        expected_sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(inventory.items())
                                if name != "SHA256SUMS.txt").encode()
        if (names != {*inventory, MANIFEST_NAME} or read("SHA256SUMS.txt") != expected_sums
                or any(sha256(read(name)).hexdigest() != digest for name, digest in inventory.items())):
            raise ValueError("DESIGN_003 archive member SHA mismatch")
        sources = json.loads(read("figure_sources.json"))
        expected_figures = {f"figures/{metric}.{ext}": f"tables/{table}.csv" for metric, table in FIGURES.items()
                            for ext in ("png", "svg")}
        if sources != expected_figures or any(not read(fig) or not read(table) for fig, table in sources.items()):
            raise ValueError("DESIGN_003 figures do not bind to their structured data")
        if (protocol["arms"] != list(ARMS) or protocol["epochs"] != state["epochs"]
                or protocol["mode"] != state["mode"] or protocol["labels"] != list(LABEL_VOCAB)):
            raise ValueError("archived protocol differs from the batch identity")
        tape = read("sampler_tape.json")
        if protocol["mode"] == "formal":
            preflight = read("preflight.json")
            receipt = json.loads(preflight)
            validate_hold(receipt)
            if (sha256(preflight).hexdigest() != state["preflight_sha256"] or receipt["status"] != "PASS"
                    or sha256(tape).hexdigest() != receipt["sampler_sha256"]):
                raise ValueError("archived formal preflight and sampler identities differ")
        _verify_predictions(rows, protocol, set(ARMS) | set(protocol["historical_arms"]))
        trajectory = rows("trajectory")
        expected_grid = {(a, str(e), p) for a in ARMS for e in range(1, state["epochs"] + 1) for p in ("Fit", "Dev")}
        if len(trajectory) != len(expected_grid) or {(r["arm"], r["epoch"], r["population"]) for r in trajectory} != expected_grid:
            raise ValueError("an archived epoch trajectory is missing or repeated")
        overall = {(r["arm"], r["endpoint"]): r for r in rows("overall_metrics")}
        for arm in ARMS:
            grid = [r for r in trajectory if r["arm"] == arm and r["population"] == "Dev"]
            best = min(grid, key=lambda r: (-float(r["weighted_f1"]), float(r["loss"]), int(r["epoch"])))
            for endpoint, row in (("Best", best), ("E30", max(grid, key=lambda r: int(r["epoch"])))):
                if any(overall[arm, endpoint][k] != row[k] for k in ("epoch", *CLASSIFICATION, "loss", "valid_target_count")):
                    raise ValueError(f"{arm}: archive checkpoint selection or metrics mismatch")
    return {"archive_sha256": sha256_file(archive), "mode": protocol["mode"], "batch_id": state["batch_id"],
            "identity_sha256": state["identity_sha256"], "archive_bytes": Path(archive).stat().st_size,
            "status": "PASS"}
