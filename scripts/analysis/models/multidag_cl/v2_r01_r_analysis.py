"""Plot-ready V2-R01-R Train/Dev evidence and classification decision."""

from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import tarfile
from uuid import uuid4

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.experimental.v2_r01_r.model import ARM, PARAMETERS, SEED
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _endpoint
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import transitions
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import entries, prediction
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r01_r.runtime import auxiliary_weights
from scripts.runtime.multidag_cl_v2_r01_r.spec import EPOCHS, TASK

SCHEMA = "multidag_cl_v2_r01_r_analysis_v1"
METRICS = ("accuracy", "weighted_f1", "macro_f1", "uar", "loss")
LOSSES = ("hard_ce", "a_ce", "v_ce", "t_ce", "uni_ce", "current_ce", "objective")
ENDPOINTS = ("Best", "E30")


def classification_verdict(candidate, reference, *, valid=True):
    if not valid:
        return {"status": "INVALID"}
    if reference is None:
        return {"status": "NOT_EVALUATED"}
    values = [Decimal(str(scores[key])) for scores in (candidate, reference) for key in ("accuracy", "weighted_f1")]
    if any(not value.is_finite() or not 0 <= value <= 1 for value in values):
        return {"status": "INVALID"}
    acc, wf = 100 * (values[0] - values[2]), 100 * (values[1] - values[3])
    half = Decimal("0.5")
    if acc >= 1 and wf >= half:
        status = "STRONG_GO"
    elif acc >= half and wf >= half:
        status = "GO"
    elif (acc > 0 and wf > 0) or (acc >= half and wf == 0) or (wf >= half and acc == 0):
        status = "REVIEW"
    else:
        status = "STOP"
    return {"status": status, "delta_accuracy_pp": float(acc), "delta_weighted_f1_pp": float(wf)}


def _trajectory(tables, result):
    history, best = result["history"], result["best_epoch"]
    if ((result["parameter_count"], result["deployment_parameter_count"]) != (PARAMETERS, PARAMETERS)
            or not history or len(history) != result["endpoint_epoch"]
            or (not result["synthetic_only"] and len(history) != EPOCHS)
            or best != min(history, key=lambda row: (-row["dev"]["weighted_f1"], row["dev"]["loss"], row["epoch"]))["epoch"]):
        raise ValueError("invalid export endpoint identity")
    seen = 0
    for epoch, row in enumerate(history, 1):
        steps = row["steps"]
        if (row["epoch"] != epoch or not steps
                or sum(s["valid_targets"] for s in steps) != row["fit"]["valid_target_count"]):
            raise ValueError("invalid export training population")
        for population in ("Fit", "Dev"):
            values = row[population.lower()]
            if not all(isfinite(values[k]) for k in METRICS):
                raise ValueError("nonfinite export trajectory")
            tables["trajectory"].append({"epoch": epoch, "population": population, **values, "is_best": epoch == best})
        for step in steps:
            uni, current = auxiliary_weights(seen)
            seen += 1
            wanted = step["hard_ce"] + uni * step["uni_ce"] + current * (step["current_ce"] or 0)
            if (step["step"] != seen or (step["uni_weight"], step["current_weight"]) != (uni, current)
                    or (step["current_ce"] is None) != (current == 0)
                    or not isclose(wanted, step["objective"], rel_tol=1e-6, abs_tol=1e-6)):
                raise ValueError("invalid V2-R01-R training objective evidence")
            tables["optimizer_steps"].append({"epoch": epoch, **{key: value for key, value in step.items()
                if key not in ("denominators", "dropout")}, **{f"{key}_denominator": value
                for key, value in step["denominators"].items()}, "dropout_json": json.dumps(step["dropout"])})
        tables["training_objective"].append({"epoch": epoch, **{
            key: _weighted_loss(steps, key) for key in LOSSES},
            "uni_weight_mean": float(np.mean([step["uni_weight"] for step in steps])),
            "current_weight_mean": float(np.mean([step["current_weight"] for step in steps])),
            "update_seconds": sum(s["seconds"] for s in steps), "epoch_seconds": row["seconds"],
            "fit_seconds": row["fit_seconds"], "dev_seconds": row["dev_seconds"],
            "gpu_peak_bytes": row["gpu_peak_bytes"], "gpu_peak_reserved_bytes": row["gpu_peak_reserved_bytes"]})
    if seen != result["optimizer_steps"]:
        raise ValueError("export update count differs")
    if len(history) >= 21:
        for split in ("fit", "dev"):
            tables["tail_metrics"].append({"population": split, "first_epoch": 21, "last_epoch": len(history),
                **{key: float(np.mean([row[split][key] for row in history[20:]])) for key in METRICS}})


def _weighted_loss(steps, key):
    support = key if key in ("a_ce", "v_ce", "t_ce", "current_ce") else "hard_ce"
    counts = [s["denominators"][support] for s in steps]
    return (sum((s[key] or 0) * count for s, count in zip(steps, counts)) / sum(counts)
            if sum(counts) else None)


def _pair(tables, endpoint, before, after, expected):
    y = np.asarray([row["true_label_id"] for row in after])
    origin, candidate = (np.asarray([row["predicted_label_id"] for row in rows]) for rows in (before, after))
    masks = {"ALL": np.ones(len(y), dtype=bool),
             **{group: np.asarray([row["shift_group"] == group for row in after])
                for group in ("SHIFT", "STABLE", "NO_HISTORY")}}
    for group, mask in masks.items():
        tables["r_d_net"].append({"seed": SEED, "endpoint": endpoint, "group": group,
                                  **transitions(origin != y, candidate != y, mask)})
    inverse, weights, draws = bootstrap_draws(expected)
    source = resampled_metrics(before, inverse, weights)
    new = resampled_metrics(after, inverse, weights)
    endpoint_rows = {row["arm"]: row for row in tables["overall_metrics"] if row["endpoint"] == endpoint}
    for key in METRICS[:-1]:
        delta = 100 * (endpoint_rows[ARM][key] - endpoint_rows[PRODUCT][key])
        lower, upper = np.quantile(100 * (new[key] - source[key]), (.025, .975))
        tables["paired_bootstrap"].append({"seed": SEED, "endpoint": endpoint, "metric": key, "delta_pp": delta,
                                           "lower_95_pp": float(lower), "upper_95_pp": float(upper),
                                           "draw_sha256": sha256(draws.astype("<i8").tobytes()).hexdigest()})


def render_figures(directory, tables):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    path = directory / "figures"
    path.mkdir()
    for key in (*METRICS, "objective"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if key == "objective":
            rows = tables["training_objective"]
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], marker="o")
        else:
            for population in ("Fit", "Dev"):
                rows = [r for r in tables["trajectory"] if r["population"] == population]
                ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], marker="o", label=population)
            ax.legend()
        ax.set(xlabel="Epoch", ylabel={"loss": "Hard CE", "objective": "Training objective"}.get(key, key))
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(path / f"{key}.{suffix}", dpi=160)
        plt.close(fig)


def export(directory, archive, *, result, dev, expected, identity, preflight, tape, reference):
    validate_hold(result)
    if result["synthetic_only"] == (reference is not None):
        raise ValueError("formal exports require a certified V1 comparison")
    if not directory.exists():
        stage = directory.with_name(f".{directory.name}.staging-{uuid4().hex}")
        (stage / "tables").mkdir(parents=True, exist_ok=False)
        turns = [row for sample in dev for row in dialogue_history(sample)]
        tables = defaultdict(list)
        _trajectory(tables, result)
        verdict = {"status": "NOT_EVALUATED"}
        for endpoint, epoch in zip(ENDPOINTS, (result["best_epoch"], result["endpoint_epoch"])):
            after = _collect_endpoint(tables, ARM, endpoint, result[endpoint],
                                      result["history"][epoch - 1]["dev"], expected, turns, epoch)
            if reference is not None:
                original = reference.paired["references"][PRODUCT][endpoint]
                before = _collect_endpoint(tables, PRODUCT, endpoint, original,
                                           original["metrics"], expected, turns, original["epoch"])
                _pair(tables, endpoint, before, after, expected)
                if endpoint == "Best":
                    verdict = classification_verdict(result[endpoint]["metrics"], original["metrics"])
        for name, rows in tables.items():
            write_table(stage / "tables" / f"{name}.csv", rows)
        render_figures(stage, tables)
        resources = {"deployment": preflight.get("deployment"), "train_time_comparison_status": "NOT_MEASURED",
                     "actual_training_update_seconds": sum(row["update_seconds"] for row in tables["training_objective"]),
                     "peak_allocated_bytes": max((row["gpu_peak_bytes"] or 0) for row in result["history"])
                     if not result["synthetic_only"] else None}
        records = {"identity.json": identity, "preflight.json": preflight, "sampler_tape.json": tape,
                   "decision.json": {"classification": verdict, "resource_comparison": resources},
                   "checkpoint_identity.json": {"files": result["checkpoints"], "paths": result["checkpoint_paths"],
                       "initialization": result["initialization"], "parameters": PARAMETERS,
                       "best_epoch": result["best_epoch"], "endpoint_epoch": result["endpoint_epoch"]}}
        for name, value in records.items():
            write_json_atomic(stage / name, value)
        (stage / "REPORT.md").write_text(
            "# V2-R01-R Train/Dev analysis\n\n"
            "Tables identify the epoch, support and endpoint. Fit and Dev use fixed weights and hard CE.\n"
            "Training-objective curves use the observed updates. A blank current loss means it was not computed.\n"
            "Figures use the adjacent CSV tables. E30 in a synthetic fixture denotes the smoke endpoint.\n"
            "Resource comparisons are reported separately from the classification decision. Test remains HOLD.\n",
            encoding="utf-8")
        files = {p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json_atomic(stage / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "task": TASK, "seed": SEED,
            "mode": "synthetic" if result["synthetic_only"] else "formal", "status": "PASS",
            "identity_sha256": json_identity(identity), "dev_sha256": json_identity(expected),
            "updates": result["optimizer_steps"], "classification": verdict, "files": files})
        stage.rename(directory)
    manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest["identity_sha256"] != json_identity(identity):
        raise ValueError("existing analysis belongs to another batch identity")
    if not archive.exists():
        pack_verified(directory, archive, manifest["files"])
    checked = verify(archive)
    if checked["identity_sha256"] != manifest["identity_sha256"]:
        raise ValueError("analysis archive identity differs from the current batch")
    return checked


def verify(archive):
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        names = {member.name for member in members}
        if (len(names) != len(members) or MANIFEST_NAME not in names
                or any(not m.isfile() or PurePosixPath(m.name).is_absolute()
                       or ".." in PurePosixPath(m.name).parts for m in members)):
            raise ValueError("invalid V2 analysis archive members")

        def raw(name):
            return stream.extractfile(name).read()

        def rows(name):
            return list(csv.DictReader(StringIO(raw(f"tables/{name}.csv").decode("utf-8"))))

        manifest = json.loads(raw(MANIFEST_NAME))
        validate_hold(manifest)
        if (manifest["schema"] != SCHEMA or manifest["task"] != TASK or manifest["status"] != "PASS"
                or manifest["seed"] != SEED or manifest["mode"] not in ("formal", "synthetic")
                or set(manifest["files"]) | {MANIFEST_NAME} != names
                or any(sha256(raw(name)).hexdigest() != digest for name, digest in manifest["files"].items())
                or json_identity(json.loads(raw("identity.json"))) != manifest["identity_sha256"]):
            raise ValueError("V2 analysis manifest or byte identity differs")
        formal = manifest["mode"] == "formal"
        predictions = rows("predictions")
        scores = rows("overall_metrics")
        by_arm = {}
        for score in scores:
            key = (score["arm"], score["endpoint"])
            if key in by_arm:
                raise ValueError("duplicate archived endpoint")
            rows_for_endpoint = [prediction(row) for row in predictions if (row["arm"], row["endpoint"]) == key]
            population = entries(rows_for_endpoint)
            if json_identity(population) != manifest["dev_sha256"] or (formal and len(population) != 980):
                raise ValueError("archived endpoint population differs")
            report, _, _, _ = _endpoint(rows_for_endpoint, population, float(score["loss"]))
            if any(float(score[k]) != report["metrics"][k] for k in METRICS):
                raise ValueError("archived endpoint metrics differ from predictions")
            by_arm[key] = report["metrics"]
        if (set(by_arm) != {(arm, endpoint) for arm in ((ARM, PRODUCT) if formal else (ARM,)) for endpoint in ENDPOINTS}
                or [int(row["step"]) for row in rows("optimizer_steps")] != list(range(1, manifest["updates"] + 1))
                or (formal and manifest["updates"] != 210)
                or classification_verdict(by_arm[ARM, "Best"], by_arm.get((PRODUCT, "Best"))) != manifest["classification"]):
            raise ValueError("V2 endpoint, comparison or update evidence is incomplete")
    return {"status": "PASS", "sha256": sha256_file(archive), "identity_sha256": manifest["identity_sha256"],
            "classification": manifest["classification"], "updates": manifest["updates"]}
