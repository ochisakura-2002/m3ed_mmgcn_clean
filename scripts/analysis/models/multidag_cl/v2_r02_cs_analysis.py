"""Publish and independently verify V2-R02-CS Train/Dev evidence."""

from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import PurePosixPath
import tarfile
from uuid import uuid4

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _endpoint
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import transitions
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.analysis.models.multidag_cl.v2_r01_r_analysis import classification_verdict, METRICS, render_figures
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import entries, prediction
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r02_cs.spec import ARM, EPOCHS, ETA, TASK, TRAINING, UPDATES

SCHEMA = "multidag_cl_v2_r02_cs_analysis_v1"
ENDPOINTS = ("Best", "E30")
TERMS = {"hard_ce": "hard_ce", "text_ce": "text_ce", "extra_ce": "extra_ce", "cs": "hard_ce", "objective": "hard_ce"}


def _step_check(step):
    wanted = step["hard_ce"] + .1 * step["text_ce"] + .1 * step["extra_ce"] + ETA * step.get("cs", 0.)
    pair = step["pairing"]
    if (not all(isfinite(step[key]) for key in ("hard_ce", "text_ce", "extra_ce", "objective", "gradient_norm"))
            or not isclose(wanted, step["objective"], rel_tol=1e-6, abs_tol=1e-6) or pair is not None and (
                pair["real_denominator"] != step["valid_targets"]
                or pair["pair_count"] != sum(row["maximum"] for row in pair["support"])
                or (not pair["pair_count"] and step["cs"] != 0))):
        raise ValueError("invalid V2-R02-CS update evidence")


def _trajectory(tables, result):
    history = result["history"]
    if ((result["parameter_count"], result["deployment_parameter_count"]) != PARAMETERS[PRODUCT]
            or len(history) != result["endpoint_epoch"] or (not result["synthetic_only"] and len(history) != EPOCHS)
            or result["best_epoch"] != min(history, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))["epoch"]):
        raise ValueError("invalid analysis endpoint identity")
    seen = 0
    for epoch, row in enumerate(history, 1):
        steps = row["steps"]
        if (row["epoch"] != epoch or not steps
                or sum(s["valid_targets"] for s in steps) != row["fit"]["valid_target_count"]):
            raise ValueError("invalid per-epoch population")
        for population in ("Fit", "Dev"):
            values = row[population.lower()]
            if not all(isfinite(values[k]) for k in METRICS):
                raise ValueError("nonfinite fit/dev trajectory")
            tables["trajectory"].append({"epoch": epoch, "population": population, **values,
                                         "is_best": epoch == result["best_epoch"]})
        for step in steps:
            seen += 1
            if step["step"] != seen:
                raise ValueError("noncontiguous optimizer steps")
            _step_check(step)
            pair = step["pairing"] or {}
            tables["optimizer_steps"].append({"epoch": epoch, **{k: v for k, v in step.items()
                if k not in ("pairing", "denominators", "dropout", "cs")}, "cs": step.get("cs"),
                **{f"{key}_denominator": n for key, n in step["denominators"].items()},
                "dropout_json": json.dumps(step["dropout"]), "pair_count": pair.get("pair_count"),
                "real_denominator": pair.get("real_denominator"), "coverage": pair.get("coverage"),
                "effective_weight": pair.get("effective_weight"), "zero_pair_reason": pair.get("zero_pair_reason"),
                "pairing_sha256": pair.get("trajectory_sha256"), "pairing_json": json.dumps(pair, sort_keys=True)})
        summary = {"epoch": epoch, "epoch_seconds": row["seconds"], "fit_seconds": row["fit_seconds"],
                   "dev_seconds": row["dev_seconds"], "gpu_peak_bytes": row["gpu_peak_bytes"],
                   "gpu_peak_reserved_bytes": row["gpu_peak_reserved_bytes"]}
        for key, denominator in TERMS.items():
            n = sum(s["denominators"][denominator] for s in steps)
            summary[key] = (sum(s[key] * s["denominators"][denominator] for s in steps) / n
                            if n and key in steps[0] else None)
        tables["training_objective"].append(summary)
    if seen != result["optimizer_steps"]:
        raise ValueError("optimizer update total differs")
    if len(history) >= 21:
        for split in ("Fit", "Dev"):
            tables["tail_metrics"].append({"population": split, "first_epoch": 21, "last_epoch": len(history),
                **{key: float(np.mean([r[split.lower()][key] for r in history[20:]])) for key in METRICS}})


def _compare(tables, endpoint, old, new, expected):
    labels, wrong, before_wrong = (np.asarray([row[key] for row in rows])
        for rows, key in ((new, "true_label_id"), (new, "is_error"), (old, "is_error")))
    groups = np.asarray([r["shift_group"] for r in new])
    masks = {"ALL": np.ones(len(new), dtype=bool),
             **{key: groups == key for key in ("SHIFT", "STABLE", "NO_HISTORY")},
             **{f"class_{c}": labels == c for c in range(6)}}
    for key, mask in masks.items():
        tables["r_d_net"].append({"endpoint": endpoint, "group": key, **transitions(before_wrong, wrong, mask)})
    inverse, weights, draws = bootstrap_draws(expected)
    old_metrics = resampled_metrics(old, inverse, weights)
    new_metrics = resampled_metrics(new, inverse, weights)
    for key in METRICS[:-1]:
        lo, hi = np.quantile(100 * (new_metrics[key] - old_metrics[key]), (.025, .975))
        tables["paired_bootstrap"].append({"endpoint": endpoint, "metric": key, "lower_95_pp": float(lo),
            "upper_95_pp": float(hi), "draw_sha256": sha256(draws.astype("<i8").tobytes()).hexdigest()})


def export(directory, archive, *, result, dev, expected, identity, preflight, tape, coverage, deployment, reference=None):
    validate_hold(result)
    if result["synthetic_only"] == (reference is not None):
        raise ValueError("formal analysis needs the authenticated V1 comparison")
    if not directory.exists():
        stage = directory.with_name(f".{directory.name}.staging-{uuid4().hex}")
        (stage / "tables").mkdir(parents=True, exist_ok=False)
        turns = [turn for sample in dev for turn in dialogue_history(sample)]
        tables = defaultdict(list)
        _trajectory(tables, result)
        for endpoint, epoch in zip(ENDPOINTS, (result["best_epoch"], result["endpoint_epoch"])):
            new = _collect_endpoint(tables, ARM, endpoint, result[endpoint], result["history"][epoch - 1]["dev"],
                                    expected, turns, epoch)
            if reference:
                comparator = reference.paired["references"][PRODUCT][endpoint]
                old = _collect_endpoint(tables, PRODUCT, endpoint, comparator, comparator["metrics"],
                                        expected, turns, comparator["epoch"])
                _compare(tables, endpoint, old, new, expected)
        baseline = reference.paired["references"][PRODUCT]["Best"]["metrics"] if reference else None
        verdict = classification_verdict(result["Best"]["metrics"], baseline)
        for name, rows in tables.items():
            write_table(stage / "tables" / f"{name}.csv", rows)
        render_figures(stage, tables)
        compact = {key: value for key, value in coverage.items() if key not in ("exposure", "batches")}
        for name, data in {"identity": identity, "preflight": preflight, "sampler_tape": tape,
                           "pairing_summary": compact, "decision": {"classification": verdict},
                           "best_deployment_synthetic": deployment(),
                           "checkpoint_identity": {"files": result["checkpoints"], "initialization": result["initialization"],
                               "parameters": list(PARAMETERS[PRODUCT]), "best_epoch": result["best_epoch"],
                               "endpoint_epoch": result["endpoint_epoch"]}}.items():
            write_json_atomic(stage / f"{name}.json", data)
        (stage / "REPORT.md").write_text(
            "# V2-R02-CS Train/Dev analysis\n\nBest uses unrounded Dev W-F1, hard CE and earliest epoch. "
            "Synthetic E30 labels the last smoke epoch. The optimizer-step table records whole-Batch denominators, "
            "Session support and deterministic trajectory IDs. Prediction logits support class-pair margins and ranking. "
            "Times use wall-clock seconds. GPU memory fields use bytes. Test remains HOLD.\n", encoding="utf-8")
        files = {p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json_atomic(stage / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "task": TASK, "seed": TRAINING["seed"],
            "mode": "synthetic" if result["synthetic_only"] else "formal", "identity_sha256": json_identity(identity),
            "dev_sha256": json_identity(expected), "updates": result["optimizer_steps"], "classification": verdict, "files": files})
        stage.rename(directory)
    manifest = json.loads((directory / MANIFEST_NAME).read_bytes())
    if manifest["identity_sha256"] != json_identity(identity):
        raise ValueError("analysis belongs to a different batch")
    if not archive.exists():
        pack_verified(directory, archive, manifest["files"])
    checked = verify(archive)
    if checked["identity_sha256"] != manifest["identity_sha256"]:
        raise ValueError("archive belongs to a different batch")
    return checked


def verify(archive):
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        names = {member.name for member in members}
        if (len(names) != len(members) or MANIFEST_NAME not in names or any(not m.isfile()
                or PurePosixPath(m.name).is_absolute() or ".." in PurePosixPath(m.name).parts for m in members)):
            raise ValueError("invalid archive member layout")

        def raw(name):
            return stream.extractfile(name).read()

        def rows(name):
            return list(csv.DictReader(StringIO(raw(f"tables/{name}.csv").decode("utf-8"))))

        manifest = json.loads(raw(MANIFEST_NAME))
        validate_hold(manifest)
        identity = json.loads(raw("identity.json"))
        receipt = json.loads(raw("preflight.json"))
        validate_hold(receipt)
        validate_hold(identity)
        deployment = json.loads(raw("best_deployment_synthetic.json"))
        if (manifest["schema"] != SCHEMA or manifest["task"] != TASK or manifest["mode"] not in ("formal", "synthetic")
                or manifest["seed"] != TRAINING["seed"] or not deployment["path_parity"]["required_pass"]
                or set(manifest["files"]) | {MANIFEST_NAME} != names or json_identity(identity) != manifest["identity_sha256"]
                or any(sha256(raw(name)).hexdigest() != digest for name, digest in manifest["files"].items())):
            raise ValueError("archive byte or run identity differs")
        formal = manifest["mode"] == "formal"
        predictions, by_arm = rows("predictions"), {}
        for row in rows("overall_metrics"):
            key = (row["arm"], row["endpoint"])
            if key in by_arm:
                raise ValueError("duplicate archived endpoint")
            selected = [prediction(p) for p in predictions if (p["arm"], p["endpoint"]) == key]
            population = entries(selected)
            if json_identity(population) != manifest["dev_sha256"] or formal and len(population) != 980:
                raise ValueError("archived Dev population differs")
            scores, _, _, _ = _endpoint(selected, population, float(row["loss"]))
            if any(float(row[field]) != scores["metrics"][field] for field in METRICS):
                raise ValueError("archived metrics differ from predictions")
            by_arm[key] = scores["metrics"]
        steps = rows("optimizer_steps")
        verdict = classification_verdict(by_arm[ARM, "Best"], by_arm.get((PRODUCT, "Best")))
        if (set(by_arm) != {(arm, endpoint) for arm in ((ARM, PRODUCT) if formal else (ARM,)) for endpoint in ENDPOINTS}
                or [int(row["step"]) for row in steps] != list(range(1, manifest["updates"] + 1))
                or formal and manifest["updates"] != UPDATES or manifest["classification"] != verdict):
            raise ValueError("archive endpoint or optimizer evidence differs")
        trajectory = [s["pairing_sha256"] for s in steps if s["pairing_sha256"]]
        if (formal or trajectory) and json_identity(trajectory) != receipt["pair_trajectory_sha256"]:
            raise ValueError("archive optimizer pairing does not reproduce the preflight trajectory")
    return {"status": "PASS", "sha256": sha256_file(archive), "identity_sha256": manifest["identity_sha256"],
            "classification": verdict, "updates": manifest["updates"]}
