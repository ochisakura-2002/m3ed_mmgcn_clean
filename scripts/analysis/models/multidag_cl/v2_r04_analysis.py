"""Protocol A R04 analysis, with no extra model intervention or evaluation arm."""

from collections import defaultdict
from hashlib import sha256
from io import StringIO
from math import isclose
from pathlib import PurePosixPath
from uuid import uuid4
import csv
import json
import tarfile

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.experimental.v2_r04.model import PARAMETERS
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.protocol_b_analysis import csv_write
from scripts.analysis.models.multidag_cl.v2_r01_r_analysis import METRICS, classification_verdict, render_figures
from scripts.analysis.models.multidag_cl.v2_r03_analysis import collect_endpoint, paired_tables, summarize_steps, trajectory
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS as V1_PARAMETERS
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import entries, prediction
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r03.runtime import step_rng
from scripts.runtime.multidag_cl_v2_r04.runtime import check_update
from scripts.runtime.multidag_cl_v2_r04.spec import ARM, EPOCHS, SCHEMA, TASK


ENDPOINTS = ("Best", "E30")
LOSS_KEYS = ("hard_ce", "text_ce", "extra_ce", "objective")
COMPARE = "V1_FULL_TO_R04_FULL"


def summarize(steps, enabled):
    summary = summarize_steps(steps, False, loss_keys=LOSS_KEYS)
    if enabled:
        for source in ("same", "other", "current"):
            summary[f"{source}_support"] = sum(step["source_condition"][f"{source}_support"] for step in steps)
    return summary


def replay(history, *, initialization, enabled, tape, support, formal):
    return trajectory(history, initialization=initialization, enabled=enabled, tape=tape, support=support, formal=formal,
                      validate_update=check_update, summarize=summarize)


def support_flags(turns):
    prior, seen = None, set()
    for turn in turns:
        if turn["position"] == 0:
            prior, seen = None, set()
        speaker = turn["speaker"]
        yield speaker in seen, bool(seen - {speaker}), prior is not None and prior != speaker
        seen.add(speaker)
        prior = speaker


def add_endpoint(tables, arm, endpoint, official, expected, turns, epoch):
    rows = collect_endpoint(tables, arm, endpoint, official, expected, turns, epoch)
    for row, raw, turn, flags in zip(rows, official["predictions"], turns, support_flags(turns)):
        same, other, switch = flags
        label, guess, logits = raw["true_label"], raw["predicted_label"], raw["logits"]
        previous = turn["previous"][2] if turn["previous"] else None
        row.update(same_history=same, other_history=other, speaker_switch=switch,
                   predicts_previous_same_class=guess == previous if previous is not None else None,
                   true_vs_previous=logits[label] - logits[previous] if previous is not None else None,
                   true_vs_strongest_wrong=logits[label] - max(value for i, value in enumerate(logits) if i != label))
    for key in ("same_history", "other_history", "speaker_switch", "shift_group"):
        for group in sorted({r[key] for r in rows}):
            selected = [r for r in rows if r[key] == group]
            previous = [r["true_vs_previous"] for r in selected if r["true_vs_previous"] is not None]
            tables["source_groups"].append({"arm": arm, "endpoint": endpoint, "field": key, "group": group,
                "support": len(selected), "correct": sum(not r["is_error"] for r in selected),
                "previous_same_class_errors": sum(r["is_error"] and r["predicts_previous_same_class"] is True for r in selected),
                "mean_true_vs_previous": float(np.mean(previous)) if previous else None,
                "mean_true_vs_strongest_wrong": float(np.mean([r["true_vs_strongest_wrong"] for r in selected]))})
    return rows


def paired_sources(tables, endpoint, prior, current):
    for key in ("same_history", "other_history", "speaker_switch", "shift_group"):
        for group in sorted({r[key] for r in current}):
            rows = [(a, b) for a, b in zip(prior, current) if b[key] == group]
            repaired = sum(a["is_error"] and not b["is_error"] for a, b in rows)
            damaged = sum(not a["is_error"] and b["is_error"] for a, b in rows)
            tables["paired_source_groups"].append({"endpoint": endpoint, "field": key, "group": group, "support": len(rows),
                "repair": repaired, "damage": damaged, "net": repaired - damaged,
                "agreed": sum(a["predicted_label_id"] == b["predicted_label_id"] for a, b in rows)})


def decide(candidate, reference, correct):
    decision = classification_verdict(candidate, reference)
    minimum = {"GO": 700, "STRONG_GO": 705}.get(decision["status"])
    if minimum is not None and correct < minimum:
        raise ValueError("Protocol A accuracy and the integer correct-count threshold disagree")
    return decision


def export(directory, archive, result, *, dev, expected, identity, preflight, tape, support, reference, deployment, private):
    validate_hold(result)
    formal, enabled = identity["mode"] == "formal", identity["recipe"]["enabled"]
    if formal != (reference is not None) or formal == result["synthetic_only"] or (formal and not enabled):
        raise ValueError("invalid R04 analysis population or comparator")
    if not directory.exists():
        stage = directory.with_name(f".{directory.name}.staging-{uuid4().hex}")
        (stage / "tables").mkdir(parents=True)
        tables = defaultdict(list, replay(result["history"], initialization=result["initialization"], enabled=enabled,
                                          tape=tape, support=support, formal=formal))
        turns = [turn for sample in dev for turn in dialogue_history(sample)]
        arm = ARM if enabled else PRODUCT
        for name, epoch in zip(ENDPOINTS, (result["best_epoch"], result["endpoint_epoch"])):
            current = add_endpoint(tables, arm, name, result[name], expected, turns, epoch)
            if reference:
                old = reference.paired["references"][PRODUCT][name]
                prior = add_endpoint(tables, PRODUCT, name, old, expected, turns, old["epoch"])
                paired_tables(tables, expected, name, COMPARE, prior, current)
                paired_sources(tables, name, prior, current)
        baseline = reference.paired["references"][PRODUCT]["Best"]["metrics"] if reference else None
        correct = sum(row["true_label"] == row["predicted_label"] for row in result["Best"]["predictions"])
        decision = decide(result["Best"]["metrics"], baseline, correct)
        for name, rows in tables.items():
            if rows:
                csv_write(stage / "tables" / f"{name}.csv", rows)
        render_figures(stage, tables)
        checkpoints = {"hashes": result["checkpoints"], "common_initialization": result["initialization"],
                       "private_initialization": private,
                       "parameters": [result["parameter_count"], result["deployment_parameter_count"]],
                       "best_epoch": result["best_epoch"], "endpoint_epoch": result["endpoint_epoch"]}
        for name, data in {"identity": identity, "preflight": preflight, "sampler_tape": tape, "structure": support,
                           "trajectory": result["history"], "decision": decision, "best_deployment_synthetic": deployment(),
                           "checkpoint_identity": checkpoints}.items():
            write_json_atomic(stage / f"{name}.json", data)
        files = {p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json_atomic(stage / MANIFEST_NAME, {**HOLD, "schema": f"{SCHEMA}_analysis_v1", "task": TASK,
            "mode": identity["mode"], "identity_sha256": json_identity(identity), "dev_sha256": json_identity(expected),
            "updates": result["optimizer_steps"], "classification": decision, "files": files})
        stage.rename(directory)
    manifest = json.loads((directory / MANIFEST_NAME).read_bytes())
    if manifest["identity_sha256"] != json_identity(identity):
        raise ValueError("R04 analysis directory belongs to a different batch")
    if not archive.exists():
        pack_verified(directory, archive, manifest["files"])
    checked = verify(archive)
    if checked["identity_sha256"] != manifest["identity_sha256"]:
        raise ValueError("R04 archive belongs to a different batch")
    return checked


def verify(archive):
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        names = {item.name for item in members}
        if (len(names) != len(members) or MANIFEST_NAME not in names or any(not item.isfile() or
                PurePosixPath(item.name).is_absolute() or ".." in PurePosixPath(item.name).parts or "\\" in item.name
                for item in members)):
            raise ValueError("invalid R04 archive layout")

        def raw(name):
            return stream.extractfile(name).read()

        def rows(name):
            return list(csv.DictReader(StringIO(raw(f"tables/{name}.csv").decode("utf-8"))))

        manifest = json.loads(raw(MANIFEST_NAME))
        validate_hold(manifest)
        if (manifest["schema"] != f"{SCHEMA}_analysis_v1" or manifest["task"] != TASK
                or set(manifest["files"]) | {MANIFEST_NAME} != names
                or any(sha256(raw(name)).hexdigest() != value for name, value in manifest["files"].items())):
            raise ValueError("R04 analysis SHA or schema differs")
        identity, preflight, tape, support, history, checkpoints, deployment, decision = (
            json.loads(raw(f"{name}.json")) for name in ("identity", "preflight", "sampler_tape", "structure", "trajectory",
                "checkpoint_identity", "best_deployment_synthetic", "decision"))
        validate_hold(identity)
        validate_hold(preflight)
        formal = identity["mode"] == "formal"
        enabled = identity["recipe"]["enabled"]
        best = min(history, key=lambda row: (-row["dev"]["weighted_f1"], row["dev"]["loss"], row["epoch"]))
        params = PARAMETERS if enabled else V1_PARAMETERS[PRODUCT]
        if (identity["mode"] not in ("synthetic", "formal") or identity["mode"] != manifest["mode"]
                or preflight["mode"] != identity["mode"] or preflight["status"] != "PASS"
                or preflight["optimizer_updates"] != 0 or preflight["real_inferences"] != 0
                or preflight["sampler_sha256"] != json_identity(tape) or not deployment["path_parity"]["required_pass"]
                or preflight["initialization"] != checkpoints["common_initialization"]
                or preflight["probes"].get("private_initialization") != checkpoints["private_initialization"]
                or best["epoch"] != checkpoints["best_epoch"] or len(history) != checkpoints["endpoint_epoch"]
                or tuple(checkpoints["parameters"]) != params or manifest["identity_sha256"] != json_identity(identity)):
            raise ValueError("R04 archive preflight, selector or parameters differ")
        if formal:
            validate_hold(support)
            if (not enabled or len(history) != EPOCHS or identity["preflight_sha256"] != sha256(raw("preflight.json")).hexdigest()
                    or preflight["structure_sha256"] != sha256(raw("structure.json")).hexdigest()):
                raise ValueError("R04 archive preflight bytes differ")
        elif preflight["static_support_sha256"] != json_identity(support):
            raise ValueError("R04 archive synthetic support differs")
        updates = replay(history, initialization=checkpoints["common_initialization"], enabled=enabled,
                         tape=tape, support=support, formal=formal)["optimizer_steps"]
        if formal and json_identity([step_rng(step) for step in updates]) != preflight["rng_chain_sha256"]:
            raise ValueError("R04 archive formal RNG differs from V1")
        exported = rows("optimizer_steps")
        if (len(updates) != manifest["updates"] or len(exported) != len(updates) or any(
                any(float(row[key]) != step[key] for key in LOSS_KEYS)
                or (enabled and json.loads(row["source_condition"]) != step["source_condition"])
                for row, step in zip(exported, updates))):
            raise ValueError("R04 optimizer evidence differs from the recorded trajectory")
        predictions, scored, counts = rows("predictions"), {}, {}
        arm = ARM if enabled else PRODUCT
        for row in rows("overall_metrics"):
            key = row["arm"], row["endpoint"]
            selected = [prediction(p) for p in predictions if (p["arm"], p["endpoint"]) == key]
            population = entries(selected)
            if key in scored or json_identity(population) != manifest["dev_sha256"] or (formal and len(population) != 980):
                raise ValueError("R04 archived Dev population differs")
            report, extra, _, _ = _endpoint(selected, population, float(row["loss"]))
            correct = sum(p["true_label"] == p["predicted_label"] for p in selected)
            if (int(row["correct"]) != correct or any(float(row[k]) != report["metrics"][k] for k in METRICS)
                    or any(not isclose(float(row[k]), value, rel_tol=1e-12, abs_tol=1e-12) for k, value in extra.items())):
                raise ValueError("R04 archived metrics do not reproduce")
            chosen = best if key[1] == "Best" else history[-1]
            if key[0] == arm and (int(row["epoch"]) != chosen["epoch"] or report["metrics"] != chosen["dev"]):
                raise ValueError("R04 archive predictions differ from the selected checkpoint")
            scored[key], counts[key] = report["metrics"], correct
        arms = {ARM, PRODUCT} if formal else {arm}
        if set(scored) != {(label, endpoint) for label in arms for endpoint in ENDPOINTS}:
            raise ValueError("R04 archived endpoint grid differs")
        baseline = scored[PRODUCT, "Best"] if formal else None
        derived = decide(scored[arm, "Best"], baseline, counts[arm, "Best"])
        if derived != decision or derived != manifest["classification"]:
            raise ValueError("R04 archived verdict differs")
    return {"status": "PASS", "sha256": sha256_file(archive), "identity_sha256": manifest["identity_sha256"],
            "updates": len(updates), "classification": decision}
