"""Export and rederive R05 probability diagnostics and Protocol A decisions."""

from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from io import StringIO
import json
from pathlib import PurePosixPath
import tarfile
from uuid import uuid4

import numpy as np

from models.experimental.v2_r05.model import PARAMETERS, RATE
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.protocol_b_analysis import csv_write
from scripts.analysis.models.multidag_cl.v2_r01_r_analysis import METRICS, render_figures
from scripts.analysis.models.multidag_cl.v2_r03_analysis import collect_endpoint, paired_tables, summarize_steps, trajectory
from scripts.analysis.models.multidag_cl.v2_r04_analysis import decide, support_flags
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS as V1_PARAMETERS
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import entries, prediction
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r05.runtime import check_update, signature
from scripts.runtime.multidag_cl_v2_r05.spec import ARM, EPOCHS, SCHEMA, TASK, UPDATES

ENDPOINTS = ("Best", "E30")
LOSSES = ("hard_ce", "current_ce", "text_ce", "extra_ce", "objective")


def replay(history, *, initialization, enabled, tape, support, formal):
    # The inherited R03 transaction ledger has a generic support field.
    adapted = {**support, "batches": [{**row, "support": row["targets"] - len(row["dialogue_ids"])}
                                     for row in support["batches"]]}
    def summarize(steps, on):
        records = summarize_steps(steps, False, loss_keys=LOSSES if on else tuple(k for k in LOSSES if k != "current_ce"))
        if on:
            records["past_available"] = sum(step["transport"]["past_available"] for step in steps)
            records["actual_outflow_sum"] = sum(step["transport"]["total_flow"] for step in steps)
        return records
    return trajectory(history, initialization=initialization, enabled=enabled, tape=tape, support=adapted,
                      formal=formal, validate_update=check_update, summarize=summarize)


def transport_diagnostics(raw, expected, official, groups):
    if [(row["utterance_id"], row["true_label"]) for row in raw] != [(u, y) for u, _, y in expected]:
        raise ValueError("transport rows must match the ordered key/label map")
    lp, lpi, p, pi, t, flow, tv = (np.asarray([row[key] for row in raw], dtype=np.float64)
                                    for key in ("log_p", "log_pi", "p", "pi", "T", "flow", "tv"))
    y = np.asarray([item[2] for item in expected], dtype=int)
    active = np.asarray([row["past_available"] for row in raw], dtype=bool)
    r = RATE * active[:, None]
    diag = np.diagonal(t, axis1=-2, axis2=-1)
    calculated_flow = (r[..., None] * p[..., :, None] * t) * (1 - np.eye(6))
    calculated_pi = (1 - r) * p + r * np.einsum("bi,bij->bj", p, t)
    arrays = tuple((a, b) for a, b in ((t.sum(-1), 1.), (np.exp(lp), p), (np.exp(lpi), pi),
                   (p.sum(-1), 1.), (pi.sum(-1), 1.), (pi, calculated_pi), (flow, calculated_flow),
                   (tv, .5 * np.abs(pi - p).sum(-1))))
    if (not all(np.all(np.isfinite(a)) and np.allclose(a, b, atol=8e-7, rtol=2e-6) for a, b in arrays)
            or (t < 0).any() or (t > 1).any() or not np.array_equal(lp[~active], lpi[~active])):
        raise ValueError("transport rows fail probability, flow, TV or exact-identity recomputation")
    if official is not None and (not np.array_equal(lpi, [row["logits"] for row in official])
                                 or not np.array_equal(pi, [row["probabilities"] for row in official])):
        raise ValueError("transport rows differ from official final predictions")
    n = np.arange(len(y))
    current, final = lp.argmax(1), lpi.argmax(1)
    top = np.sort(p, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    gold_gap = p[n, current] - p[n, y]
    strict = 3 * margin > 1
    wrong = current != y
    repair, damage = wrong & (final == y), ~wrong & (final != y)
    fp32_gap = (p[n, current].astype("float32") - p[n, y].astype("float32"))
    float_boundary = np.float32(1 / 3)
    # Bound after accounting for a change of at most one inherited tolerance
    # per compared probability. Record every strict hit separately below.
    numeric_band = 2e-6 + 1e-5 * top.sum(1)
    protection_violation = strict & (final != current)
    if (protection_violation & ((1-RATE) * margin - RATE > numeric_band)).any():
        raise ValueError("protected argmax changed outside the FP32 tolerance band")
    groups = {**groups, "ALL": np.ones(len(y), dtype=bool), "past_available": active, "no_available_past": ~active,
              "correct_top_two_gt_third": ~wrong & strict, "wrong_top_two_gt_third": wrong & strict,
              "wrong_gold_gap_gt_third": wrong & (3 * gold_gap > 1),
              "wrong_gold_gap_eq_third": wrong & (3 * gold_gap == 1),
              "wrong_gold_gap_lt_third": wrong & (3 * gold_gap < 1),
              "wrong_gold_gap_fp32_eq_rounded_third": wrong & (fp32_gap == float_boundary),
              "wrong_gold_gap_near_fp32_boundary": wrong & (np.abs((1-RATE) * gold_gap - RATE) <= numeric_band),
              "theoretically_uncorrectable_strict": wrong & ((3 * gold_gap > 1) | ~active),
              "wrong_gold_gap_closed_boundary_tie_loses": wrong & (3 * gold_gap == 1) & (current < y),
              "actual_history_repair": repair}
    for key in ("same_seen", "other_seen", "past_available", "no_available_past"):
        if key in groups:
            for margin_key in ("correct_top_two_gt_third", "wrong_top_two_gt_third",
                               "wrong_gold_gap_gt_third", "wrong_gold_gap_eq_third", "wrong_gold_gap_lt_third"):
                groups[f"{key}/{margin_key}"] = groups[key] & groups[margin_key]
    strata = {name: {"support": int(mask.sum()), "repair": int((mask & repair).sum()),
                     "damage": int((mask & damage).sum()), "net": int((mask & repair).sum() - (mask & damage).sum()),
                     "current_correct": int((mask & ~wrong).sum()),
                     "final_correct": int((mask & (final == y)).sum()),
                     "both_wrong_different": int((mask & wrong & (final != y) & (current != final)).sum())}
              for name, mask in groups.items()}
    pred = [{"utterance_id": uid, "dialogue_id": did, "true_label": label, "predicted_label": int(c),
             "logits": row["log_p"], "probabilities": row["p"]}
            for (uid, did, label), c, row in zip(expected, current, raw)]
    _, calibration, _, reliability = _endpoint(pred, expected, float(-lp[n, y].mean()))
    final_pred = [dict(row, predicted_label=int(c), logits=data["log_pi"], probabilities=data["pi"])
                  for row, c, data in zip(pred, final, raw)]
    _, final_calibration, _, final_reliability = _endpoint(final_pred, expected, float(-lpi[n, y].mean()))
    hall = t[active]
    deviation = .5 * np.abs(hall - hall.mean(axis=1, keepdims=True)).sum(-1)
    total = flow.sum(0)
    summary = {"current_calibration": {**calibration, "reliability": reliability},
               "final_calibration": {**final_calibration, "reliability": final_reliability},
               "mean_T_by_source": hall.mean(0).tolist() if len(hall) else None,
               "mean_T_diagonal": diag[active].mean(0).tolist() if len(hall) else None,
               "identity_row_tv": (1 - diag[active]).mean(0).tolist() if len(hall) else None,
               "row_to_average_row_tv": deviation.mean(0).tolist() if len(hall) else None,
               "row_mass_weighted_flow": total.tolist(), "actual_outflow_total": float(total.sum()),
               "actual_outflow_by_source": total.sum(1).tolist(), "actual_inflow_by_target": total.sum(0).tolist(),
               "pi_vs_p_mean_tv": float(tv.mean()), "pi_vs_p_max_tv": float(tv.max()),
               "current_rounded_probability_argmax_disagreements": int((p.argmax(1) != current).sum()),
               "final_rounded_probability_argmax_disagreements": int((pi.argmax(1) != final).sum()),
               "strict_protection_fp32_exceptions": int(protection_violation.sum()), "strata": strata}
    return summary, pred


def strata_masks(rows, turns, cohort):
    data = {"SHIFT": [], "STABLE": [], "NO_HISTORY": [], "same_seen": [], "other_seen": [], "speaker_switch": []}
    for row, flags in zip(rows, support_flags(turns)):
        for group in ("SHIFT", "STABLE", "NO_HISTORY"):
            data[group].append(row["shift_group"] == group)
        for group, flag in zip(("same_seen", "other_seen", "speaker_switch"), flags):
            data[group].append(flag)
    field_values = {"session": [row["dialogue_id"][:5] for row in rows if row["dialogue_id"].startswith("Ses")],
                    **{key: [row[key] for row in rows] for key in ("speaker", "true_label_id", "position")}}
    for key, values in field_values.items():
        if len(values) == len(rows):
            for value in sorted(set(values)):
                data[f"{key}:{value}"] = [x == value for x in values]
    if cohort:
        data["fixed_274"] = [(row["dialogue_id"], row["utterance_id"]) in cohort for row in rows]
    return {key: np.asarray(mask, dtype=bool) for key, mask in data.items()}


def export(directory, archive, result, *, dev, expected, identity, preflight, tape, support, reference, deployment, private):
    validate_hold(result)
    formal, enabled = identity["mode"] == "formal", identity["recipe"]["enabled"]
    if formal != (reference is not None) or formal == result["synthetic_only"] or (formal and not enabled):
        raise ValueError("invalid R05 result population or comparator")
    if not directory.exists():
        stage = directory.with_name(f".{directory.name}.staging-{uuid4().hex}")
        (stage / "tables").mkdir(parents=True)
        tables = defaultdict(list, replay(result["history"], initialization=result["initialization"], enabled=enabled,
                                          tape=tape, support=support, formal=formal))
        turns = [turn for sample in dev for turn in dialogue_history(sample)]
        cohort = {tuple(key) for key in support.get("cohort", {}).get("keys", [])}
        arm = ARM if enabled else PRODUCT
        diagnostics, raw, masks = {}, {}, {}
        base_metrics = reference.paired["references"][PRODUCT]["Best"]["metrics"] if reference else None
        for name, epoch in zip(ENDPOINTS, (result["best_epoch"], result["endpoint_epoch"])):
            official = result[name]
            current = collect_endpoint(tables, arm, name, official, expected, turns, epoch)
            masks[name] = strata_masks(current, turns, cohort)
            if enabled:
                raw[name] = official["transport"]
                diagnostics[name], local = transport_diagnostics(raw[name], expected, official["predictions"], masks[name])
                local_metrics = _endpoint(local, expected, diagnostics[name]["current_calibration"]["nll"])[0]["metrics"]
                prior = collect_endpoint(tables, "R05_CURRENT", name, {"predictions": local, "metrics": local_metrics},
                                         expected, turns, epoch)
                paired_tables(tables, expected, name, "R05_CURRENT_TO_R05_FULL", prior, current)
            if formal:
                old = reference.paired["references"][PRODUCT][name]
                prior = collect_endpoint(tables, PRODUCT, name, old, expected, turns, old["epoch"])
                paired_tables(tables, expected, name, "V1_FULL_TO_R05_FULL", prior, current)
                for group, mask in masks[name].items():
                    pairs = [(a, b) for a, b, include in zip(prior, current, mask) if include]
                    repaired = sum(a["is_error"] and not b["is_error"] for a, b in pairs)
                    damaged = sum(not a["is_error"] and b["is_error"] for a, b in pairs)
                    tables["v1_strata"].append({"endpoint": name, "group": group, "support": len(pairs),
                                               "repair": repaired, "damage": damaged, "net": repaired - damaged})
                diagnostics[name]["v1_repair_rate"] = sum(a["is_error"] and not b["is_error"] for a, b in
                                                          zip(prior, current)) / sum(a["is_error"] for a in prior)
                diagnostics[name]["v1_protection_rate"] = sum(not a["is_error"] and not b["is_error"] for a, b in
                                                              zip(prior, current)) / sum(not a["is_error"] for a in prior)
        if enabled:
            raw["Initial"] = result["history"][0]["initial_transport"]
            diagnostics["Initial"], _ = transport_diagnostics(raw["Initial"], expected, None, {})
            for name, data in diagnostics.items():
                tables["margin_and_support"].extend({"endpoint": name, "group": key, **value}
                                                     for key, value in data["strata"].items())
        correct = sum(row["true_label"] == row["predicted_label"] for row in result["Best"]["predictions"])
        decision = decide(result["Best"]["metrics"], base_metrics, correct)
        for name, rows in tables.items():
            if rows:
                csv_write(stage / "tables" / f"{name}.csv", rows)
        render_figures(stage, tables)
        checkpoints = {"hashes": result["checkpoints"], "common_initialization": result["initialization"],
                       "private_initialization": private, "parameters": [result["parameter_count"],
                       result["deployment_parameter_count"]], "best_epoch": result["best_epoch"],
                       "endpoint_epoch": result["endpoint_epoch"], "actual_pairing": result["batch_pairing"],
                       "curriculum_membership_sha256": result["curriculum_membership_sha256"]}
        # Keep masks as ordered boolean lists, along with six-class probabilities
        # and the full kernel, so the margin and flow summaries can be replayed.
        groups = {name: {key: mask.tolist() for key, mask in data.items()} for name, data in masks.items()}
        for name, data in {"identity": identity, "preflight": preflight, "sampler_tape": tape,
                           "structure": support, "trajectory": result["history"], "decision": decision,
                           "best_deployment_synthetic": deployment(), "checkpoint_identity": checkpoints,
                           "transport_predictions": raw, "transport_diagnostics": diagnostics,
                           "support_strata": groups}.items():
            write_json_atomic(stage / f"{name}.json", data)
        files = {p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json_atomic(stage / MANIFEST_NAME, {**HOLD, "schema": f"{SCHEMA}_analysis_v1", "task": TASK,
            "mode": identity["mode"], "identity_sha256": json_identity(identity), "dev_sha256": json_identity(expected),
            "updates": result["optimizer_steps"], "classification": decision, "files": files})
        stage.rename(directory)
    manifest = json.loads((directory / MANIFEST_NAME).read_bytes())
    if manifest["identity_sha256"] != json_identity(identity):
        raise ValueError("R05 analysis directory belongs to a different batch")
    if not archive.exists():
        pack_verified(directory, archive, manifest["files"])
    checked = verify(archive)
    if checked["identity_sha256"] != manifest["identity_sha256"]:
        raise ValueError("R05 archive belongs to a different batch")
    return checked


def verify(archive):
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        names = {member.name for member in members}
        if len(members) != len(names) or any(not member.isfile() or PurePosixPath(member.name).is_absolute()
                or ".." in PurePosixPath(member.name).parts or "\\" in member.name for member in members):
            raise ValueError("invalid R05 archive member layout")
        def raw(name):
            return stream.extractfile(name).read()
        def record(name):
            return json.loads(raw(f"{name}.json"))
        def rows(name):
            return list(DictReader(StringIO(raw(f"tables/{name}.csv").decode("utf-8"))))
        manifest = json.loads(raw(MANIFEST_NAME))
        validate_hold(manifest)
        if (manifest["schema"] != f"{SCHEMA}_analysis_v1" or manifest["task"] != TASK
                or names != set(manifest["files"]) | {MANIFEST_NAME}
                or any(sha256(raw(name)).hexdigest() != digest for name, digest in manifest["files"].items())):
            raise ValueError("R05 archive hashes or schema differ")
        identity, preflight, tape, support, history, checkpoints, deployment = (
            record(name) for name in ("identity", "preflight", "sampler_tape", "structure", "trajectory",
                                      "checkpoint_identity", "best_deployment_synthetic"))
        validate_hold(identity)
        validate_hold(preflight)
        formal, enabled = identity["mode"] == "formal", identity["recipe"]["enabled"]
        best = min(history, key=lambda row: (-row["dev"]["weighted_f1"], row["dev"]["loss"], row["epoch"]))
        if (identity["mode"] not in ("formal", "synthetic") or identity["mode"] != manifest["mode"]
                or preflight["mode"] != identity["mode"] or preflight["status"] != "PASS"
                or preflight["optimizer_updates"] != 0 or preflight["real_inferences"] != 0
                or preflight["sampler_sha256"] != json_identity(tape)
                or not deployment["path_parity"]["required_pass"]
                or preflight["initialization"] != checkpoints["common_initialization"]
                or preflight["probes"].get("private_initialization") != checkpoints["private_initialization"]
                or checkpoints["best_epoch"] != best["epoch"] or checkpoints["endpoint_epoch"] != len(history)
                or tuple(checkpoints["parameters"]) != (PARAMETERS if enabled else V1_PARAMETERS[PRODUCT])
                or manifest["identity_sha256"] != json_identity(identity)):
            raise ValueError("R05 archive preflight, selector or parameter count differs")
        if formal:
            validate_hold(support)
            cohort = support["cohort"]
            if (not enabled or len(history) != EPOCHS or len(cohort["keys"]) != 274 or
                    cohort["sha256"] != json_identity(cohort["keys"]) or
                    identity["preflight_sha256"] != sha256(raw("preflight.json")).hexdigest() or
                    preflight["structure_sha256"] != sha256(raw("structure.json")).hexdigest()):
                raise ValueError("R05 formal preflight hashes or cohort differ")
        elif preflight["static_support_sha256"] != json_identity(support):
            raise ValueError("R05 synthetic support hash differs")
        updates = replay(history, initialization=checkpoints["common_initialization"], enabled=enabled,
                         tape=tape, support=support, formal=formal)["optimizer_steps"]
        if formal and (len(updates) != UPDATES or json_identity([signature(s) for s in updates]) != preflight["rng_chain_sha256"]):
            raise ValueError("formal R05 update count or RNG differs")
        exported = rows("optimizer_steps")
        if (len(updates) != manifest["updates"] or len(exported) != len(updates) or
                any(any(float(row[key]) != step[key] for key in LOSSES if key in step)
                    or (enabled and json.loads(row["transport"]) != step["transport"])
                    for row, step in zip(exported, updates))):
            raise ValueError("R05 archived optimizer steps differ")
        arm = ARM if enabled else PRODUCT
        raw_transport, diagnostics, groups = (record(name) for name in
                                              ("transport_predictions", "transport_diagnostics", "support_strata"))
        predictions, scored, counts = rows("predictions"), {}, {}
        for metric in rows("overall_metrics"):
            key = metric["arm"], metric["endpoint"]
            selected = [prediction(row) for row in predictions if (row["arm"], row["endpoint"]) == key]
            expected = entries(selected)
            if key in scored or json_identity(expected) != manifest["dev_sha256"] or formal and len(expected) != 980:
                raise ValueError("R05 endpoint population differs")
            report, calibration, _, _ = _endpoint(selected, expected, float(metric["loss"]))
            correct = sum(row["true_label"] == row["predicted_label"] for row in selected)
            if (int(metric["correct"]) != correct or any(float(metric[k]) != report["metrics"][k] for k in METRICS)
                    or any(not np.isclose(float(metric[k]), value, atol=1e-12, rtol=1e-12)
                           for k, value in calibration.items())):
                raise ValueError("R05 metrics do not reproduce from raw predictions")
            if key[0] == arm:
                chosen = best if key[1] == "Best" else history[-1]
                if int(metric["epoch"]) != chosen["epoch"] or report["metrics"] != chosen["dev"]:
                    raise ValueError("R05 Dev metrics are inconsistent with the selected checkpoint")
                if enabled:
                    endpoint = key[1]
                    mask = {k: np.asarray(value, dtype=bool) for k, value in groups[endpoint].items()}
                    if formal:
                        cohort_keys = {tuple(key) for key in cohort["keys"]}
                        cohort_mask = [(did, uid) in cohort_keys for uid, did, _ in expected]
                        if len(cohort_keys) != 274 or not np.array_equal(mask["fixed_274"], cohort_mask):
                            raise ValueError("R05 paired cohort membership differs")
                    recomputed, _ = transport_diagnostics(raw_transport[endpoint], expected, selected, mask)
                    if any(recomputed[k] != diagnostics[endpoint][k] for k in recomputed):
                        raise ValueError("R05 archived transport summaries differ")
                    if endpoint == "Best":
                        start, _ = transport_diagnostics(raw_transport["Initial"], expected, None, {})
                        if start != diagnostics["Initial"] or raw_transport["Initial"] != history[0]["initial_transport"]:
                            raise ValueError("R05 initial predictions or calibration differ")
            scored[key], counts[key] = report["metrics"], correct
        arms = {arm} | ({PRODUCT} if formal else set()) | ({"R05_CURRENT"} if enabled else set())
        if set(scored) != {(name, endpoint) for name in arms for endpoint in ENDPOINTS}:
            raise ValueError("incomplete R05 endpoint grid")
        decision = decide(scored[arm, "Best"], scored[PRODUCT, "Best"] if formal else None, counts[arm, "Best"])
        if decision != manifest["classification"] or decision != record("decision"):
            raise ValueError("R05 archived verdict differs")
    return {"status": "PASS", "sha256": sha256_file(archive), "identity_sha256": manifest["identity_sha256"],
            "updates": len(updates), "classification": decision}
