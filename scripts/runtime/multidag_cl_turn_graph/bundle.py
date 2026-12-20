"""Bounded result archive for the four-arm turn comparison. No model deserialization."""
from math import isfinite
from statistics import median
import re

from scripts.analysis.models.multidag_cl.role_history import summarize
from scripts.runtime.multidag_cl_role_history.bundle import (
    _check, _check_run, _hold, _identity, publish_archive, verify_archive,
)
from .spec import COUNTS, MODES, PLAN


def _cost(run, synthetic):
    history = run["history"]
    updates = [s["update_seconds"] for epoch in history for s in epoch["steps"]]
    times = [ep["dev_seconds"] for ep in history]
    _check(all(isfinite(t) and t >= 0 for t in times + updates), "invalid runtime measurement")
    peaks = [ep["gpu_peak_reserved_bytes"] for ep in history]
    allocated = [ep["gpu_peak_bytes"] for ep in history]
    _check(synthetic or all(type(a) is int and type(r) is int and 0 < a <= r
                            for a, r in zip(allocated, peaks)), "missing CUDA peak data")
    return {"parameters_training": run["parameter_count"], "parameters_deployed": run["deployment_parameter_count"],
            "median_update_seconds": median(updates), "median_dev_pass_seconds": median(times),
            "peak_allocated_bytes": None if synthetic else max(allocated),
            "peak_reserved_bytes": None if synthetic else max(peaks)}


def _compute(receipt, runs, ledgers, rows):
    tiny = receipt["synthetic"]
    _hold(receipt["hold"])
    binding = {k: v for k, v in receipt.items() if k not in ("binding_sha256", "checks")}
    _check(type(tiny) is bool and _identity(binding) == receipt["binding_sha256"]
           and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", receipt["head"])
           and receipt["plan"] == PLAN and receipt["seed"] == PLAN["seed"]
           and receipt["arms"] == receipt["new"] == list(MODES)
           and set(runs) == set(ledgers) == set(receipt["initializations"]) == set(MODES),
           "unexpected graph study or mismatched receipt")
    n, steps = receipt["epochs"], receipt["steps_per_epoch"]
    _check((n, steps) == ((2, 2) if tiny else (30, 7)), "invalid update schedule")
    if not tiny:
        _check(receipt["git_identity"]["commit"] == receipt["head"]
               and receipt["git_identity"]["candidate_verified"] is True
               and set(receipt["sources"]) == set(receipt["git_identity"]["blobs"])
               and receipt["counts"] == {"train": [100, 4830], "dev": [20, 980]},
               "incorrect source or dataset record")
    result = summarize(rows, MODES, [PLAN["seed"]], formal=not tiny)
    reference = runs["speaker"]
    baseline = reference["initialization"]
    costs = {}
    for name in MODES:
        run = runs[name]
        init = run["initialization"]
        _check((run["parameter_count"], run["deployment_parameter_count"]) == COUNTS[name]
               and run["experiment"]["protocol"] == PLAN["schema"]
               and run["batch_pairing"] == reference["batch_pairing"]
               and init == receipt["initializations"][name]
               and init["shared_sha256"] == baseline["shared_sha256"]
               and init["first_update_rng"] == baseline["first_update_rng"]
               and (init == baseline if name != "original" else
                    init["seeds"]["original"] == PLAN["graph_seed_original"]
                    and init["all_sha256"] != baseline["all_sha256"]), "unpaired graph initialization")
        _check_run(name, receipt, run, ledgers[name], result, rows)
        costs[name] = _cost(run, tiny)
    if tiny:
        _check(any(s["hard_ce"] != t["hard_ce"]
                   for s, t in zip(ledgers["speaker"]["rows"], ledgers["turn"]["rows"])),
               "synthetic exercise never distinguished unequal turns")
    best = result["endpoints"]["Best"]["arms"]
    base, candidate = (best[a]["by_seed"][str(PLAN["seed"])] for a in ("speaker", "turn"))
    delta = candidate["correct"] - base["correct"]
    gain = candidate["weighted_f1"] - base["weighted_f1"]
    reproduced = (base["epoch"] == 8 and base["correct"] == 697
                  and abs(base["weighted_f1"] - 0.7069825506567467) < 1e-12)
    advance = delta >= PLAN["minimum_gain_correct"] and gain >= PLAN["minimum_gain_weighted_f1"]
    decision = "ADVANCE_TO_CONFIRMATION" if advance else "STOP"
    result["summary"] = {"updates": n * steps * len(MODES), "test_policy": "HOLD",
                         "speaker_correct": base["correct"], "turn_correct": candidate["correct"],
                         "turn_minus_speaker_correct": delta, "turn_minus_speaker_weighted_f1": gain,
                         "historical_baseline_metrics_match": reproduced if not tiny else None,
                         "decision": "SYNTHETIC_ONLY" if tiny else decision if reproduced else "REVIEW_REFERENCE"}
    result["costs"] = costs
    result["measurement_scope"] = ("Medians over recorded updates and complete validation passes. "
                                   "Includes runtime overhead. Reserved GPU memory includes allocator cache. "
                                   "These are not deployment latency measurements.")
    return result


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows):
    return publish_archive(directory, "turn_graph_2026.zip", receipt=receipt, runs=runs, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
