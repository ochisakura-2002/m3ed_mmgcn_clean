"""Single-candidate evidence with a fixed, twice-reproduced historical reference."""
from scripts.runtime.multidag_cl_role_history.bundle import (
    _check, paired_analysis, publish_archive, verify_archive,
)
from .spec import ARMS, BASELINE_SHA256, PLAN


def _compute(receipt, runs, ledgers, rows):
    tiny = receipt["synthetic"]
    new = ARMS if tiny else PLAN["train"]
    _check(receipt["plan"] == PLAN and receipt["new"] == new and set(runs) == set(new)
           and (receipt["epochs"], receipt["steps_per_epoch"]) == ((2, 2) if tiny else (30, 7)),
           "invalid candidate or training budget")
    if not tiny:
        _check(receipt["reference_sha256"] == BASELINE_SHA256
               and receipt["git_identity"]["commit"] == receipt["head"]
               and receipt["git_identity"]["candidate_verified"] is True
               and set(receipt["git_identity"]["blobs"]) == set(receipt["sources"])
               and receipt["counts"] == {"train": [100, 4830], "dev": [20, 980]},
               "incorrect archived reference, population or source")
    for run in runs.values():
        _check(run["experiment"]["protocol"] == PLAN["schema"]
               and (run["parameter_count"], run["deployment_parameter_count"]) == (2326402, 2325238),
               "fusion experiment identity or parameter count differs")
    if tiny:
        _check(any(a["hard_ce"] != b["hard_ce"] for a, b in
                   zip(ledgers["speaker"]["rows"], ledgers["reference"]["rows"])),
               "synthetic training did not exercise the reference path")
    analysis = paired_analysis(receipt, runs, ledgers, rows, arms=ARMS)
    best = analysis["endpoints"]["Best"]["arms"]
    base, candidate = (best[name]["by_seed"]["2026"] for name in ARMS)
    analysis["summary"].update(reference_minus_speaker_correct=candidate["correct"] - base["correct"],
                               reference_minus_speaker_weighted_f1=candidate["weighted_f1"] - base["weighted_f1"])
    return analysis


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows):
    return publish_archive(directory, "speaker_reference_2026.zip", receipt=receipt, runs=runs, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
