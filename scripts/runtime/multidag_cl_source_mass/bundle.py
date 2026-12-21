"""Keep the old MELD control verifiable without counting it as new work."""
from scripts.runtime.multidag_cl_parallel_study.bundle import _iemocap, _meld_plan, check_meld_runs
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest
from scripts.runtime.multidag_cl_role_history.bundle import _check, _same, publish_archive, verify_archive
from .spec import ARMS, MELD_COUNTS, MELD_MODES, PLAN, REFERENCE_SHA


def _counts(counts, classes, size):
    _check(isinstance(counts, list) and len(counts) == classes and sum(counts) == size
           and all(type(n) is int and n > 0 for n in counts), "invalid training split class counts")


def _meld(receipt, runs):
    plan, tiny = receipt["meld"], receipt["synthetic"]
    if plan["status"] != "READY":
        from scripts.runtime.multidag_cl_parallel_study.bundle import _meld as skipped
        _check(set(receipt["train_counts"]) == {"iemocap"}, "unexpected training counts")
        return skipped(receipt, runs)
    source = plan["control"]
    reused = source == "REUSE_R07"
    _check(source in (("SYNTHETIC",) if tiny else ("REUSE_R07", "REFIT_MISSING", "REFIT_MISMATCH",
                                                     "REFIT_INITIALIZATION")),
           "invalid MELD reference source")
    expected = dict(_meld_plan(tiny), control=source, modes=list(MELD_MODES[1:] if reused else MELD_MODES),
                    initial=runs["speaker"]["identity"]["initial"])
    _check(_same(expected, plan), "unexpected MELD recipe or population")
    _check(set(receipt["train_counts"]) == {"iemocap", "meld"}, "unexpected training counts")
    counts = receipt["train_counts"]["meld"]
    _counts(counts, 7, plan["counts"]["train"][1])
    _check(tiny or counts == MELD_COUNTS, "MELD frequencies differ from the registered training set")
    control = runs["speaker"]
    if reused:
        _check(digest(control) == REFERENCE_SHA, "archived reference changed")
    summary = check_meld_runs(receipt, runs, MELD_MODES,
                              archived_binding=control["identity"]["binding"] if reused else None)
    fit = control["epochs"][0]["fit"]["confusion_matrix"]
    _check([sum(row) for row in fit] == counts, "training count mismatch")
    summary["control"] = source
    if reused:
        summary["updates"] -= control["updates"]
    base = summary["modes"]["speaker"]["selected"]
    for mode in MELD_MODES[1:]:
        result = summary["modes"][mode]
        result["delta_vs_speaker"] = {k: result["selected"][k] - base[k]
                                      for k in ("correct", "accuracy", "weighted_f1", "macro_f1")}
    return summary


def _compute(receipt, runs, ledgers, rows):
    try:
        _check(set(runs) == {"iemocap", "meld"}, "missing dataset section")
        _counts(receipt["train_counts"]["iemocap"], 6, receipt["counts"]["train"][1])
        analysis, iemo = _iemocap(receipt, runs["iemocap"], ledgers, rows, arms=ARMS, plan=PLAN)
        meld = _meld(receipt, runs["meld"])
        analysis["summary"] = dict(updates=iemo["updates"] + meld["updates"], iemocap=iemo, meld=meld,
                                   test_policy="HOLD", decision="SYNTHETIC_ONLY" if receipt["synthetic"]
                                   else "PER_CANDIDATE")
        return analysis
    except (KeyError, IndexError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed source-mass study evidence") from exc


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows, meld):
    return publish_archive(directory, "source_mass_2026.zip", receipt=receipt,
                           runs={"iemocap": runs, "meld": meld}, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
