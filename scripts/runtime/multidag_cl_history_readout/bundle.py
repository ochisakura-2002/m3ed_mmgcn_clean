"""Cross-round matched references and one archive for the two datasets."""
from scripts.runtime.multidag_cl_parallel_study.bundle import _iemocap, _meld_plan, check_meld_runs
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest
from scripts.runtime.multidag_cl_role_history.bundle import _check, _same, publish_archive, verify_archive
from scripts.runtime.multidag_cl_source_mass.bundle import _counts
from .spec import ARMS, IEM_MASS_SHA, MELD_COUNTS, MELD_MODES, MELD_SHA, PLAN


def _comparisons(scores):
    result = {}
    for mode in ARMS[2:]:
        references = ["mass", "fixed"] if mode == "agreement" else ["mass"]
        result[mode] = {base: {key: scores[mode][key] - scores[base][key]
                               for key in ("correct", "accuracy", "weighted_f1", "macro_f1")}
                        for base in references}
    return result


def _meld(receipt, runs):
    plan, tiny = receipt["meld"], receipt["synthetic"]
    if plan["status"] != "READY":
        from scripts.runtime.multidag_cl_parallel_study.bundle import _meld as skipped
        _check(set(receipt["train_counts"]) == {"iemocap"}, "unexpected training counts")
        return skipped(receipt, runs)
    source = plan["control"]
    reused = source == "REUSE_R08"
    _check(source == receipt["reference_source"] or
           (source == "REFIT_INITIALIZATION" and receipt["reference_source"] == "REUSE_R08"),
           "inconsistent reference sources")
    expected = dict(_meld_plan(tiny), control=source, modes=list(MELD_MODES[2:] if reused else MELD_MODES),
                    initial=runs["speaker"]["identity"]["initial"])
    _check(_same(expected, plan), "unexpected MELD plan")
    counts = receipt["train_counts"]["meld"]
    _counts(counts, 7, plan["counts"]["train"][1])
    _check(tiny or counts == MELD_COUNTS, "MELD frequencies changed")
    bindings = {}
    if reused:
        for mode, sha in MELD_SHA.items():
            _check(digest(runs[mode]) == sha, "archived MELD result changed")
            bindings[mode] = runs[mode]["identity"]["binding"]
    summary = check_meld_runs(receipt, runs, MELD_MODES, archived_binding=bindings)
    fit = runs["speaker"]["epochs"][0]["fit"]["confusion_matrix"]
    _check([sum(row) for row in fit] == counts, "MELD support mismatch")
    summary["control"] = source
    summary["updates"] -= sum(runs[arm]["updates"] for arm in bindings)
    scores = {k: v["selected"] for k, v in summary["modes"].items()}
    summary["deltas"] = _comparisons(scores)
    return summary


def _compute(receipt, runs, ledgers, rows):
    try:
        _check(set(runs) == {"iemocap", "meld"}, "incorrect dataset sections")
        source = receipt["reference_source"]
        _check(source in (("SYNTHETIC",) if receipt["synthetic"] else
                          ("REUSE_R08", "REFIT_MISMATCH", "REFIT_MISSING")), "invalid reference plan")
        _counts(receipt["train_counts"]["iemocap"], 6, receipt["counts"]["train"][1])
        archived = ()
        if source == "REUSE_R08":
            _check(digest([x for x in rows if x["arm"] == "mass"]) == IEM_MASS_SHA,
                   "archived IEMOCAP mass predictions changed")
            archived = ("mass",)
        analysis, iemo = _iemocap(receipt, runs["iemocap"], ledgers, rows, arms=ARMS, plan=PLAN,
                                  archived=archived)
        analysis["conventions"] = analysis["conventions"].replace(
            "All differences", "Endpoint speaker_minus_control and paired bootstrap differences")
        analysis["conventions"] += (
            " In summary.deltas each entry subtracts the named control from the candidate."
            " Summary delta_correct and delta_weighted_f1 subtract the original speaker model.")
        best = analysis["endpoints"]["Best"]["arms"]
        scores = {k: v["by_seed"]["2026"] for k, v in best.items()}
        iemo["mass_control"] = source
        iemo["mass_reference"] = iemo["candidates"].pop("mass")
        iemo["mass_reference"].pop("decision")
        iemo["deltas"] = _comparisons(scores)
        for mode, result in iemo["candidates"].items():
            if result["decision"] == "ADVANCE_TO_CONFIRMATION":
                wins = all(v["correct"] > 0 and v["weighted_f1"] > 0
                           for v in iemo["deltas"][mode].values())
                if not wins:
                    result["decision"] = "NO_PAIRED_IMPROVEMENT"
        meld = _meld(receipt, runs["meld"])
        analysis["summary"] = dict(updates=iemo["updates"] + meld["updates"], iemocap=iemo, meld=meld,
                                   test_policy="HOLD", decision="SYNTHETIC_ONLY" if receipt["synthetic"]
                                   else "PER_CANDIDATE")
        return analysis
    except (KeyError, IndexError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed history readout evidence") from exc


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows, meld):
    return publish_archive(directory, "history_readout_2026.zip", receipt=receipt,
                           runs={"iemocap": runs, "meld": meld}, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
