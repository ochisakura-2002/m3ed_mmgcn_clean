"""Cross-round matched references and one archive for the two datasets."""
from scripts.runtime.multidag_cl_parallel_study.bundle import _iemocap, _meld_plan, check_meld_runs
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest
from scripts.runtime.multidag_cl_role_history.bundle import _check, _same, publish_archive, verify_archive
from scripts.runtime.multidag_cl_source_mass.bundle import _counts
from . import audit, champion
from .training import previous, validate_terms, validate_iemo
from .spec import ARMS, AVERAGES, IEM_SHA, MELD_COUNTS, MELD_MODES, MELD_SHA, PLAN, extra, parameter_counts


def _comparisons(scores):
    result = {}
    for mode in ARMS[3:]:
        references = ["prototype", "inertia"] + {"full": ["stable", "joint", "change", "average"],
                                                "joint": ["change"], "stable": ["average"]}.get(mode, [])
        result[mode] = {base: {key: scores[mode][key] - scores[base][key]
                               for key in ("correct", "accuracy", "weighted_f1", "macro_f1")}
                        for base in references}
    return result


def _coverage(receipt, runs):
    result = {}
    for dataset, classes in (("iemocap", 6), ("meld", 7)):
        data = {}
        for mode, run in runs[dataset].items():
            if mode == "speaker":
                continue
            history = run["history" if dataset == "iemocap" else "epochs"]
            valid, eligible = [0] * classes, [0] * classes
            steps = [s for ep in history for s in ep["steps"]]
            for i, step in enumerate(steps):
                detail = step["representation"]
                if dataset == "iemocap":
                    validate_iemo(step, mode, receipt["batches"][i], receipt["signatures"][i], i)
                else:
                    if mode == "prototype":
                        previous.validate_detail(detail, mode, i, step["loss"], classes)
                    else:
                        validate_terms(step, mode, i, classes, step["loss"])
                valid = [x + y for x, y in zip(valid, detail["valid"])]
                eligible = [x + y for x, y in zip(eligible, detail["eligible"])]
            _check(valid == [v * len(history) for v in receipt["train_counts"][dataset]],
                   "anchor counts do not match training labels")
            counts = dict(valid=valid, eligible=eligible)
            _check(not data or counts == next(iter(data.values())), "paired anchor coverage changed")
            data[mode] = counts
        result[dataset] = data
    return result


def _averaging(dataset, group):
    timeline = "history" if dataset == "iemocap" else "epochs"
    field = "objective" if dataset == "iemocap" else "loss"
    result = {}
    for mode, run in group.items():
        if mode not in AVERAGES:
            _check("moving_average_steps" not in run, "unexpected averaging counters")
            continue
        selected = run["best_epoch"] if dataset == "iemocap" else run["endpoints"]["selected"]["epoch"]
        history = run[timeline]
        counts = run["moving_average_steps"]
        _check(counts == {"selected": sum(len(ep["steps"]) for ep in history[:selected]),
                          "last": sum(len(ep["steps"]) for ep in history)}, "wrong moving average counts")
        result[mode] = counts
    if "full" in group and "joint" in group:
        left, right = ([s[field] for ep in group[m][timeline] for s in ep["steps"]] for m in ("full", "joint"))
        _check(len(left) == len(right) > 0, "incomplete online comparison")
        result["full_vs_joint_max_training_loss_difference"] = max(abs(x-y) for x, y in zip(left, right))
    return result


def _paired_initials(values):
    return (set(values) == set(ARMS)
            and values["speaker"] == values["prototype"] == values["average"]
            and values["inertia"] == values["plain"] == values["stable"]
            and values["joint"] == values["full"] and len(set(values.values())) == 4
            and all(isinstance(v, str) and len(v) == 64 for v in values.values()))


def _meld(receipt, runs):
    plan, tiny = receipt["meld"], receipt["synthetic"]
    if plan["status"] != "READY":
        from scripts.runtime.multidag_cl_parallel_study.bundle import _meld as skipped
        _check(set(receipt["train_counts"]) == {"iemocap"}, "unexpected training counts")
        return skipped(receipt, runs)
    source = plan["control"]
    reused = source == "REUSE_R13"
    _check(source == receipt["reference_source"] or
           (source == "REFIT_INITIALIZATION" and receipt["reference_source"] == "REUSE_R13"),
           "inconsistent reference sources")
    initials = plan["arm_initial"]
    _check(_paired_initials(initials), "MELD initialization plan")
    expected = dict(_meld_plan(tiny), arm_initial=initials, control=source, modes=list(MELD_MODES[3:] if reused else MELD_MODES),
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
    summary = check_meld_runs(receipt, runs, MELD_MODES, archived_binding=bindings,
                              sizes=parameter_counts, initials=initials)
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
                          ("REUSE_R13", "REFIT_MISMATCH", "REFIT_MISSING")), "invalid reference plan")
        _counts(receipt["train_counts"]["iemocap"], 6, receipt["counts"]["train"][1])
        archived = ()
        if source == "REUSE_R13":
            for arm, sha in IEM_SHA.items():
                _check(digest([x for x in rows if x["arm"] == arm]) == sha,
                       f"archived IEMOCAP {arm} predictions changed")
            archived = tuple(IEM_SHA)
        arch = receipt["architecture"]
        _check(set(arch) == set(ARMS) and all(arch[m]["count"] == extra(m) for m in ARMS)
               and _paired_initials({m: v["initial"] for m, v in arch.items()})
               and all(v["experiment"]["architecture"] == arch[m] for m, v in runs["iemocap"].items()),
               "IEMOCAP shared and additional parameters differ from preflight")
        analysis, iemo = _iemocap(receipt, runs["iemocap"], ledgers, rows, arms=ARMS, plan=PLAN,
                                  archived=archived, sizes=parameter_counts)
        analysis["conventions"] = analysis["conventions"].replace(
            "All differences", "Endpoint speaker_minus_control and paired bootstrap differences")
        analysis["conventions"] += (
            " In summary.deltas each entry subtracts the named control from the candidate."
            " Summary delta_correct and delta_weighted_f1 subtract the original speaker model.")
        best = analysis["endpoints"]["Best"]["arms"]
        scores = {k: v["by_seed"]["2026"] for k, v in best.items()}
        iemo["prototype_control"] = source
        iemo["prototype_reference"] = iemo["candidates"].pop("prototype")
        iemo["prototype_reference"].pop("decision")
        iemo["inertia_reference"] = iemo["candidates"].pop("inertia")
        iemo["inertia_reference"].pop("decision")
        iemo["deltas"] = _comparisons(scores)
        for mode, result in iemo["candidates"].items():
            if result["decision"] == "ADVANCE_TO_CONFIRMATION":
                gain = iemo["deltas"][mode]["prototype"]
                wins = gain["correct"] > 0 and gain["weighted_f1"] > 0
                if not wins:
                    result["decision"] = "NO_PAIRED_IMPROVEMENT"
        meld = _meld(receipt, runs["meld"])
        analysis["decoder_dev"] = {ds: {k: audit.summary(ds, v, k) for k, v in group.items()}
                                 for ds, group in runs.items()}
        analysis["moving_average"] = {ds: _averaging(ds, group) for ds, group in runs.items()}
        analysis["views_dev"] = {ds: {k: audit.views_summary(ds, v, k) for k, v in group.items()}
                                 for ds, group in runs.items()}
        analysis["anchor_coverage"] = _coverage(receipt, runs)
        analysis["summary"] = dict(updates=iemo["updates"] + meld["updates"], iemocap=iemo, meld=meld,
                                   test_policy="HOLD", decision="SYNTHETIC_ONLY" if receipt["synthetic"]
                                   else "PER_CANDIDATE")
        return analysis
    except (KeyError, IndexError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed speaker change evidence") from exc


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows, meld):
    champion.verify_leaders(directory.parents[2], receipt["synthetic"], runs, meld)
    return publish_archive(directory, "speaker_change_2026.zip", receipt=receipt,
                           runs={"iemocap": runs, "meld": meld}, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
