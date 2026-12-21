"""Cross-round matched references and one archive for the two datasets."""
from scripts.runtime.multidag_cl_parallel_study.bundle import _iemocap, _meld_plan, check_meld_runs
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest
from scripts.runtime.multidag_cl_role_history.bundle import _check, _same, publish_archive, verify_archive
from scripts.runtime.multidag_cl_source_mass.bundle import _counts
from . import audit, champion
from scripts.runtime.multidag_cl_speaker_bands import audit as historical
from .training import previous, rate, validate_meld, validate_iemo
from .spec import ARMS, CONTROLS, NEW, PAIRED, IEM_SHA, MELD_COUNTS, MELD_MODES, MELD_SHA, PLAN, extra, parameter_counts


def _comparisons(scores):
    result = {}
    for mode in NEW:
        if mode not in scores:
            continue
        references = ["prototype", "inertia", "cool", "delta"]
        more = {"shared": ["side"], "guard": ["merge", "shield"], "full": ["merge", "guard", "shared"]}
        references.extend(m for m in more.get(mode, []) if m in scores)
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
                        validate_meld(step, mode, i)
                valid = [x + y for x, y in zip(valid, detail["valid"])]
                eligible = [x + y for x, y in zip(eligible, detail["eligible"])]
            _check(valid == [v * len(history) for v in receipt["train_counts"][dataset]],
                   "anchor counts do not match training labels")
            counts = dict(valid=valid, eligible=eligible)
            _check(not data or counts == next(iter(data.values())), "paired anchor coverage changed")
            data[mode] = counts
        result[dataset] = data
    return result


def _paired_initials(values, modes=ARMS):
    if set(values) != set(modes):
        return False
    groups = (("speaker", "prototype", "cool"), ("inertia",), ("delta", "shield", "side", "shared"), PAIRED)
    return (len(set(values.values())) == len(groups)
            and all(len({values[m] for m in group if m in values}) == 1 for group in groups)
            and all(isinstance(v, str) and len(v) == 64 for v in values.values()))


def _audit_rates(dataset, group, tiny):
    from statistics import mean
    curves = {}
    for mode, run in group.items():
        if mode not in NEW + ("cool", "delta"):
            continue
        history = run["history" if dataset == "iemocap" else "epochs"]
        steps = len(history[0]["steps"])
        for i, ep in enumerate(history):
            _check(len(ep["steps"]) == steps and all(
                step["learning_rate"] == rate(mode, i * steps + j, steps)
                for j, step in enumerate(ep["steps"])), "learning rate differs from plan")
        scores = [ep["dev"] for ep in history]
        results = [s["accuracy"] >= 706 / 980 and s["weighted_f1"] > PLAN["minimum_weighted_f1"]
                   if dataset == "iemocap" else s["weighted_f1"] > 0.5704651777145243 for s in scores]
        longest = current = 0
        for hit in results:
            current = current + 1 if hit else 0
            longest = max(longest, current)
        curves[mode] = dict(hits=sum(results), longest=longest,
                            best_three=max((mean(s["weighted_f1"] for s in scores[i:i+3])
                                            for i in range(len(scores)-2)), default=None),
                            last_five=mean(s["weighted_f1"] for s in scores[-5:]),
                            after_cooling=None if tiny else mean(s["weighted_f1"] for s in scores[8:11]))
    return curves


def _meld(receipt, runs):
    plan, tiny = receipt["meld"], receipt["synthetic"]
    if plan["status"] != "READY":
        from scripts.runtime.multidag_cl_parallel_study.bundle import _meld as skipped
        _check(set(receipt["train_counts"]) == {"iemocap"}, "unexpected training counts")
        return skipped(receipt, runs)
    source = plan["control"]
    reused = source == "REUSE_R15"
    _check(source == receipt["reference_source"] or
           (source == "REFIT_INITIALIZATION" and receipt["reference_source"] == "REUSE_R15"),
           "inconsistent reference sources")
    initials = plan["arm_initial"]
    _check(_paired_initials(initials, MELD_MODES), "MELD initialization plan")
    expected = dict(_meld_plan(tiny), arm_initial=initials, control=source, modes=list(MELD_MODES[5:] if reused else MELD_MODES),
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
                          ("REUSE_R15", "REFIT_MISMATCH", "REFIT_MISSING")), "invalid reference plan")
        _counts(receipt["train_counts"]["iemocap"], 6, receipt["counts"]["train"][1])
        archived = ()
        if source == "REUSE_R15":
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
        for name in CONTROLS[1:]:
            reference = iemo["candidates"].pop(name)
            reference.pop("decision")
            iemo[name + "_reference"] = reference
        iemo["deltas"] = _comparisons(scores)
        for mode, result in iemo["candidates"].items():
            if result["decision"] == "ADVANCE_TO_CONFIRMATION":
                gain = iemo["deltas"][mode]["prototype"]
                wins = gain["correct"] > 0 and gain["weighted_f1"] > 0
                if not wins:
                    result["decision"] = "NO_PAIRED_IMPROVEMENT"
        meld = _meld(receipt, runs["meld"])
        analysis["decoder_dev"] = {ds: {k: historical.summary(ds, v, k) for k, v in group.items()
                                        if k in CONTROLS} for ds, group in runs.items()}
        analysis["stability"] = {ds: _audit_rates(ds, group, receipt["synthetic"]) for ds, group in runs.items()}
        analysis["independent_pairs"] = {m: audit.paired_scores(runs["iemocap"][m], receipt["synthetic"])
                                         for m in ("merge", "guard")}
        analysis["control_views"] = {ds: {k: historical.views_summary(ds, v, k) for k, v in group.items()
                                          if k in CONTROLS} for ds, group in runs.items()}
        analysis["anchor_coverage"] = _coverage(receipt, runs)
        analysis["summary"] = dict(updates=iemo["updates"] + meld["updates"], iemocap=iemo, meld=meld,
                                   test_policy="HOLD", decision="SYNTHETIC_ONLY" if receipt["synthetic"]
                                   else "PER_CANDIDATE")
        return analysis
    except (KeyError, IndexError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed speaker history evidence") from exc


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows, meld):
    champion.verify_leaders(directory.parents[2], receipt["synthetic"], runs, meld)
    return publish_archive(directory, "speaker_bridge_2026.zip", receipt=receipt,
                           runs={"iemocap": runs, "meld": meld}, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
