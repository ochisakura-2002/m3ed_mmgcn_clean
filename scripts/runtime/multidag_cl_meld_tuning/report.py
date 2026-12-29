"""Paired MELD Train/Dev summaries. Never archive per-turn data, slots or raw receipts."""
import csv
from hashlib import sha256
from io import StringIO
import math
from statistics import mean, stdev

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_parallel_study.meld_data import LABELS
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import selection
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_supplement import bundle
from . import r31, r33, r33_diagnostics, r34, r34_calibration

RATES = bundle.METRICS
CLASS_RATES = ("precision", "recall", "f1")
BASE = "baseline"


def _csv(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: bundle.as_json(v).decode() if isinstance(v, (dict, list)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode()


def _design(plan, finalists):
    screen, fresh = list(plan["screen_seeds"]), list(plan["confirm_seeds"])
    seeds = screen + fresh
    modes = sorted(plan["arms"])
    require(screen and len(seeds) == len(set(seeds)) and all(type(s) is int for s in seeds),
            "screen and confirmation seeds must be disjoint and unique")
    require(BASE in modes and len(finalists) == len(set(finalists)) == plan["top_k"] > 0
            and set(finalists) <= set(modes) - {BASE}, "invalid finalists")
    panels = {"screen": (modes, screen)}
    if fresh:
        finalists_and_base = [BASE, *finalists]
        panels.update(fresh=(finalists_and_base, fresh), pooled=(finalists_and_base, seeds))
    return panels


def _scores(summary, n):
    require(summary["n"] == n and len(summary["recall"]) == len(LABELS)
            and math.isfinite(summary["loss"]) and summary["loss"] >= 0,
            "invalid split size or loss")
    rates = dict(uar=mean(summary["recall"]), **{k: summary[k] for k in RATES if k != "uar"})
    require(all(0 <= v <= 1 for v in rates.values()), "invalid rate")
    return dict(rates, n=n, correct=summary["correct"], loss=summary["loss"])


def _classes(dev, run):
    matrix = dev["confusion"]
    require(len(matrix) == len(LABELS) and all(len(row) == len(LABELS) for row in matrix)
            and all(type(n) is int and n >= 0 for row in matrix for n in row),
            "invalid confusion matrix")
    items = {}
    for i, name in enumerate(LABELS):
        hits = matrix[i][i]
        support, predictions = sum(matrix[i]), sum(row[i] for row in matrix)
        items[i] = dict(run, class_id=i, emotion=name, support=support, predictions=predictions,
                        hits=hits, precision=hits/max(1, predictions), recall=hits/max(1, support),
                        f1=2*hits/max(1, support+predictions))
    rows = list(items.values())
    require(sum(r["support"] for r in rows) == dev["n"] and sum(r["hits"] for r in rows) == dev["correct"]
            and math.isclose(dev["correct"]/dev["n"], dev["accuracy"])
            and math.isclose(mean(r["f1"] for r in rows), dev["macro_f1"])
            and math.isclose(sum(r["f1"]*r["support"] for r in rows)/dev["n"], dev["weighted_f1"])
            and [r["recall"] for r in rows] == dev["recall"] and [r["f1"] for r in rows] == dev["class_f1"],
            "Dev rates and confusion disagree")
    return items


def _runs(results, panels, info):
    jobs = {(m, s): phase for phase, (modes, seeds) in panels.items() if phase != "pooled"
            for m in modes for s in seeds}
    require(set(results) == set(jobs), "incomplete or unregistered training panel")
    per_seed, classes, epochs = {}, {}, []
    for (mode, seed), phase in jobs.items():
        fit = results[mode, seed]
        history, chosen = fit["history"], fit["selected"]
        require(len(history) == info["epochs"] and chosen == max(history, key=selection)["epoch"],
                "invalid training budget or selected epoch")
        key = dict(mode=mode, seed=seed, phase=phase)
        for i, row in enumerate(history, 1):
            require(i == row["epoch"] and len(row["steps"]) == info["steps"], "epoch or step mismatch")
            values = {}
            for split, metric in (("train", "fit"), ("dev", "dev")):
                score = _scores(row[metric], info["counts"][split][1])
                values.update({split+"_"+k: v for k, v in score.items()})
            objective = mean(step["loss"] for step in row["steps"])
            gradient = max(step["grad_norm"] for step in row["steps"])
            require(math.isfinite(objective) and math.isfinite(gradient), "invalid training diagnostics")
            epochs.append(dict(key, epoch=i, selected=(i == chosen), lr=row["lr"], steps=len(row["steps"]),
                               mean_batch_objective=objective, max_gradient_norm=gradient,
                               warning=str(i) in fit["warnings"], seconds=row["seconds"],
                               reserved_bytes=row["reserved_bytes"], **values))
        selected = history[chosen-1]["dev"]
        run = dict(key, epoch=chosen)
        for i, item in _classes(selected, run).items():
            classes[mode, seed, i] = item
        scores = _scores(selected, info["counts"]["dev"][1])
        per_seed[mode, seed] = dict(run, **scores, confusion=selected["confusion"],
                                    weight_sha256=fit["best_sha256"], initial_sha256=fit["identity"]["initial"],
                                    warning_epochs=len(fit["warnings"]),
                                    drop_to_last_pp=100*(scores["weighted_f1"]-history[-1]["dev"]["weighted_f1"]))
    return per_seed, classes, epochs


def _stats(rows, fields, paired=False):
    out = {}
    for k in fields:
        values = [r[k+"_pp"] if paired else 100*r[k] for r in rows]
        prefix = k+("_pp" if paired else "_pct")
        out[prefix+"_mean"] = mean(values)
        out[prefix+"_sd"] = stdev(values) if len(values) > 1 else None
        if paired:
            out[k+"_losses"] = sum(x < 0 for x in values)
            out[k+"_wins"] = sum(x > 0 for x in values)
            out[k+"_ties"] = values.count(0)
    if paired:
        # Exact ties in summed counts can leave sub-ulp residues after division.
        out["declines"] = [k for k in fields if out[k+"_pp_mean"] < -1e-12]
    return out


def _compare(rows, panels, by_class=False):
    """Build differences once, then reuse those unrounded same-seed values in every panel."""
    fields = CLASS_RATES if by_class else RATES
    pairs, summaries, contrasts = {}, [], []
    for key, row in rows.items():
        mode, seed, *tail = key
        if mode == BASE:
            continue
        baseline = rows[(BASE, seed, *tail)]
        diff = dict(mode=mode, seed=seed, phase=row["phase"], epoch=row["epoch"], baseline_epoch=baseline["epoch"],
                    **{k+"_pp": 100*(row[k]-baseline[k]) for k in fields})
        if by_class:
            require(row["support"] == baseline["support"], "class supports differ")
            diff.update(class_id=row["class_id"], emotion=row["emotion"], delta_hits=row["hits"]-baseline["hits"])
        pairs[key] = diff
    groups = [(i,) for i in range(len(LABELS))] if by_class else [()]
    for panel, (modes, seeds) in panels.items():
        for mode in modes:
            for group in groups:
                key = dict(panel=panel, mode=mode, n_seeds=len(seeds), seeds=seeds)
                if by_class:
                    key.update(class_id=group[0], emotion=LABELS[group[0]])
                sample = [rows[(mode, s, *group)] for s in seeds]
                summary = dict(key, **_stats(sample, fields))
                if not by_class:
                    summary.update(loss_mean=mean(r["loss"] for r in sample))
                summaries.append(summary)
                if mode != BASE:
                    gaps = [pairs[(mode, s, *group)] for s in seeds]
                    contrasts.append(dict(key, **_stats(gaps, fields, paired=True)))
    return list(pairs.values()), summaries, contrasts


def collect(target, rec, checks, state, results):
    """Seal validated MELD fits. Include only preflight metadata, plan and source/asset hashes."""
    validate_hold(rec["hold"])
    plan = r31.plan_of(rec)
    finalists = list(state["finalists"])
    panels = _design(plan, finalists)
    info = rec["meld"]
    rows, classes, epochs = _runs(results, panels, info)
    pairs, summary, contrasts = _compare(rows, panels)
    class_pairs, class_summary, class_contrasts = _compare(classes, panels, by_class=True)
    tables = dict(epochs=epochs, per_seed=list(rows.values()), classes=list(classes.values()),
                  pairs=pairs, summary=summary, paired_summary=contrasts, class_pairs=class_pairs,
                  class_summary=class_summary, class_contrasts=class_contrasts)
    files = {k+".csv": _csv(v) for k, v in tables.items()}
    if "r33" in rec or "r34" in rec:
        diagnostics = r33_diagnostics.tables(None, info, results)
        files.update({k: _csv(v) for k, v in diagnostics.items()})
        files["w30_diagnostics.json"] = bundle.as_json(state["control_diagnostics"])
        experiment = r34 if "r34" in rec else r33
        files["factor_contrasts.csv"] = _csv(experiment.contrasts(plan, panels, rows, RATES))
    if "r34" in rec:
        files["weight_policy.csv"] = _csv(r34.audit_rows(plan, results))
        calibration = r34_calibration.tables(info, results)
        files.update({k: _csv(v) for k, v in calibration.items()})
    files["plan.json"] = bundle.as_json(plan)
    files["sources.json"] = bundle.as_json(rec["sources"])
    files["preflight.json"] = bundle.as_json(checks)
    counts = dict(dataset="meld", synthetic=rec["synthetic"], fits=len(rows), epochs=len(epochs),
                  updates=sum(r["steps"] for r in epochs), pairs=len(pairs))
    require(counts["fits"] == plan["fits"] and counts["updates"] == plan["updates"],
            "run or update budget differs from plan")
    files["report.json"] = bundle.as_json(dict(
        schema=next(k for k in ("r30", "r31", "r32", "r33", "r34") if k in rec) + "_meld_dev_v1",
        hold=rec["hold"], head=rec["head"], binding=rec["binding_sha256"],
        inputs=rec["supplement_inputs"], sample_counts=info["counts"], batch_size=info["batch_size"],
        counts=counts, finalists=finalists, exploratory=True, plan_sha256=sha256(files["plan.json"]).hexdigest(),
        selection=["max_dev_weighted_f1", "min_dev_cross_entropy", "earliest_epoch"],
        scoring="All seven classes. Candidate minus baseline at the same seed. No significance tests."))
    files["readme.txt"] = (
        "MELD only. Train/Dev. Test HOLD. Every comparison is exploratory.\n"
        "Each fit appears once in per_seed. Epoch train/dev loss is evaluation cross-entropy.\n"
        "mean_batch_objective averages training steps equally. Gradient norm is measured before clipping.\n"
        "Per-seed and epoch rates are fractions. Confusion rows are true classes, columns predicted.\n"
        "Class IDs in classes.csv are in matrix order. Precision/recall use zero for a zero denominator.\n"
        "Screen covers all arms. Fresh uses only the additional seeds and the same Dev set.\n"
        "Pooled reuses each screen and fresh seed once for finalists and baseline. Do not pool panels.\n"
        "Means and sample SD across seeds (blank SD for one). pct = percent, pp = percentage points.\n"
        "Differences use unrounded candidate minus baseline. Declines ignore roundoff within 1e-12 pp.\n"
        "drop_to_last_pp is selected minus final Dev weighted F1 within one fit.\n"
        "Model states, private inputs, individual predictions and full receipts remain on the host.\n"
    ).encode()
    if "r31" in rec:
        files["readme.txt"] += (
            "R31 baseline = R30 lr_low retrained per seed. All other settings inherit lr_low.\n"
            "W15/W30 weight both main training CEs using Train counts only. "
            "M25/M50 interpolate product and scaled sum only for visible pairs.\n"
        ).encode()
    if "r32" in rec:
        files["readme.txt"] += (
            "R32 baseline = R31 W30 retrained per seed. No change to ordinary Dev CE.\n"
            "Main loss weights use Train counts to the power minus beta. delay means unweighted initial epochs.\n"
            "late_beta begins at E9. mix is the additive fraction for visible TA and TV interactions.\n"
        ).encode()
    if "r33" in rec:
        files["readme.txt"] += (
            "R33 fits W30 first for all seeds. R32 checkpoints, when available, are replayed before training.\n"
            "neutral_aux scales a grouped CE per view: neutral versus logsumexp of the other six logits.\n"
            "balance=1 uses inverse Train binary counts. Dev loss remains ordinary seven-class CE.\n"
            "v_single, v_none and v_both scale the whole post-tanh change for the latest same-speaker pair\n"
            "with one, neither or both visual features available. Unchanged inference factor 0.5.\n"
            "Screen order: highest mean selected W-F1, lowest mean selected CE, then name. Admit each\n"
            "ranked candidate with any missing single-factor parents if they fit in the remaining slots.\n"
            "factor_contrasts.csv: interaction = joint - neutral only - visibility only + W30.\n"
            "Differences are paired means in percentage points within each panel, after Dev selection.\n"
            + r33_diagnostics.NOTES
        ).encode()
    if "r34" in rec:
        files["readme.txt"] += (
            "R34 fits W30 first. Available R33 W30 weights are replayed on Dev before training.\n"
            "Screen: mean selected W-F1 descending, mean ordinary CE ascending, name. Keep a combination\n"
            "with both single interventions if they fit in the remaining slots. Evaluate all on full Dev.\n"
            "factor_contrasts.csv uses paired pp. Interaction = joint - single A - single B + W30.\n"
            "weight_policy.csv reports the exact recipe and compares each EMA training trajectory to\n"
            "its non-EMA counterpart (steps include batch hashes, RNG, objective and gradient norm).\n"
            "EMA copies update 1, then uses decay per optimizer step. EMA arms evaluate only the shadow\n"
            "on Train and Dev, and checkpoint it for deployment. Other arms evaluate live parameters.\n"
            "L: smoothed main CE weighted by true-class frequency to power -0.30. C: KL to uniform.\n"
            "D: classifier dropout. W: AdamW decay. Heads 0/1/2/3/4: original, GELU, SiLU, residual,\n"
            "non-affine layer norm. Both views use the same loss. No auxiliary head at deployment.\n"
            + r33_diagnostics.NOTES + r34_calibration.NOTES
        ).encode()
    return bundle.seal(target, files)
