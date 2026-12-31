"""R42 fixed outer endpoint and matched MELD comparisons on Dev only."""
from collections import defaultdict
from fractions import Fraction
from math import isfinite
from statistics import mean, stdev

import numpy as np

from scripts.runtime.multidag_cl_r37 import analysis as prior

S, M, A, N = "no_prototype", "np_adjacent_matched", "np_adjacent", "np_no_change"
PAIRS = {"iemocap": ((S, M),), "meld": ((S, M), (M, A), (S, N))}
LABELS = {"iemocap": ("hap", "sad", "neu", "ang", "exc", "fru"),
          "meld": ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")}
BOOT_SEED = 37001
REPS = 20000
WF, ACC, MACRO, UAR = prior.METRICS


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _intervals(ds, runs, truth, starts, seeds, reps):
    """Common replacement draws of whole dialogues and paired seeds, conditioned on fixed models."""
    pairs = PAIRS[ds]
    size = len(LABELS[ds])
    targets = np.eye(size)[truth]
    models = sorted({m for pair in pairs for m in pair})
    columns = [targets]
    for mode in models:
        for seed in seeds:
            predicted = np.eye(size)[runs[mode, seed]]
            columns.extend([predicted, targets * predicted])
    # One row per dialogue. Recompute each sampled seed's corpus W-F1 before averaging.
    counts = np.add.reduceat(np.concatenate(columns, axis=1), starts, axis=0)
    rng = np.random.default_rng(BOOT_SEED)
    nd, ns = len(starts), len(seeds)
    draws = rng.integers(nd, size=(reps, nd))
    sampled = rng.integers(ns, size=(reps, ns))
    differences = {pair: np.empty(reps) for pair in pairs}
    for i in range(0, reps, 512):
        block = slice(i, i + 512)
        n = len(draws[block])
        ids = draws[block] + nd * np.arange(n)[:, None]
        weights = np.bincount(ids.ravel(), minlength=n*nd).reshape(n, nd)
        total = np.einsum("bd,dk->bk", weights.astype(float), counts)
        support = total[:, None, None, :size]
        parts = total[:, size:].reshape(n, len(models), ns, 2, size)
        f1 = 2 * parts[..., 1, :] / np.maximum(1, support + parts[..., 0, :])
        wf1 = 100 * (f1 * support).sum(axis=-1) / support.sum(axis=-1)
        for left, right in pairs:
            delta = wf1[:, models.index(left)] - wf1[:, models.index(right)]
            differences[left, right][block] = np.take_along_axis(delta, sampled[block], axis=1).mean(axis=1)
    return {pair: np.percentile(values, [2.5, 97.5]).tolist() for pair, values in differences.items()}


def _layout(ds, rows, tiny):
    truth, starts, masks, previous, shift = prior._layout(ds, rows, tiny)
    last, refs, vis = {}, defaultdict(list), []
    for i, row in enumerate(rows):
        t = row["turn"]
        if t == 0:
            last.clear()
        source = last.get(row["speaker_id"])
        refs[S].append(source)
        refs[M].append(t - 1 if source is not None else None)
        refs[A].append(t - 1 if t else None)
        refs[N].append(None)
        last[row["speaker_id"]] = t
        vis.append(bool(row["visible_V"]))
    gap = np.array([r["turn"] - s if s is not None else 0 for r, s in zip(rows, refs[S])])
    eligible = gap > 0
    idx = np.arange(len(rows))
    visual = np.asarray(vis)
    s_vis = eligible & visual & visual[idx-gap]
    m_vis = eligible & visual & np.roll(visual, 1)
    diff = gap > 1
    partitions = {
        ("all", "all"): np.ones(len(rows), dtype=bool),
        ("opening", "all"): masks["opening", "first", "all"],
        ("first_later", "all"): masks["first_later", "first", "all"],
        ("eligible", "all"): eligible,
        ("prev_same", "all"): gap == 1,
        ("history_prev_other", "all"): diff,
        ("gap_2", "all"): gap == 2,
        ("gap_3", "all"): gap == 3,
        ("gap_4_plus", "all"): gap >= 4,
        ("history_prev_other", "both"): diff & s_vis & m_vis,
        ("history_prev_other", "S_only"): diff & s_vis & ~m_vis,
        ("history_prev_other", "M_only"): diff & ~s_vis & m_vis,
        ("history_prev_other", "neither"): diff & ~s_vis & ~m_vis,
    }
    if not tiny:
        expected = ((980, 940, 960, 310, 630, 630, 0, 0, 0) if ds == "iemocap"
                    else (1109, 766, 995, 212, 554, 450, 22, 32, 50))
        actual = (len(rows), eligible.sum(), len(rows)-len(starts), (gap == 1).sum(), diff.sum(),
                  *(mask.sum() for (_, v), mask in partitions.items() if v != "all"))
        _check(actual == expected, f"{ds} reference or visual coverage changed: {actual}")
    return truth, starts, refs, partitions, previous, shift


def _endpoint(ds, mode, rows, history, truth, refs, tiny):
    logs = sorted(history, key=lambda r: r["epoch"])
    budget = 30 if ds == "iemocap" else 20
    _check((tiny or len(logs) == budget) and [r["epoch"] for r in logs] == list(range(1, len(logs)+1)),
           "incomplete or duplicate epoch ledger")
    _check(all(r["is_selected"] in (0, 1) for r in logs) and sum(r["is_selected"] for r in logs) == 1,
           "expected one selected epoch")
    selected = next(r for r in logs if r["is_selected"])
    outer = ds == "iemocap"
    fields = (*prior.METRICS, "dev_ce")
    if outer:
        _check(selected is logs[-1] and all(r.get(k) in (None, "") for r in logs[:-1] for k in fields),
               "IEMOCAP outer use before fixed last epoch")
    for r in ([selected] if outer else logs):
        _check(all(r.get(k) is not None and isfinite(r[k]) for k in fields) and r["dev_ce"] >= 0
               and all(0 <= r[k] <= 100 for k in prior.METRICS), "missing or invalid Dev scores")
    if not outer:
        best = max(logs, key=lambda r: (r[WF], -r["dev_ce"], -r["epoch"]))
        _check(selected is best, "MELD selection rule drift")
    _check(all(r["epoch"] == selected["epoch"] and r["reference_turn"] == ref
               and r["eligible"] == int(ref is not None) for r, ref in zip(rows, refs[mode])),
           "incorrect epoch or reference")
    classes = len(LABELS[ds])
    pred = np.asarray([r["pred_id"] for r in rows])
    _check(np.isin(pred, np.arange(classes)).all(), "invalid prediction")
    pred = pred.astype(np.int64)
    hits = pred == truth
    _check(all(r["correct"] == int(hit) for r, hit in zip(rows, hits))
           and selected["n"] == len(rows) and selected["correct"] == hits.sum(), "inconsistent Dev hits")
    support = np.bincount(truth, minlength=classes).tolist()
    counts = np.bincount(pred, minlength=classes).tolist()
    tp = np.bincount(truth[hits], minlength=classes).tolist()
    # Compare exact fractions on the selected predictions so floating residue cannot turn ties into wins.
    f1 = [Fraction(200*t, max(1, n+p)) for t, n, p in zip(tp, support, counts)]
    recall = [Fraction(100*t, max(1, n)) for t, n in zip(tp, support)]
    scores = {WF: sum(f*n for f, n in zip(f1, support))/len(rows), ACC: Fraction(100*sum(tp), len(rows)),
              MACRO: mean(f1), UAR: mean(recall)}
    _check(all(abs(float(v)-selected[k]) < 1e-8 for k, v in scores.items()), "Dev metrics disagree with predictions")
    if outer:
        rules = {"fixed_last": scores}
    else:
        rules = {"selected": scores, "last": {k: logs[-1][k] for k in prior.METRICS}}
        if len(logs) >= 5:
            rules["late5"] = {k: mean(r[k] for r in logs[-5:]) for k in prior.METRICS}
    return pred, rules, f1, selected


def _stats(values):
    data = list(values)
    leave = [mean(data[:i]+data[i+1:]) for i in range(len(data))]
    return dict(mean_pp=mean(data), sd_pp=stdev(data), positive=sum(v > 0 for v in data),
                ties=data.count(0), negative=sum(v < 0 for v in data),
                loo_min_pp=min(leave), loo_max_pp=max(leave))


def _paired(out, meta, seeds, scores, f1, support, ci, reps):
    left, right = meta["left"], meta["right"]
    empty = {k: "" for k in _stats([0, 0])}
    for rule in scores[left, seeds[0]]:
        for metric in prior.METRICS:
            row = dict(meta, metric=metric, selection=rule, n_pairs=len(seeds), bootstrap_reps="",
                       bootstrap_seed="", joint_lo="", joint_hi="", conditional_on="")
            values = {}
            for seed in seeds:
                a, b = (scores[m, seed][rule][metric] for m in (left, right))
                values[seed] = float(a-b)
            for seed, delta in values.items():
                out["paired.csv"].append(dict(row, **empty, seed=seed, delta_pp=delta,
                    left_pct=float(scores[left, seed][rule][metric]), right_pct=float(scores[right, seed][rule][metric]),
                    loo_mean_pp=mean(v for s, v in values.items() if s != seed)))
            if metric == WF and rule in ("fixed_last", "selected"):
                row.update(bootstrap_reps=reps, bootstrap_seed=BOOT_SEED, joint_lo=ci[0], joint_hi=ci[1],
                           conditional_on="fixed checkpoints, paired dialogue and seed draws")
            out["paired.csv"].append(dict(row, **_stats(values.values()), seed="", delta_pp="", loo_mean_pp="",
                left_pct=mean(float(scores[left, s][rule][metric]) for s in seeds),
                right_pct=mean(float(scores[right, s][rule][metric]) for s in seeds)))
    for k, emotion in enumerate(LABELS[meta["dataset"]]):
        row = dict(meta, class_id=k, emotion=emotion, support=support[k], n_pairs=len(seeds),
                   selection="fixed_last" if meta["dataset"] == "iemocap" else "selected")
        diff = [f1[left, s][k]-f1[right, s][k] for s in seeds]
        values = [float(v*support[k]/sum(support)) for v in diff]
        for seed, gap, contribution in zip(seeds, diff, values):
            out["class_contributions.csv"].append(dict(row, **empty, seed=seed, f1_delta_pp=float(gap),
                                                        contribution_pp=contribution))
        out["class_contributions.csv"].append(dict(row, **_stats(values), seed="", f1_delta_pp=float(mean(diff)),
                                                    contribution_pp=mean(values)))


def _strata(out, meta, seed, runs, truth, partitions, previous, shift):
    a, b = runs[S, seed], runs[M, seed]
    hit_a, hit_b = a == truth, b == truth
    both_wrong = ~hit_a & ~hit_b
    events = np.column_stack((hit_a & ~hit_b, ~hit_a & hit_b, hit_a & hit_b, both_wrong, a != b,
                              both_wrong & (a != b), shift & (a == previous), shift & (b == previous),
                              shift & ~hit_a, shift & ~hit_b))
    for (group, visual), mask in partitions.items():
        win, loss, both, wrong, diff, wrong_diff, rev_a, rev_b, err_a, err_b = events[mask].sum(axis=0).tolist()
        out["strata.csv"].append(dict(
            meta, seed=seed, turn_group=group, label_change="all", common_visibility=visual, n=int(mask.sum()),
            left_only_correct=win, right_only_correct=loss, both_correct=both, both_wrong=wrong,
            predictions_differ=diff, both_wrong_different=wrong_diff, both_wrong_same=wrong-wrong_diff,
            net_correct=win-loss, left_reversion_errors=rev_a, right_reversion_errors=rev_b,
            shift_errors_left=err_a, shift_errors_right=err_b))


def tables(predictions, epochs, *, tiny=False):
    """Validate paired panels. The outer cohort has only its fixed last-epoch endpoint."""
    out = {k+".csv": [] for k in ("paired", "strata", "class_contributions", "best_single")}
    records, logs = defaultdict(list), defaultdict(list)
    for source, grouped in ((predictions, records), (epochs, logs)):
        for row in source:
            ds = row["dataset"]
            _check(ds in PAIRS and row["split"].lower() == "dev", "expected Dev rows")
            grouped[ds, row["mode"], row["seed"]].append(row)
    _check(records and records.keys() == logs.keys(), "missing predictions or epochs")
    for ds in sorted({k[0] for k in records}):
        pairs = PAIRS[ds]
        modes = sorted({m for pair in pairs for m in pair})
        seeds = tuple(sorted({s for d, _, s in records if d == ds}))
        _check((len(seeds) >= 2 if tiny else seeds == prior.SEEDS)
               and {(m, s) for d, m, s in records if d == ds} == {(m, s) for m in modes for s in seeds},
               "incomplete paired panel or unexpected mode")
        order = ("dialogue_id", "utterance_id", "turn", "speaker_id", "true_id", "visible_A", "visible_V", "visible_T")
        runs, scores, class_f1, selected = {}, {}, {}, {}
        for mode in modes:
            for seed in seeds:
                key = (ds, mode, seed)
                rows = sorted(records[key], key=lambda r: (str(r["dialogue_id"]), r["turn"]))
                ids = [tuple(r[k] for k in order) for r in rows]
                if not runs:
                    expected = ids
                    truth, starts, refs, partitions, previous, shift = _layout(ds, rows, tiny)
                _check(ids == expected, "paired Dev identities, labels or visibility differ")
                _check(len(logs[key]) == len(logs[ds, modes[0], seeds[0]]), "unmatched epoch budgets")
                k = (mode, seed)
                runs[k], scores[k], class_f1[k], selected[k] = _endpoint(ds, mode, rows, logs[key], truth, refs, tiny)
            best = max((selected[mode, seed] for seed in seeds), key=lambda r: r[WF])
            out["best_single.csv"].append({k: best[k] for k in (
                "dataset", "split", "mode", "seed", "epoch", "n", "correct", "dev_ce", *prior.METRICS)})
        reps = 64 if tiny else REPS
        ci = _intervals(ds, runs, truth, starts, seeds, reps)
        support = np.bincount(truth, minlength=len(LABELS[ds])).tolist()
        for left, right in pairs:
            meta = dict(dataset=ds, split="Dev", left=left, right=right)
            _paired(out, meta, seeds, scores, class_f1, support, ci[left, right], reps)
            if (left, right) == (S, M):
                for seed in seeds:
                    _strata(out, meta, seed, runs, truth, partitions, previous, shift)
    group = ("dataset", "split", "left", "right", "turn_group", "label_change", "common_visibility")
    out["strata_summary.csv"] = list(prior._summaries(out["strata.csv"], group))
    return out
