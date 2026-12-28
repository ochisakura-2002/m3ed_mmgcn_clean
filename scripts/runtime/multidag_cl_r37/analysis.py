"""R37 paired Dev analysis. All labels here are used only after checkpoint selection."""
from collections import defaultdict
from math import isfinite
from statistics import mean, stdev

import numpy as np

SEEDS = (42, 100, 2024, 2026, 3407)
METRICS = ("weighted_f1_pct", "accuracy_pct", "macro_f1_pct", "uar_pct")
C = {"iemocap": 6, "meld": 7}
NP = "no_prototype"
PRIOR = (NP, "shared")  # The joint interval for this comparison is already in S18.
NEW = (
    (NP, "np_adjacent"), (NP, "np_adjacent_matched"), ("np_adjacent_matched", "np_adjacent"),
    (NP, "np_no_change"), (NP, "np_no_tracks"), (NP, "np_last_hop"), (NP, "np_no_balance"),
    ("np_no_balance", "np_no_tracks"), ("np_last_hop", "np_no_tracks"),
)
# Acceptance checks from R37 schedules 01 and 07. Never use these values to produce an estimate.
HISTORICAL = {
    "iemocap": {
        ("no_balance", "no_tracks"): 0.49644310613093123, (NP, "multidag_matched"): 1.2944003468757217,
        (NP, "track_matched"): 0.24960828484076672, ("shared", "last_hop"): -0.10897234385541879,
        ("last_hop", "no_tracks"): 0.6140857080829079,
    },
    "meld": {
        ("no_balance", "no_tracks"): 0.46521256758539664, (NP, "multidag_matched"): -0.49830118184056715,
        (NP, "track_matched"): 0.12701798120007055,
    },
}
DESIGN = {
    "iemocap": {NP: (9, 709, 72.13741352005592), "shared": (9, 708, 72.09674140609181)},
    "meld": {NP: (17, 639, 55.053096242931886), "shared": (16, 644, 55.78228533067113)},
}
GROUPS = ("opening", "first_later", "prev_same", "history_prev_other")
REPS = 20000
BOOT_SEED = {"iemocap": 37001, "meld": 37002}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _div(num, den):
    return 100 * num / den if den else ""


def _layout(ds, rows, tiny):
    """Identify both references independently of label change and model-specific eligibility."""
    keys = [(r["dialogue_id"], r["utterance_id"]) for r in rows]
    _check(len(set(keys)) == len(rows), "duplicate Dev key")
    starts, groups, last, source = [], [], {}, []
    truth = np.array([r["true_id"] for r in rows], dtype=np.int64)
    _check(((truth >= 0) & (truth < C[ds])).all(), "invalid Dev labels")
    for i, r in enumerate(rows):
        if i == 0 or keys[i][0] != keys[i-1][0]:
            starts.append(i)
            last.clear()
        _check(r["turn"] == i - starts[-1], "non-contiguous Dev turns")
        prev = last.get(r["speaker_id"], -1)
        source.append(prev)
        groups.append("opening" if not r["turn"] else "first_later" if prev == -1
                      else "prev_same" if prev == i-1 else "history_prev_other")
        last[r["speaker_id"]] = i
    source = np.array(source)
    eligible = source >= 0
    previous = np.where(eligible, truth[source], -1)
    same = eligible & (truth == previous)
    shift = eligible & ~same
    visible = np.array([[r["visible_"+k] for k in "AVT"] for r in rows])
    _check(np.isin(visible, (0, 1)).all(), "invalid Dev visibility")
    visible = visible.astype(bool)
    s_ok = eligible[:, None] & visible & visible[source]
    m_ok = eligible[:, None] & visible & np.roll(visible, 1, axis=0)
    if not tiny:
        counts = tuple(groups.count(k) for k in GROUPS) + (int(same.sum()), int(shift.sum()))
        expected = (20, 20, 310, 630, 667, 273) if ds == "iemocap" else (114, 229, 212, 554, 339, 427)
        _check(counts == expected, "Dev group or label-transition population drift")
        margins = (s_ok[:, 1].sum(), m_ok[:, 1].sum())
        _check(margins == ((940, 940) if ds == "iemocap" else (660, 670)), "reference visibility drift")

    # A/V/T intersections require the current turn AND both references.
    unrestricted = np.ones(len(rows), dtype=bool)
    masks = {("all", "all", "all"): unrestricted, ("all", "first", "all"): ~eligible}
    group = np.array(groups)
    for name in GROUPS[:2]:
        masks[name, "first", "all"] = group == name
    for channels in ("all", "A", "V", "T", "AV", "AT", "VT", "AVT"):
        joint = eligible.copy()
        if channels != "all":
            for k in channels:
                j = "AVT".index(k)
                joint &= s_ok[:, j] & m_ok[:, j]
        for name in ("eligible", *GROUPS[2:]):
            part = joint if name == "eligible" else joint & (group == name)
            for change, which in (("all", unrestricted), ("same", same), ("shift", shift)):
                masks[name, change, channels] = part & which
    return truth, starts, masks, previous, shift


def _intervals(ds, runs, pairs, truth, starts, seeds, reps):
    """Resample intact dialogues and paired seeds, with common draws for every contrast.

    Aggregate sufficient counts first. One W-F1 is computed for each sampled
    seed on its resampled corpus, not by pooling runs or averaging dialogue F1s.
    """
    if not pairs:
        return {}
    models = sorted({model for pair in pairs for model in pair})
    classes, dialogues = C[ds], len(starts)
    eye = np.eye(classes)
    targets = eye[truth]
    columns = [targets]
    for model in models:
        for seed in seeds:
            predicted = eye[runs[model, seed]]
            columns.extend([predicted, targets * predicted])
    counts = np.add.reduceat(np.concatenate(columns, axis=1), starts, axis=0)
    rng = np.random.default_rng(BOOT_SEED[ds])
    draw = rng.integers(dialogues, size=(reps, dialogues))
    sample = rng.integers(len(seeds), size=(reps, len(seeds)))
    delta = {pair: np.empty(reps) for pair in pairs}
    for i in range(0, reps, 512):
        idx = slice(i, i + 512)
        n = len(draw[idx])
        offset = dialogues * np.arange(n)[:, None]
        weights = np.bincount((draw[idx] + offset).ravel(), minlength=n*dialogues).reshape(n, dialogues)
        total = np.einsum("bd,dk->bk", weights.astype(float), counts)
        support = total[:, None, None, :classes]
        parts = total[:, classes:].reshape(n, len(models), len(seeds), 2, classes)
        f1 = 2 * parts[..., 1, :] / np.maximum(1, support + parts[..., 0, :])
        wf1 = 100 * (f1 * support).sum(axis=-1) / support.sum(axis=-1)
        for left, right in pairs:
            diff = wf1[:, models.index(left)] - wf1[:, models.index(right)]
            delta[left, right][idx] = np.take_along_axis(diff, sample[idx], axis=1).mean(axis=1)
    return {pair: np.percentile(values, [2.5, 97.5]).tolist() for pair, values in delta.items()}


def _run(ds, key, rows, history, truth, tiny):
    history.sort(key=lambda r: r["epoch"])
    budget = 30 if ds == "iemocap" else 20
    epochs = [r["epoch"] for r in history]
    complete = len(history) > 1 and epochs == list(range(1, len(history)+1)) and (tiny or len(history) == budget)
    recovered = tiny or (ds == "iemocap" and key[0] == "last_hop")
    _check(history and len(set(epochs)) == len(epochs) and min(epochs) >= 1 and max(epochs) <= budget,
           "repeated or invalid Dev epoch")
    _check(complete or recovered, "incorrect epoch budget")
    chosen = [r for r in history if r["is_selected"]]
    _check(len(chosen) == 1 and all(r["epoch"] == chosen[0]["epoch"] for r in rows),
           "inconsistent selected epoch")
    selected = chosen[0]
    def available(row, field):
        return row.get(field) not in (None, "") and isfinite(row[field])

    _check(all(available(selected, m) for m in (*METRICS, "dev_ce")), "missing selected Dev score")
    if complete and all(available(r, "weighted_f1_pct") and available(r, "dev_ce") for r in history):
        _check(selected == max(history, key=lambda r: (r["weighted_f1_pct"], -r["dev_ce"], -r["epoch"])),
               "Dev selection rule changed")
    else:
        _check(recovered, "missing Dev selection history")
    pred = np.array([r["pred_id"] for r in rows], dtype=np.int64)
    _check(((pred >= 0) & (pred < C[ds])).all(), "invalid predicted class")
    hits = pred == truth
    _check(all(r["correct"] == int(hit) for r, hit in zip(rows, hits))
           and selected["n"] == len(rows) and selected["correct"] == hits.sum(), "Dev hits mismatch")
    tp = np.bincount(truth[hits], minlength=C[ds])
    support = np.bincount(truth, minlength=C[ds])
    f1 = 2 * tp / np.maximum(1, support + np.bincount(pred, minlength=C[ds]))
    wf1 = float(100 * np.dot(f1, support) / len(truth))
    _check(abs(wf1 - selected["weighted_f1_pct"]) < 1e-8, "selected W-F1 disagrees with predictions")
    mode, seed = key
    if not tiny and seed == 2026 and mode in DESIGN[ds]:
        e, correct, target = DESIGN[ds][mode]
        _check((selected["epoch"], int(hits.sum())) == (e, correct) and abs(wf1-target) < 1e-8,
               "2026 design checkpoint drift")
    # A recovered selected-only endpoint never becomes "last" or "late5".
    rules = {"selected": selected}
    if complete:
        rules["last"] = {m: history[-1][m] for m in METRICS if available(history[-1], m)}
        if len(history) >= 5:
            rules["late5"] = {m: mean(float(r[m]) for r in history[-5:]) for m in METRICS
                              if all(available(r, m) for r in history[-5:])}
    return pred, rules


def _pair_scores(out, ds, pair, seeds, scores, ci, reps, tiny):
    left, right = pair
    meta = dict(dataset=ds, split="Dev", left=left, right=right)
    protocol = ("R37_S18" if pair == PRIOR else "paired_dialogue_seed" if ci else "incomplete")
    out["paired_protocol.csv"].append(dict(
        **meta, n_pairs=len(seeds), seeds=" ".join(map(str, seeds)), interval_source=protocol,
        bootstrap_seed=BOOT_SEED[ds] if ci else "", bootstrap_reps=reps if ci else "",
        metric="weighted_f1_pct", selection="selected", conditional_on="fixed Dev checkpoints",
        resampling="same intact dialogue and seed draws on both sides with replacement" if ci else "",
        aggregation="W-F1 per sampled seed, mean of differences across sampled seeds" if ci else "",
        quantiles="2.5 and 97.5 percent, linear" if ci else ""))
    for rule in ("selected", "late5", "last"):
        for metric in METRICS:
            field = dict(meta, metric=metric, selection=rule)
            values = {s: float(scores[left, s][rule][metric] - scores[right, s][rule][metric])
                      for s in seeds if all(metric in scores[m, s].get(rule, {}) for m in pair)}
            if not values:
                continue
            main = rule == "selected" and metric == "weighted_f1_pct"
            if main and not tiny and pair in HISTORICAL[ds] and seeds == SEEDS:
                _check(abs(mean(values.values()) - HISTORICAL[ds][pair]) < 1e-8,
                       f"historical W-F1 contrast changed: {ds} {left} - {right}")
            rows = out["paired.csv"]
            for seed, gap in values.items():
                rows.append(dict(field, seed=seed, n_pairs=len(values), delta_pp=gap, mean_pp="", sd_pp="",
                                 positive="", ties="", negative="", bootstrap_reps="", joint_lo="", joint_hi=""))
            for exclude in (False, True):
                diffs = [gap for s, gap in values.items() if not exclude or s != 2026]
                if not diffs or (exclude and 2026 not in values):
                    continue
                bounds = ci if main and not exclude else None
                rows.append(dict(field, selection=rule + ("_without_2026" if exclude else ""),
                                 seed="", n_pairs=len(diffs), delta_pp="", mean_pp=mean(diffs),
                                 sd_pp=stdev(diffs) if len(diffs) > 1 else "",
                                 positive=sum(v > 0 for v in diffs), ties=diffs.count(0),
                                 negative=sum(v < 0 for v in diffs), bootstrap_reps=reps if bounds else "",
                                 joint_lo=bounds[0] if bounds else "", joint_hi=bounds[1] if bounds else ""))


def _strata(out, ds, pair, seed, runs, layout):
    truth, _, masks, previous, shift = layout
    left, right = pair
    a, b = runs[left, seed], runs[right, seed]
    hit_a, hit_b = a == truth, b == truth
    events = np.column_stack((hit_a & ~hit_b, ~hit_a & hit_b, hit_a & hit_b, ~hit_a & ~hit_b,
                              shift & (a == previous), shift & (b == previous),
                              shift & ~hit_a, shift & ~hit_b, shift))
    meta = dict(dataset=ds, split="Dev", left=left, right=right, seed=seed)
    history_n = int(masks["eligible", "all", "all"].sum())
    weights = [int(masks["eligible", kind, "all"].sum()) for kind in ("same", "shift")]
    cells = {}
    for (group, change, visibility), mask in masks.items():
        key = dict(meta, turn_group=group, label_change=change, common_visibility=visibility)
        win, loss, both, neither, rev_a, rev_b, err_a, err_b, shift_n = events[mask].sum(axis=0).tolist()
        n = win + loss + both + neither
        if (pair == PRIOR and seed == 2026 and ds == "iemocap" and group == change == visibility == "all"
                and n == 980):
            _check((both, win, loss) == (703, 6, 5), "IEMOCAP design paired outcomes changed")
        out["strata.csv"].append(dict(
            key, n=n, left_only_correct=win, right_only_correct=loss, both_correct=both, both_wrong=neither,
            net_correct=win-loss, left_reversion_errors=rev_a, right_reversion_errors=rev_b,
            shift_errors_left=err_a, shift_errors_right=err_b))
        out["strata_rates.csv"].append(dict(
            key, n=n, shift_n=shift_n, left_correct=win+both, right_correct=loss+both,
            left_accuracy_pct=_div(win+both, n), right_accuracy_pct=_div(loss+both, n),
            accuracy_gap_pp=_div(win-loss, n), left_reversion_per_shift_pct=_div(rev_a, shift_n),
            right_reversion_per_shift_pct=_div(rev_b, shift_n),
            left_reversion_per_shift_error_pct=_div(rev_a, err_a),
            right_reversion_per_shift_error_pct=_div(rev_b, err_b)))
        if group in GROUPS[2:] and change in ("same", "shift"):
            cells.setdefault((group, visibility), {})[change] = (n, loss+neither, win+neither)

    # Fixed full-population weights are common to both turn groups and both models.
    for (group, visibility), cells_by_shift in cells.items():
        parts = [cells_by_shift[k] for k in ("same", "shift")]
        left_error = right_error = difference = ""
        if history_n and all(part[0] or not w for part, w in zip(parts, weights)):
            left_error, right_error = [
                100 * sum(w * part[j]/part[0] for part, w in zip(parts, weights) if w) / history_n
                for j in (1, 2)]
            difference = left_error - right_error
        out["standardized.csv"].append(dict(
            meta, turn_group=group, common_visibility=visibility, same_n=parts[0][0], shift_n=parts[1][0],
            pooled_same_n=weights[0], pooled_shift_n=weights[1],
            left_error_pct=left_error, right_error_pct=right_error, error_gap_pp=difference))


def _summaries(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    for key, group in grouped.items():
        record = dict(zip(keys, key))
        record["n_pairs"] = len(group)
        for name in group[0]:
            if name in keys or name == "seed":
                continue
            values = [r[name] for r in group if r[name] != ""]
            if name in ("n", "same_n", "shift_n", "pooled_same_n", "pooled_shift_n"):
                _check(len(set(values)) == 1, "different Dev denominators across paired seeds")
                record[name] = values[0]
            else:
                record[name+"_n"] = len(values)
                record[name+"_mean"] = mean(values) if values else ""
                record[name+"_sd"] = stdev(values) if len(values) > 1 else ""
        yield record


def tables(predictions, epochs, *, tiny=False):
    """Return paired results keyed by filename, including explicit empty tables if no pair is available."""
    out = {k+".csv": [] for k in ("paired", "paired_protocol", "strata", "strata_rates", "standardized")}
    grouped, logs = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for row in predictions:
        ds = row["dataset"]
        _check(ds in C and row["split"].lower() == "dev" and row["seed"] in SEEDS, "expected paired Dev rows")
        grouped[ds][row["mode"], row["seed"]].append(row)
    for row in epochs:
        _check(row["split"].lower() == "dev" and row["dataset"] in C and row["seed"] in SEEDS,
               "expected paired Dev epochs")
        logs[row["dataset"], row["mode"], row["seed"]].append(row)

    for ds, records in sorted(grouped.items()):
        records = {k: rows for k, rows in records.items() if (ds, k[0], k[1]) in logs}
        candidates = [*HISTORICAL[ds], PRIOR, *NEW]
        pairs = {pair: tuple(s for s in SEEDS if all((m, s) in records for m in pair)) for pair in candidates}
        keys = sorted({(m, s) for pair, seeds in pairs.items() for s in seeds for m in pair})
        if not keys:
            continue
        runs, scores = {}, {}
        identity = ("dialogue_id", "utterance_id", "turn", "speaker_id", "true_id", "visible_A", "visible_V",
                    "visible_T")
        for key in keys:
            rows = sorted(records[key], key=lambda r: (str(r["dialogue_id"]), r["turn"]))
            ids = [tuple(r[k] for k in identity) for r in rows]
            if not runs:
                expected = ids
                layout = _layout(ds, rows, tiny)
            _check(ids == expected, "paired Dev identities, labels or masks differ")
            runs[key], scores[key] = _run(ds, key, rows, logs[ds, key[0], key[1]], layout[0], tiny)

        reps = 64 if tiny else REPS
        block = tuple(sorted({seed for _, seed in keys})) if tiny else SEEDS
        compute = [pair for pair, seeds in pairs.items() if pair != PRIOR and seeds == block]
        intervals = _intervals(ds, runs, compute, layout[0], layout[1], block, reps)
        for pair, seeds in pairs.items():
            if not seeds:
                continue
            _pair_scores(out, ds, pair, seeds, scores, intervals.get(pair), reps, tiny)
            for seed in seeds:
                _strata(out, ds, pair, seed, runs, layout)

    fields = ("dataset", "split", "left", "right", "turn_group", "common_visibility")
    joined = [{**counts, **rates} for counts, rates in zip(out["strata.csv"], out["strata_rates.csv"])]
    out["strata_summary.csv"] = list(_summaries(joined, (*fields, "label_change")))
    out["standardized_summary.csv"] = list(_summaries(out["standardized.csv"], fields))
    return out
