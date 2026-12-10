"""Plot-ready OOF discrimination and paired fixed-weight diagnostic analysis."""

from collections import Counter, defaultdict
import csv
from itertools import combinations
import json

import numpy as np
from scipy.stats import rankdata

from scripts.runtime.multidag_cl_protocol_b.protocol import CLASS_ORDER, SESSIONS, VIEWS
from scripts.runtime.multidag_cl_ta_v0.formal import write_json_atomic

METRICS = ("accuracy", "weighted_f1", "macro_f1", "uar")
SCORE_COLUMNS = tuple("logit_" + key for key in CLASS_ORDER)
LOW_SUPPORT = 20
FOCUS = {(0, 4), (3, 5), (2, 5)}


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"cannot export an empty table: {path.name}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                          if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()} for row in rows)


def classification(confusion):
    support, predicted = confusion.sum(-1), confusion.sum(-2)
    tp = confusion.diagonal(axis1=-2, axis2=-1)
    n = support.sum(-1)
    f1 = np.divide(2.0 * tp, support + predicted, out=np.zeros_like(tp, dtype=float),
                   where=support + predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=support > 0)
    return dict(zip(METRICS, (tp.sum(-1) / n, (f1 * support).sum(-1) / n,
                              f1.mean(-1), recall.mean(-1))))


def arrays(rows):
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    logits = np.asarray([r["logits"] for r in rows], dtype=np.float64)
    if logits.shape != (len(rows), 6) or not np.isfinite(logits).all() or np.any((gold < 0) | (gold >= 6)):
        raise ValueError("invalid six-class evaluation rows")
    return gold, logits


def confusion_for(gold, predicted):
    return np.bincount(6 * gold + predicted, minlength=36).reshape(6, 6)


def summary(rows):
    gold, logits = arrays(rows)
    predicted = logits.argmax(1)
    conf = confusion_for(gold, predicted)
    nll = np.logaddexp.reduce(logits, axis=1)
    probabilities = np.exp(logits - nll[:, None])
    index = np.arange(len(gold))
    confidence = probabilities[index, predicted]
    bins = np.minimum((10 * confidence).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=confidence - (predicted == gold), minlength=10)).sum() / len(gold)
    support, predicted_support, tp = conf.sum(1), conf.sum(0), conf.diagonal()
    metrics = {k: float(v) for k, v in classification(conf).items()}
    metrics.update(hard_nll=float((nll - logits[index, gold]).mean()),
                   brier=float(np.square(probabilities - np.eye(6)[gold]).sum(1).mean()),
                   ece10=float(ece), confidence=float(confidence.mean()), support=len(gold))
    classes = [{"class": label, "support": int(n), "predicted_support": int(p),
                "precision": float(hit / p) if p else 0.0, "recall": float(hit / n) if n else 0.0,
                "f1": float(2 * hit / (p + n)) if p + n else 0.0, "low_support": bool(n < LOW_SUPPORT)}
               for label, n, p, hit in zip(CLASS_ORDER, support, predicted_support, tp)]
    return {"metrics": metrics, "classes": classes, "confusion": conf.tolist()}


def validate_view(rows, expected):
    if [{k: r[k] for k in e} for r, e in zip(rows, expected)] != expected or len(rows) != len(expected):
        raise ValueError("prediction universe, canonical ordering, actor or gold differs from manifest")
    arrays(rows)


def quantiles(values):
    if not len(values):
        return dict.fromkeys(("mean", "q10", "q25", "median", "q75", "q90"))
    return dict(zip(("mean", "q10", "q25", "median", "q75", "q90"),
                    [float(values.mean()), *map(float, np.quantile(values, [.1, .25, .5, .75, .9]))]))


def pairs(gold, logits):
    for c, d in combinations(range(6), 2):
        score = logits[:, c] - logits[:, d]
        c_scores, d_scores = score[gold == c], score[gold == d]
        a, b = len(c_scores), len(d_scores)
        row = {"class_c": CLASS_ORDER[c], "class_d": CLASS_ORDER[d], "priority_pair": (c, d) in FOCUS,
               "support_c": a, "support_d": b, "low_support": min(a, b) < LOW_SUPPORT,
               "auroc_c_positive": None, "forced_choice_accuracy": None, "histogram_overlap": None,
               **{"c_" + k: v for k, v in quantiles(c_scores).items()},
               **{"d_" + k: v for k, v in quantiles(d_scores).items()}}
        if a and b:
            values = np.concatenate((c_scores, d_scores))
            ranks = rankdata(values, method="average")
            # Ties favor c, the earlier label in the frozen vocabulary.
            row.update(auroc_c_positive=float((ranks[:a].sum() - a * (a + 1) / 2) / (a * b)),
                       forced_choice_accuracy=float(((c_scores >= 0).sum() + (d_scores < 0).sum()) / (a + b)))
            edges = np.histogram_bin_edges(values, bins=20)
            row["histogram_overlap"] = float(np.minimum(np.histogram(c_scores, edges)[0] / a,
                                                        np.histogram(d_scores, edges)[0] / b).sum())
        yield row


def paired(gold, before, after):
    a, b = before == gold, after == gold
    r, d = int((~a & b).sum()), int((a & ~b).sum())
    return {"support": len(gold), "repair_after_removal": r, "damage_after_removal": d, "net": r - d,
            "common_correct": int((a & b).sum()), "common_wrong": int((~a & ~b).sum()),
            "agreement": float((before == after).mean()) if len(gold) else None,
            "wrong_to_different_wrong": int((~a & ~b & (before != after)).sum())}


def bootstrap(views, *, count, seed):
    """Same dialogue draws for all paths, within each of the four fixed Sessions."""
    full = views["FULL"]
    gold, _ = arrays(full)
    dialogues = defaultdict(list)
    for i, row in enumerate(full):
        dialogues[row["dialogue_id"]].append(i)
    rng = np.random.default_rng(seed)
    strata = [[indices for did, indices in dialogues.items() if did.startswith(s)] for s in SESSIONS]
    weights = [rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=count) for groups in strata]
    comparisons = {}
    for view, rows in views.items():
        _, logits = arrays(rows)
        pred = logits.argmax(1)
        counts = [np.stack([confusion_for(gold[i], pred[i]) for i in groups]) for groups in strata]
        draws = [np.einsum("ri,ijk->rjk", w, matrix) for w, matrix in zip(weights, counts)]
        pooled = classification(sum(draws))
        equal = {m: np.mean([classification(d)[m] for d in draws], axis=0) for m in METRICS}
        comparisons[view] = {"pooled": pooled, "session_equal": equal}
    return [{"view": view, "aggregation": scope, "metric": metric, "repeats": count, "seed": seed,
             "confidence_level": 0.95, "lower": float(low), "upper": float(high)}
            for view in views if view != "FULL" for scope in ("pooled", "session_equal") for metric in METRICS
            for low, high in [np.quantile(comparisons[view][scope][metric] - comparisons["FULL"][scope][metric],
                                         [.025, .975])]]


def shift_masks(rows):
    return {s: np.array([r["shift"] == s for r in rows]) for s in ("SHIFT", "STABLE", "NO_HISTORY")}


def margin_masks(rows, gold, pred):
    history = np.array([r["history_length"] for r in rows])
    return {("all", "all"): np.ones(len(rows), dtype=bool),
            **{("class", c): gold == i for i, c in enumerate(CLASS_ORDER)},
            ("correctness", "correct"): gold == pred, ("correctness", "error"): gold != pred,
            **{("shift", s): mask for s, mask in shift_masks(rows).items()},
            **{("history_length", k): (history >= a) & (history <= b)
               for k, a, b in (("0", 0, 0), ("1-4", 1, 4), ("5-14", 5, 14), ("15+", 15, np.inf))}}


def report(directory, views, recipe):
    if set(views) != set(VIEWS):
        raise ValueError("expected exactly seven prespecified views")
    full = views["FULL"]
    hist, summaries, class_rows, confusion_rows, pair_rows = [], [], [], [], []
    history_support = []
    margin_rows, shift_rows, paired_rows, migrations, heterogeneity = [], [], [], [], []
    summaries_by_view = {}
    for view in VIEWS:
        rows = views[view]
        summaries_by_view[view] = {}
        validate_view(rows, [{k: v for k, v in r.items() if k != "logits"} for r in full])
        for scope in ("pooled", *SESSIONS):
            idx = [i for i, row in enumerate(rows) if scope == "pooled" or row["session"] == scope]
            subset = [rows[i] for i in idx]
            info = summary(subset)
            summaries_by_view[view][scope] = info["metrics"]
            tag = {"view": view, "scope": scope}
            summaries.append({**tag, **info["metrics"]})
            class_rows.extend({**tag, **r} for r in info["classes"])
            for c, values in enumerate(info["confusion"]):
                confusion_rows.extend({**tag, "true": CLASS_ORDER[c], "prediction": label,
                                       "count": v, "row_fraction": v / sum(values) if sum(values) else None}
                                      for label, v in zip(CLASS_ORDER, values))
            gold, logits = arrays(subset)
            pred = logits.argmax(1)
            base = np.array([full[i]["logits"] for i in idx]).argmax(1)
            pair_rows.extend({**tag, **r} for r in pairs(gold, logits))
            others = logits.copy()
            others[np.arange(len(gold)), gold] = -np.inf
            margins = logits[np.arange(len(gold)), gold] - others.max(1)
            groups = margin_masks(subset, gold, pred)
            for (kind, level), mask in groups.items():
                margin_rows.append({**tag, "group": kind, "level": level, "support": int(mask.sum()),
                                    "low_support": bool(mask.sum() < LOW_SUPPORT), **quantiles(margins[mask])})
                if view != "FULL" and kind in ("all", "class", "shift"):
                    paired_rows.append({**tag, "group": kind, "level": level, **paired(gold[mask], base[mask], pred[mask])})
            for shift, mask in shift_masks(subset).items():
                for label, class_mask in [("all", np.ones(len(gold), dtype=bool)),
                                          *((c, gold == i) for i, c in enumerate(CLASS_ORDER))]:
                    group = mask & class_mask
                    n = int(group.sum())
                    met = classification(confusion_for(gold[group], pred[group])) if n else {}
                    shift_rows.append({**tag, "shift": shift, "class": label, "support": n,
                                       "low_support": n < LOW_SUPPORT, **{k: float(v) for k, v in met.items()}})
            if view == "FULL":
                counts = Counter((r["previous_gold"], r["gold"]) for r in subset if r["previous_gold"] is not None)
                hist.extend({"scope": scope, "previous_class": CLASS_ORDER[a], "class": CLASS_ORDER[b], "support": n,
                             "low_support": n < LOW_SUPPORT} for (a, b), n in counts.items())
                for shift, mask in shift_masks(subset).items():
                    selected = [r for r, keep in zip(subset, mask) if keep]
                    for source in ("history_length", "same_history", "other_history"):
                        lengths = np.array([r[source] for r in selected])
                        history_support.append({"scope": scope, "shift": shift, "source": source,
                                                "support": len(lengths), "nonempty": int((lengths > 0).sum()),
                                                **quantiles(lengths)})
            else:
                counts = Counter(zip(gold.tolist(), base.tolist(), pred.tolist()))
                migrations.extend({**tag, "gold": CLASS_ORDER[g], "from_full": CLASS_ORDER[a],
                                   "to_removal": CLASS_ORDER[b], "count": n,
                                   "low_support": n < LOW_SUPPORT}
                                  for (g, a, b), n in sorted(counts.items()))
        met = summaries_by_view[view]
        metrics = tuple(k for k in met["pooled"] if k != "support")
        equal = {k: float(np.mean([met[s][k] for s in SESSIONS])) for k in metrics}
        summaries.append({"view": view, "scope": "session_equal", **equal})
        for k in metrics:
            values = [met[s][k] for s in SESSIONS]
            heterogeneity.extend({"view": view, "metric": k, "scope": s, "value": met[s][k],
                                  "delta_from_full": met[s][k] - summaries_by_view["FULL"][s][k]}
                                 for s in ("pooled", *SESSIONS))
            heterogeneity.append({"view": view, "metric": k, "scope": "session_equal", "value": equal[k],
                                  "session_range": max(values) - min(values),
                                  "delta_from_full": equal[k] - np.mean([summaries_by_view["FULL"][s][k] for s in SESSIONS])})
        for leave in SESSIONS:
            used = [s for s in SESSIONS if s != leave]
            left_out = [r for r in rows if r["session"] != leave]
            primary = [r for r in full if r["session"] != leave]
            pooled_left, base_left = summary(left_out)["metrics"], summary(primary)["metrics"]
            for metric in metrics:
                eq = float(np.mean([met[s][metric] for s in used]))
                base_eq = float(np.mean([summaries_by_view["FULL"][s][metric] for s in used]))
                heterogeneity.extend([
                    {"view": view, "metric": metric, "scope": f"leave_{leave}_pooled",
                     "value": pooled_left[metric], "delta_from_full": pooled_left[metric] - base_left[metric]},
                    {"view": view, "metric": metric, "scope": f"leave_{leave}_session_equal",
                     "value": eq, "delta_from_full": eq - base_eq}])

    def predictions(rows, view):
        for r in rows:
            logits = r["logits"]
            nll = np.logaddexp.reduce(logits)
            yield {**{k: v for k, v in r.items() if k != "logits"}, "view": view,
                   "predicted": int(np.argmax(logits)),
                   **dict(zip(SCORE_COLUMNS, logits)),
                   **dict(zip(("prob_" + k for k in CLASS_ORDER), np.exp(np.asarray(logits) - nll).tolist()))}

    for name, rows in {
        "oof_predictions": list(predictions(full, "FULL")),
        "intervention_predictions": [r for view in VIEWS for r in predictions(views[view], view)],
        "outer_fold_metrics": [r for r in summaries if r["view"] == "FULL"],
        "class_metrics": class_rows, "confusion_matrices": confusion_rows, "class_pair_discrimination": pair_rows,
        "margin_statistics": margin_rows, "shift_stable_analysis": shift_rows, "emotion_transitions": hist,
        "history_support": history_support,
        "intervention_metrics": summaries, "intervention_repair_damage": paired_rows,
        "prediction_migrations": migrations, "session_heterogeneity": heterogeneity,
        "bootstrap_summary": bootstrap(views, count=recipe["bootstrap"]["resamples"], seed=recipe["bootstrap"]["seed"]),
    }.items():
        csv_write(directory / (name + ".csv"), rows)
    write_json_atomic(directory / "oof_metrics.json", {
        **summaries_by_view["FULL"], "session_equal": next(
            {k: v for k, v in r.items() if k not in ("view", "scope")} for r in summaries
            if r["view"] == "FULL" and r["scope"] == "session_equal"),
        "label_order": list(CLASS_ORDER), "macro_f1_and_uar_absent_class": "fixed_six_zero_recall_and_f1",
    })
