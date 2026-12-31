"""R35 MELD Dev aggregates. All fusions are fixed in advance and stay within one seed."""
from collections import defaultdict
from fractions import Fraction
from math import isfinite
from statistics import mean, stdev

import torch

from scripts.runtime.multidag_cl_seed_study.spec import SEEDS

LABELS = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
TEXT = ("current", "prefix", "focus")
MAIN = "text75_shared25"
# Equal weights over the listed members. The primary mixture assigns 3/4 to the
# three-member text mean and 1/4 to shared, or equivalently 1/4 per member.
MEMBERS = {
    "shared": ("shared",),
    **{m: (m,) for m in TEXT},
    **{m+"_shared50": (m, "shared") for m in TEXT},
    "text_ensemble": TEXT,
    MAIN: (*TEXT, "shared"),
}
METRICS = ("weighted_f1_pct", "accuracy_pct", "macro_f1_pct", "uar_pct", "dev_ce")
CLASS_METRICS = ("predicted", "tp", "recall_pct", "f1_pct")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _meta(mode):
    source = ("original_shared" if mode == "shared" else "enhanced_text" if mode in TEXT else
              "enhanced_text_ensemble" if mode == "text_ensemble" else "enhanced_probability_fusion")
    return dict(dataset="meld", split="Dev", mode=mode, source=source, primary=int(mode == MAIN),
                equal_probability_members="+".join(MEMBERS[mode]))


def _validate(chosen, baseline, labels, tiny):
    seeds = tuple(sorted(baseline))
    _check((len(seeds) == 2 and all(type(s) is int for s in seeds)) if tiny else seeds == tuple(SEEDS),
           "unexpected MELD Dev seed set")
    _check(set(chosen) == {(m, s) for m in TEXT for s in seeds}, "incomplete or unexpected text runs")
    _check(isinstance(labels, torch.Tensor) and labels.device.type == "cpu" and labels.dtype == torch.long
           and labels.ndim == 1 and len(labels) > 0 and (tiny or len(labels) == 1109)
           and 0 <= labels.min() and labels.max() < len(LABELS), "invalid MELD Dev labels")
    for logits in (*baseline.values(), *chosen.values()):
        _check(isinstance(logits, torch.Tensor) and logits.device.type == "cpu" and logits.is_floating_point()
               and logits.shape == (len(labels), len(LABELS)) and torch.isfinite(logits).all(),
               "invalid MELD Dev logits")
    return seeds


def _score(members, probabilities, target_logs, labels):
    # The mixture is an arithmetic mean of probabilities. Evaluate its CE in
    # log space to avoid underflow when every member assigns tiny target mass.
    prob = torch.stack([probabilities[m] for m in members]).mean(0)
    logs = torch.stack([target_logs[m] for m in members])
    peak = logs.amax(0)
    ce = float(-(peak + (logs-peak).exp().mean(0).log()).mean())
    _check(isfinite(ce), "non-finite MELD Dev cross entropy")
    size = len(LABELS)
    matrix = torch.bincount(size*labels + prob.argmax(1), minlength=size**2).reshape(size, size)
    support, predicted, hits = matrix.sum(1).tolist(), matrix.sum(0).tolist(), matrix.diag().tolist()
    # Exact ratios preserve tied rate comparisons when class counts differ.
    f1 = [Fraction(200*h, max(1, n+p)) for h, n, p in zip(hits, support, predicted)]
    recall = [Fraction(100*h, max(1, n)) for h, n in zip(hits, support)]
    rates = dict(weighted_f1_pct=sum(f*n for f, n in zip(f1, support))/len(labels),
                 accuracy_pct=Fraction(100*sum(hits), len(labels)), macro_f1_pct=mean(f1),
                 uar_pct=mean(recall), dev_ce=ce)
    classes = [dict(class_id=k, emotion=name, support=support[k], predicted=predicted[k], tp=hits[k],
                    recall_pct=float(recall[k]), f1_pct=float(f1[k])) for k, name in enumerate(LABELS)]
    return rates, classes, matrix.tolist()


def _summary(rows, fields):
    result = {}
    for k in fields:
        values = [float(r[k]) for r in rows]
        result[k+"_mean"] = mean(values)
        result[k+"_sd"] = stdev(values)
    return result


def _thresholds(wf):
    return dict(meets_64=int(wf >= 64), meets_68=int(wf >= 68))


def _paired(out, mode, reference, records, seeds):
    for metric in METRICS:
        values = {s: float(records[mode, s][metric]-records[reference, s][metric]) for s in seeds}
        # Delta is always candidate minus reference. Only CE rewards a smaller value.
        direction = -1 if metric == "dev_ce" else 1
        meta = dict(_meta(mode), reference=reference, metric=metric, n_pairs=len(seeds),
                    unit="nats" if direction < 0 else "pp", better="lower" if direction < 0 else "higher")
        for seed, value in values.items():
            out.append(dict(meta, seed=seed, delta=value, mean="", sd="", wins="", ties="", losses=""))
        out.append(dict(meta, seed="", delta="", mean=mean(values.values()), sd=stdev(values.values()),
                        wins=sum(x*direction > 0 for x in values.values()), ties=sum(x == 0 for x in values.values()),
                        losses=sum(x*direction < 0 for x in values.values())))


@torch.no_grad()
def tables(chosen, baseline, labels, *, tiny=False):
    """Aggregate one endpoint per call. Do not mix selected and final epoch panels."""
    seeds = _validate(chosen, baseline, labels, tiny)
    out = {k+".csv": [] for k in ("per_seed", "summary", "paired", "classwise", "classwise_summary",
                                  "confusion", "confusion_summary")}
    records, classes, confusions = {}, defaultdict(list), defaultdict(list)
    for seed in seeds:
        raw = {"shared": baseline[seed], **{m: chosen[m, seed] for m in TEXT}}
        logp = {m: z.double().log_softmax(1) for m, z in raw.items()}
        probabilities = {m: z.double().softmax(1) for m, z in raw.items()}
        target_logs = {m: lp.gather(1, labels[:, None]).squeeze(1) for m, lp in logp.items()}
        for mode, members in MEMBERS.items():
            meta = dict(_meta(mode), seed=seed)
            rates, by_class, matrix = _score(members, probabilities, target_logs, labels)
            records[mode, seed] = rates
            out["per_seed.csv"].append(dict(meta, n=len(labels), correct=sum(r["tp"] for r in by_class),
                                              **{k: float(v) for k, v in rates.items()},
                                              **_thresholds(rates["weighted_f1_pct"])))
            for i, row in enumerate(by_class):
                classes[mode, i].append(row)
                out["classwise.csv"].append(dict(meta, **row))
                for j, n in enumerate(matrix[i]):
                    confusions[mode, i, j].append(n)
                    out["confusion.csv"].append(dict(meta, true_id=i, pred_id=j, count=n))
    for mode in MEMBERS:
        meta = dict(_meta(mode), n_seeds=len(seeds))
        rows = [records[mode, s] for s in seeds]
        wf = [r["weighted_f1_pct"] for r in rows]
        out["summary.csv"].append(dict(meta, n=len(labels), **_summary(rows, METRICS), **_thresholds(mean(wf)),
                                       seeds_ge_64=sum(v >= 64 for v in wf), seeds_ge_68=sum(v >= 68 for v in wf)))
        for i, name in enumerate(LABELS):
            group = classes[mode, i]
            out["classwise_summary.csv"].append(dict(meta, class_id=i, emotion=name, support=group[0]["support"],
                                                       **_summary(group, CLASS_METRICS)))
            for j in range(len(LABELS)):
                counts = confusions[mode, i, j]
                out["confusion_summary.csv"].append(dict(meta, true_id=i, pred_id=j,
                                                         count_mean=mean(counts), count_sd=stdev(counts)))
        for reference in ("shared", "current"):
            if mode != reference:
                _paired(out["paired.csv"], mode, reference, records, seeds)
    return out
