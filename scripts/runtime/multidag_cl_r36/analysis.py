"""R36 MELD Dev panels for fixed probability mixtures and individual text arms."""
from collections import defaultdict
from statistics import mean, stdev

import torch

from scripts.runtime.multidag_cl_r35 import analysis as r35

MAIN = r35.MAIN
NEW_TEXT = ("no_weight", "recent6", "long192")
ORDER = (*r35.TEXT, "shared")
MIXES = {"mix_a": [10, 25, 50, 15], "mix_b": [0, 25, 60, 15], "mix_c": [0, 25, 50, 25]}
CONTROLS = ("shared", "focus", MAIN)
PANELS = {"fusion": (*CONTROLS, "text_ensemble", *MIXES), "text": (*CONTROLS, *NEW_TEXT)}


def _meta(stage, mode):
    if mode in MIXES:
        source = "r36_probability_fusion"
    elif mode in NEW_TEXT:
        source = "r36_single_text"
    else:
        source = r35._meta(mode)["source"]
    return dict(dataset="meld", split="Dev", stage=stage, mode=mode, source=source,
                role="candidate" if mode in MIXES or mode in NEW_TEXT else "r35_control")


def _validate(chosen, baseline, labels, tiny, stage):
    if stage not in PANELS:
        raise ValueError("unknown R36 stage")
    required = r35.TEXT if stage == "fusion" else (*r35.TEXT, *NEW_TEXT)
    if set(chosen) != {(m, s) for m in required for s in baseline}:
        raise ValueError("incomplete or unexpected R36 text runs")
    seeds = r35._validate({k: z for k, z in chosen.items() if k[0] in r35.TEXT}, baseline, labels, tiny)
    if stage == "text":
        for mode in NEW_TEXT:
            for s in seeds:
                z = chosen[mode, s]
                if not (isinstance(z, torch.Tensor) and z.device.type == "cpu" and z.is_floating_point()
                        and z.shape == (len(labels), len(r35.LABELS)) and torch.isfinite(z).all()):
                    raise ValueError("invalid R36 MELD Dev logits")
    return seeds


def _score(mode, probs, logs, labels):
    if mode in MIXES:
        # Omit zero-weight terms even when they have the largest log probability.
        active = [(m, w) for m, w in zip(ORDER, MIXES[mode]) if w]
        prob = sum(probs[m]*w for m, w in active)/100
        peak = torch.stack([logs[m] for m, _ in active]).amax(0)
        target = peak + (sum((logs[m]-peak).exp()*w for m, w in active)/100).log()
        scores = r35._score((mode,), {mode: prob}, {mode: target}, labels)
    else:
        members = r35.MEMBERS.get(mode, (mode,))
        prob = torch.stack([probs[m] for m in members]).mean(0)
        scores = r35._score(members, probs, logs, labels)
    return prob.argmax(1), scores


def _comparisons(stage):
    for mode in PANELS[stage]:
        for ref in CONTROLS:
            if mode != ref:
                yield mode, ref
    if stage == "fusion":
        yield "mix_b", "mix_a"
        yield "mix_c", "mix_b"


def _paired(rows, meta, records, seeds):
    for metric in r35.METRICS:
        delta = {s: float(records[meta["mode"], s][metric] - records[meta["reference"], s][metric])
                 for s in seeds}
        sign = -1 if metric == "dev_ce" else 1
        key = dict(meta, metric=metric, n_pairs=len(seeds), unit="nats" if sign < 0 else "pp",
                   better="lower" if sign < 0 else "higher")
        loo = [mean(v for s, v in delta.items() if s != omit) for omit in seeds]
        for s, value in delta.items():
            rows.append(dict(key, seed=s, delta=value, mean="", sd="", wins="", ties="", losses="",
                             loo_min="", loo_max=""))
        rows.append(dict(key, seed="", delta="", mean=mean(delta.values()), sd=stdev(delta.values()),
                         wins=sum(v*sign > 0 for v in delta.values()), ties=sum(v == 0 for v in delta.values()),
                         losses=sum(v*sign < 0 for v in delta.values()), loo_min=min(loo), loo_max=max(loo)))


def _changes(pred, ref, y):
    now, before = pred == y, ref == y
    return dict(n=len(y), both_correct=int((now & before).sum()), both_wrong=int((~now & ~before).sum()),
                wrong_to_correct=int((now & ~before).sum()), correct_to_wrong=int((~now & before).sum()),
                changed_wrong_label=int((~now & ~before & (pred != ref)).sum()),
                nonneutral_to_neutral_errors_added=int(((y != 0) & (ref != 0) & (pred == 0)).sum()),
                nonneutral_to_neutral_errors_removed=int(((y != 0) & (ref == 0) & (pred != 0)).sum()))


@torch.no_grad()
def tables(chosen, baseline, labels, *, tiny=False, stage="fusion"):
    """One endpoint at a time. Predictions never leave this function."""
    seeds = _validate(chosen, baseline, labels, tiny, stage)
    out = {k+".csv": [] for k in ("per_seed", "summary", "paired", "classwise", "classwise_summary",
                                  "confusion", "confusion_summary", "neutral", "transitions")}
    records, classes, confusion = {}, defaultdict(list), defaultdict(list)
    for seed in seeds:
        raw = {"shared": baseline[seed], **{m: z for (m, s), z in chosen.items() if s == seed}}
        probs = {m: z.double().softmax(1) for m, z in raw.items()}
        logs = {m: z.double().log_softmax(1).gather(1, labels[:, None]).squeeze(1) for m, z in raw.items()}
        predictions = {}
        for mode in PANELS[stage]:
            meta = dict(_meta(stage, mode), seed=seed)
            predictions[mode], (rates, by_class, matrix) = _score(mode, probs, logs, labels)
            records[mode, seed] = rates
            correct = sum(r["tp"] for r in by_class)
            out["per_seed.csv"].append(dict(meta, n=len(labels), correct=correct,
                                              **{k: float(v) for k, v in rates.items()},
                                              **r35._thresholds(rates["weighted_f1_pct"])))
            neutral = by_class[0]
            out["neutral.csv"].append(dict(meta, n=len(labels), true_neutral=neutral["support"],
                                           pred_neutral=neutral["predicted"], neutral_correct=neutral["tp"],
                                           nonneutral_correct=correct-neutral["tp"],
                                           nonneutral_to_neutral=neutral["predicted"]-neutral["tp"],
                                           neutral_to_nonneutral=neutral["support"]-neutral["tp"]))
            for i, row in enumerate(by_class):
                classes[mode, i].append(row)
                out["classwise.csv"].append(dict(meta, **row))
                for j, n in enumerate(matrix[i]):
                    confusion[mode, i, j].append(n)
                    out["confusion.csv"].append(dict(meta, true_id=i, pred_id=j, count=n))
        for mode, ref in _comparisons(stage):
            out["transitions.csv"].append(dict(_meta(stage, mode), seed=seed, reference=ref,
                                                 **_changes(predictions[mode], predictions[ref], labels)))
    for mode in PANELS[stage]:
        meta = dict(_meta(stage, mode), n_seeds=len(seeds))
        rows = [records[mode, s] for s in seeds]
        wf = [r["weighted_f1_pct"] for r in rows]
        out["summary.csv"].append(dict(meta, n=len(labels), **r35._summary(rows, r35.METRICS),
                                       **r35._thresholds(mean(wf)), seeds_ge_64=sum(v >= 64 for v in wf),
                                       seeds_ge_68=sum(v >= 68 for v in wf)))
        for i, emotion in enumerate(r35.LABELS):
            group = classes[mode, i]
            out["classwise_summary.csv"].append(dict(meta, class_id=i, emotion=emotion, support=group[0]["support"],
                                                       **r35._summary(group, r35.CLASS_METRICS)))
            for j in range(len(r35.LABELS)):
                values = confusion[mode, i, j]
                out["confusion_summary.csv"].append(dict(meta, true_id=i, pred_id=j,
                                                         count_mean=mean(values), count_sd=stdev(values)))
    for mode, ref in _comparisons(stage):
        _paired(out["paired.csv"], dict(_meta(stage, mode), reference=ref), records, seeds)
    return out
