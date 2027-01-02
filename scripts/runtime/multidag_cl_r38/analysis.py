"""R38 MELD paired Dev comparisons and dialogue-clustered sensitivity.

Each call is one endpoint. The statistical routines see probabilities only after
every candidate has made its decisions. No comparison feeds back into a model.
"""
from statistics import mean

import numpy as np
import torch

from scripts.runtime.multidag_cl_r35 import analysis as r35
from scripts.runtime.multidag_cl_r36 import analysis as r36
from scripts.runtime.multidag_cl_r37_meld.analysis import _aggregate
from scripts.runtime.multidag_cl_r49.reproduce import BOOT_SEED, REPS, bootstrap
from . import text

REFS = ("b_long", "b_dual", "mix_a")
TARGETS = (64, 65, 66, 68)
K = len(r35.LABELS)
SURPRISE = r35.LABELS.index("surprise")
FIELDS = {
    "classwise": (*r35.CLASS_METRICS, "precision_pct", "fp", "fn"),
    "classwise_paired": ("delta_recall_pp", "delta_precision_pp", "delta_f1_pp",
                         "delta_correct", "delta_fp", "wf1_contribution_pp"),
    "confusion": ("count",),
    "transitions": ("both_correct", "both_wrong", "wrong_to_correct", "correct_to_wrong",
                    "changed_wrong_label", "nonneutral_to_neutral_errors_added",
                    "nonneutral_to_neutral_errors_removed"),
    "surprise": ("miss_before", "miss_after", "gain", "loss", "fp_before", "fp_after",
                 "fp_added", "fp_removed", "other_hit_lost", "other_hit_gained"),
    "strata": ("n", "candidate_correct", "candidate_wrong"),
}


def _validate(probs, labels, dev_rows, tiny):
    if not (isinstance(labels, torch.Tensor) and labels.device.type == "cpu" and labels.dtype == torch.long
            and labels.ndim == 1 and len(labels) == len(dev_rows) > 0 and 0 <= labels.min()
            and labels.max() < K):
        raise ValueError("Invalid R38 MELD Dev labels or alignment")
    modes = sorted({m for m, _ in probs})
    seeds = sorted({s for _, s in probs})
    if (not set(REFS).issubset(modes) or set(probs) != {(m, s) for m in modes for s in seeds}
            or any(type(s) is not int for s in seeds)
            or not (len(seeds) == 2 if tiny else tuple(seeds) == tuple(r35.SEEDS))):
        raise ValueError("Missing R38 controls or incomplete seed pairs")
    for p in probs.values():
        if not (isinstance(p, torch.Tensor) and p.device.type == "cpu" and p.dtype == torch.float64
                and p.shape == (len(labels), K) and torch.isfinite(p).all() and p.min() >= 0
                and (p.sum(1) - 1).abs().max() <= 1e-10):
            raise ValueError("Invalid R38 Dev probabilities")
    # Use the same anonymous dialogue order for all seeds, modes and endpoints.
    raw = [int(row["Dialogue_ID"]) for row in dev_rows]
    nd = len(set(raw))
    if not tiny and (nd != 114 or torch.bincount(labels, minlength=K).tolist() != [470, 150, 40, 111, 163, 22, 153]):
        raise ValueError("Unexpected R38 Dev population")
    order = dict(zip(sorted(set(raw)), np.random.default_rng(38001).permutation(nd).tolist()))
    return modes, seeds, torch.tensor([order[x] for x in raw], dtype=torch.long), nd


def _meta(mode):
    return dict(dataset="meld", split="Dev", mode=mode)


def _surprise(out, meta, labels, before, after):
    """Count changes in top-1 predictions, keeping newly introduced false alarms explicit."""
    flow = torch.bincount((labels*K + before)*K + after, minlength=K**3).reshape(K, K, K)
    s = SURPRISE
    for j, name in enumerate(r35.LABELS):
        if j == s:
            continue
        # For true surprise, j is the competing prediction. For false positives,
        # j is the other true class. A changed wrong label need not cost a hit.
        fp_before, fp_after = int(flow[j, s, :].sum()), int(flow[j, :, s].sum())
        kept = int(flow[j, s, s])
        out.append(dict(meta, rival_id=j, rival=name,
                        miss_before=int(flow[s, j, :].sum()), miss_after=int(flow[s, :, j].sum()),
                        gain=int(flow[s, j, s]), loss=int(flow[s, s, j]),
                        fp_before=fp_before, fp_after=fp_after, fp_added=fp_after-kept,
                        fp_removed=fp_before-kept, other_hit_lost=int(flow[j, j, s]),
                        other_hit_gained=int(flow[j, s, j])))


def _strata(out, predictions, labels, seed):
    """Measure recovery and retention where B-long and either short reference differ."""
    primary = predictions[REFS[0]] == labels
    for reference in REFS[1:]:
        secondary = predictions[reference] == labels
        for scope, use in (("all", torch.ones_like(primary)), ("surprise", labels == SURPRISE)):
            for a in (0, 1):
                for b in (0, 1):
                    mask = use & (primary == a) & (secondary == b)
                    n = int(mask.sum())
                    for mode, pred in predictions.items():
                        hits = int(((pred == labels) & mask).sum())
                        out.append(dict(_meta(mode), seed=seed, reference=reference, scope=scope,
                                        b_long_correct=a, reference_correct=b, n=n,
                                        candidate_correct=hits, candidate_wrong=n-hits))


def _refs(mode):
    if mode in text.MODES:
        return (*REFS, "long192")
    if mode == "multi_safe":
        return (*REFS, "multi")
    return REFS


def _paired_details(out, labels, seed, predictions, classes):
    for mode, pred in predictions.items():
        for ref in _refs(mode):
            if ref == mode:
                continue
            meta = dict(_meta(mode), seed=seed, reference=ref)
            out["transitions"].append(dict(meta, **r36._changes(pred, predictions[ref], labels)))
            _surprise(out["surprise"], meta, labels, predictions[ref], pred)
            for a, b in zip(classes[mode], classes[ref]):
                delta = a["f1_pct"] - b["f1_pct"]
                out["classwise_paired"].append(dict(
                    meta, class_id=a["class_id"], emotion=a["emotion"], support=a["support"],
                    delta_recall_pp=a["recall_pct"]-b["recall_pct"],
                    delta_precision_pp=a["precision_pct"]-b["precision_pct"], delta_f1_pp=delta,
                    delta_correct=a["tp"]-b["tp"], delta_fp=a["fp"]-b["fp"],
                    wf1_contribution_pp=delta*a["support"]/len(labels)))
    _strata(out["strata"], predictions, labels, seed)


def _dialogues(out, meta, groups, nd, labels, pred):
    counts = torch.bincount((groups*K + labels)*K + pred, minlength=nd*K*K).reshape(nd, K, K).numpy()
    for d, y, j in zip(*np.nonzero(counts)):
        out.append(dict(meta, dialogue=f"d{d:03d}", true_id=int(y), pred_id=int(j),
                        count=int(counts[d, y, j])))
    return counts


def _comparisons(out, mode, seeds, rates, counts):
    for ref in _refs(mode):
        if ref == mode:
            continue
        meta = dict(_meta(mode), reference=ref)
        r36._paired(out["paired"], meta, rates, seeds)
        if ref in REFS[1:]:
            continue
        # R49 draws a shared set of dialogues per replicate, pools each seed's
        # counts, then resamples paired seed differences. Never pool seeds first.
        left, right = [np.stack([counts[m, s] for s in seeds]) for m in (mode, ref)]
        lo, hi = bootstrap(left, right)
        delta = mean(rates[mode, s]["weighted_f1_pct"] - rates[ref, s]["weighted_f1_pct"] for s in seeds)
        out["bootstrap"].append(dict(meta, metric="weighted_f1_pct", unit="pp", n_seeds=len(seeds),
                                     dialogues=left.shape[1], replicates=REPS, rng_seed=BOOT_SEED,
                                     delta_mean=float(delta), lower_2_5=lo, upper_97_5=hi))


@torch.no_grad()
def tables(probs, labels, dev_rows, *, tiny=False):
    """Score every aligned (mode, seed) probability matrix, without any run selection."""
    modes, seeds, groups, nd = _validate(probs, labels, dev_rows, tiny)
    names = ("per_seed", "summary", "paired", "dialogue_counts", "bootstrap", *FIELDS)
    out = {name: [] for name in names}
    rates, counts = {}, {}
    for seed in seeds:
        predictions, classes = {}, {}
        for mode in modes:
            p = probs[mode, seed]
            meta = dict(_meta(mode), seed=seed)
            predictions[mode] = p.argmax(1)
            logs = p.gather(1, labels[:, None]).squeeze(1).log()
            scores, rows, matrix = r35._score((mode,), {mode: p}, {mode: logs}, labels)
            rates[mode, seed], classes[mode] = scores, rows
            counts[mode, seed] = _dialogues(out["dialogue_counts"], meta, groups, nd, labels, predictions[mode])
            for i, row in enumerate(rows):
                row.update(fp=row["predicted"]-row["tp"], fn=row["support"]-row["tp"],
                           precision_pct=100*row["tp"]/max(1, row["predicted"]))
                out["classwise"].append(dict(meta, **row))
                for j, n in enumerate(matrix[i]):
                    out["confusion"].append(dict(meta, true_id=i, pred_id=j, count=n))
            out["per_seed"].append(dict(meta, n=len(labels), correct=sum(row["tp"] for row in rows),
                                        **{k: float(v) for k, v in scores.items()},
                                        **{f"meets_{t}": int(scores["weighted_f1_pct"] >= t) for t in TARGETS}))
        _paired_details(out, labels, seed, predictions, classes)
    for mode in modes:
        rows = [rates[mode, s] for s in seeds]
        wf = [r["weighted_f1_pct"] for r in rows]
        out["summary"].append(dict(_meta(mode), n_seeds=len(seeds), n=len(labels),
                                   **r35._summary(rows, r35.METRICS),
                                   **{f"meets_{t}": int(mean(wf) >= t) for t in TARGETS},
                                   **{f"seeds_ge_{t}": sum(v >= t for v in wf) for t in TARGETS}))
        _comparisons(out, mode, seeds, rates, counts)
    for name, fields in FIELDS.items():
        out[name+"_summary"] = _aggregate(out[name], fields)
    return {name+".csv": rows for name, rows in out.items()}
