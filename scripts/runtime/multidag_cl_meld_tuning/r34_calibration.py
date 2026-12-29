"""Descriptive MELD Dev calibration at two fixed endpoints, independent of ranking."""

from math import isclose, isfinite

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_parallel_study.meld_data import LABELS
from scripts.runtime.multidag_cl_r3_screen.evidence import require


NOTES = (
    "calibration.csv: selected uses each run's chosen Dev epoch. Last uses its final epoch. "
    "They may coincide. Do not pool endpoints. Delta = run minus same-seed W30 at the same "
    "endpoint, in the column's original units. Rates are fractions. High confidence means "
    "max softmax >= 0.80. high_wrong counts errors among high_n predictions.\n"
    "NLL is mean ordinary seven-class cross-entropy in nats. Brier is mean per-turn sum "
    "of seven squared probability errors against one-hot truth. ECE is the count-weighted "
    "mean absolute gap between bin accuracy and mean top-class confidence.\n"
    "calibration_bins.csv: ten fixed equal-width bins of max softmax, inclusive low and "
    "exclusive high except 1 is included. Empty bins contribute zero to ECE. Confidence "
    "means are blank for n<2. Bins can change membership across fits. Calibration is "
    "descriptive only and never used to rerank candidates.\n"
)


def _endpoint(key, scores, truth, history):
    logits = torch.as_tensor(scores, dtype=torch.float64, device="cpu")
    n = truth.numel()
    require(logits.shape == (n, len(LABELS)) and torch.isfinite(logits).all(),
            "invalid R34 Dev logits")
    pred = logits.argmax(1)
    hit = pred == truth
    prob = logits.softmax(1)
    conf = prob.amax(1)
    nll = float(F.cross_entropy(logits, truth))
    correct = int(hit.sum())
    require(isfinite(nll) and correct == history["dev"]["correct"]
            and isclose(nll, history["dev"]["loss"], rel_tol=1e-10, abs_tol=1e-12)
            and isclose(correct / n, history["dev"]["accuracy"])
            and ("predicted" not in history or pred.tolist() == history["predicted"]),
            "R34 Dev calibration endpoint mismatch")
    brier = float((prob - F.one_hot(truth, len(LABELS))).square().sum(1).mean())
    edges = torch.tensor([j / 10 for j in range(1, 10)], dtype=torch.float64)
    assignment = torch.bucketize(conf, edges, right=True)
    high = conf >= .8
    counts = torch.bincount(assignment, minlength=10).tolist()
    hits = torch.bincount(assignment[hit], minlength=10).tolist()
    totals = torch.bincount(assignment, weights=conf, minlength=10).tolist()
    ece = sum(abs(h - t) for h, t in zip(hits, totals)) / n
    bins = [dict(key, low=i / 10, high=(i + 1) / 10, n=c, correct=hits[i],
                 mean_confidence=totals[i] / c if c >= 2 else None) for i, c in enumerate(counts)]
    return dict(key, n=n, correct=correct, accuracy=correct / n, mean_confidence=float(conf.mean()),
                nll=nll, brier=brier, ece=ece, high_n=int(high.sum()), high_wrong=int((high & ~hit).sum())), bins


@torch.no_grad()
def tables(info, results):
    """Read only Dev outputs already selected and verified by the fit runner."""
    labels = [r[3] for r in info["dev_keys"]]
    require(len(labels) == info["counts"]["dev"][1] > 0
            and all(type(y) is int and 0 <= y < len(LABELS) for y in labels),
            "invalid R34 calibration population")
    require(results and all(("baseline", s) in results for _, s in results), "missing R34 W30 pair")
    truth = torch.tensor(labels, dtype=torch.long, device="cpu")
    summaries, bins = {}, []
    for (mode, seed), run in sorted(results.items()):
        history = run["history"]
        require(len(history) == info["epochs"] and 1 <= run["selected"] <= len(history),
                "invalid R34 calibration epochs")
        for endpoint, field, epoch in (("selected", "best", run["selected"]), ("last", "last", len(history))):
            key = dict(mode=mode, seed=seed, endpoint=endpoint, epoch=epoch)
            row, cells = _endpoint(key, run[field], truth, history[epoch - 1])
            summaries[mode, seed, endpoint] = row
            bins.extend(cells)
    for (_, seed, endpoint), row in summaries.items():
        ref = summaries["baseline", seed, endpoint]
        row["baseline_epoch"] = ref["epoch"]
        for field in ("correct", "accuracy", "mean_confidence", "nll", "brier", "ece", "high_n", "high_wrong"):
            row["delta_" + field] = row[field] - ref[field]
    return {"calibration.csv": list(summaries.values()), "calibration_bins.csv": bins}
