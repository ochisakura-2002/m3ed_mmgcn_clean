"""Aggregate R33 selected-epoch MELD Dev diagnostics. No per-turn records leave the server."""

import torch

from scripts.runtime.multidag_cl_paper_validation.training import population
from scripts.runtime.multidag_cl_parallel_study.meld_data import LABELS
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_supplement.paired import classify


# current visual (0/1) then latest same-speaker visual (x = no such history)
_GROUPS = ("0x", "1x", "00", "01", "10", "11")
_EDGES = (0., .2, .4, .5, .6, .8, 1.)
NOTES = (
    "Neutral diagnostics use selected Dev logits, the seven-way argmax and neutral class 0.\n"
    "Group = current then latest strictly earlier same-speaker visual: 1 visible, 0 all zero, "
    "x no earlier turn. Visual absence never causes fallback to an older visible turn.\n"
    "neutral_by_stratum.csv: group and true_class each include overlapping all margins. "
    "The six groups and seven named classes partition Dev. Empty cells have n=0.\n"
    "to_neutral and from_neutral are errors in those directions. other_error is a wrong "
    "non-neutral label for a non-neutral target. These counts plus correct sum to n.\n"
    "gained/lost count correct only in this run/only in W30 at the same seed. "
    "entered/left count transitions into/out of each error type, even if still wrong. "
    "Baseline compares to itself. Confidences are softmax means, blank for n<2.\n"
    "neutral_confidence.csv: bins use this run's P(neutral), inclusive low and exclusive high "
    "except 1 is included. Membership can change between runs. No binary decision threshold "
    "is used. Observed visual groups are descriptive, not randomized interventions.\n"
)


def _groups(info):
    rows = classify(info["dev_keys"])
    dialogues, n = info["counts"]["dev"]
    require(n == len(rows) > 0 and sum(r["turn"] == 0 for r in rows) == dialogues
            and all(type(r["truth"]) is int and 0 <= r["truth"] < len(LABELS) for r in rows),
            "invalid R33 Dev population")
    codes = []
    for i, row in enumerate(rows):
        src = row["S_reference"]
        previous = "x" if src is None else str(int(rows[i - row["turn"] + src]["visual"]))
        codes.append(str(int(row["visual"])) + previous)
    return codes


def strata(dev, info):
    """Verify the exact unpadded order used by evaluate and derive private group codes."""
    keys = population("meld", {"dev": dev}, {"meld": info})
    require(keys == info["dev_keys"], "R33 Dev order or visibility changed")
    return _groups(info)


def _selected(run, mode, seed, n):
    epoch = run["selected"]
    logits = torch.as_tensor(run["best"], dtype=torch.float64, device="cpu")
    require(type(epoch) is int and epoch > 0 and logits.shape == (n, len(LABELS))
            and torch.isfinite(logits).all(), "invalid R33 selected logits")
    pred = logits.argmax(1)
    if "identity" in run:
        key = run["identity"]
        require((key["mode"], key["seed"]) == (mode, seed), "R33 paired identity mismatch")
    if "history" in run:
        require(epoch <= len(run["history"]) and run["history"][epoch-1]["predicted"] == pred.tolist(),
                "R33 selected predictions changed")
    return pred, logits.softmax(1)


def tables(groups, info, results):
    """Compare each selected checkpoint to the same-seed W30 on fixed Dev strata."""
    codes = _groups(info)
    require(groups is None or groups == codes, "R33 group codes differ from Dev order")
    require(results and all(("baseline", s) in results for _, s in results), "missing paired W30 run")
    truth = torch.tensor([row[3] for row in info["dev_keys"]])
    neutral = truth == 0
    margins = {"all": torch.ones_like(neutral)}
    strata_masks = {**margins, **{g: torch.tensor([x == g for x in codes]) for g in _GROUPS}}
    classes = {**margins, **{label: truth == i for i, label in enumerate(LABELS)}}
    edges = torch.tensor(_EDGES[1:-1], dtype=torch.float64)
    scores = {k: _selected(run, *k, len(codes)) for k, run in results.items()}
    cells, confidence = [], []
    for mode, seed in sorted(results):
        pred, prob = scores[mode, seed]
        ref = scores["baseline", seed][0]
        key = dict(mode=mode, seed=seed, epoch=results[mode, seed]["selected"],
                   baseline_epoch=results["baseline", seed]["selected"])
        correct, was_correct = pred == truth, ref == truth
        to, old_to = (pred == 0) & ~neutral, (ref == 0) & ~neutral
        away, old_away = (pred != 0) & neutral, (ref != 0) & neutral
        common = dict(n=torch.ones_like(neutral), true_neutral=neutral, pred_neutral=pred == 0,
                      correct=correct, to_neutral=to, from_neutral=away,
                      other_error=~neutral & (pred != 0) & ~correct)
        paired = dict(gained=correct & ~was_correct, lost=~correct & was_correct,
                      entered_to_neutral=to & ~old_to, left_to_neutral=old_to & ~to,
                      entered_from_neutral=away & ~old_away, left_from_neutral=old_away & ~away)
        means = dict(mean_p_neutral=prob[:, 0], mean_p_max=prob.amax(1),
                     mean_p_true=prob.gather(1, truth[:, None]).flatten())
        bins = torch.bucketize(prob[:, 0].contiguous(), edges, right=True)
        for group, mask in strata_masks.items():
            for label, is_class in classes.items():
                select = mask & is_class
                row = dict(key, group=group, true_class=label)
                row.update({k: int((v & select).sum()) for k, v in {**common, **paired}.items()})
                row.update({k: float(v[select].mean()) if row["n"] >= 2 else None for k, v in means.items()})
                cells.append(row)
            for j, (low, high) in enumerate(zip(_EDGES, _EDGES[1:])):
                select = mask & (bins == j)
                row = dict(key, group=group, low=low, high=high)
                row.update({k: int((v & select).sum()) for k, v in common.items()})
                confidence.append(row)
    return {"neutral_by_stratum.csv": cells, "neutral_confidence.csv": confidence}
