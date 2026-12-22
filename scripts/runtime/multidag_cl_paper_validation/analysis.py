"""Paired development-set statistics for the prespecified R18 comparisons."""

import numpy as np

from .spec import DATASETS, PLAN, SEED
from .training import metrics

_REFERENCE = "frozen_shared"
_FAMILY = ("no_change", "adjacent")
_BLOCK = 256


def _population(rows, classes):
    if not rows:
        raise ValueError("empty paired population")
    ids, previous, labels, index, shifts, visual = {}, {}, [], [], [], []
    for did, pos, speaker, target, group, present in rows:
        if (type(did) not in (str, int) or did == "" or type(pos) is not int or pos < 0
                or type(speaker) is not int or speaker < 0 or type(present) is not bool
                or type(target) is not int or not 0 <= target < classes):
            raise ValueError("invalid population fields")
        if pos != ids.setdefault(did, [len(ids), 0])[1]:
            raise ValueError("duplicate or out-of-order dialogue position")
        ids[did][1] += 1
        last = previous.get((did, speaker))
        if group != ("first" if last is None else "same" if last == target else "shift"):
            raise ValueError("inconsistent same-speaker transition")
        previous[did, speaker] = target
        index.append(ids[did][0])
        labels.append(target)
        shifts.append(group)
        visual.append(present)
    groups = {name: np.asarray(shifts) == name for name in ("first", "same", "shift")}
    groups.update(visual_present=np.asarray(visual), visual_absent=~np.asarray(visual))
    return np.asarray(labels), np.asarray(index), groups


def _counts(labels, predictions, index, classes):
    """Per-dialogue sufficient statistics, shared true totals and per-model predicted totals/TP."""
    width = (int(index.max()) + 1) * classes
    support = np.bincount(index * classes + labels, minlength=width).reshape(-1, classes)
    counts = np.empty((len(support), len(predictions), 2, classes), dtype=np.int64)
    for i, pred in enumerate(predictions):
        key = index * classes + pred
        counts[:, i, 0] = np.bincount(key, minlength=width).reshape(-1, classes)
        counts[:, i, 1] = np.bincount(key[pred == labels], minlength=width).reshape(-1, classes)
    return support, counts


def _scores(support, counts):
    """Recompute pooled WF1 and accuracy, including all utterances in each sampled conversation."""
    true = support[..., None, :]
    tp = counts[..., 1, :]
    f1 = 2.0 * tp / np.maximum(true + counts[..., 0, :], 1)
    total = true.sum(-1)
    return np.stack(((f1 * true).sum(-1) / total, tp.sum(-1) / total), axis=-1)


def _resample(support, counts, draws):
    """Use the same dialogue multiplicities across all runs, and swaps across the two tests."""
    d, models, _, k = counts.shape
    bootstrap = np.random.Generator(np.random.PCG64(SEED))
    randomization = np.random.Generator(np.random.PCG64(SEED + 1))
    contrasts = np.empty((draws, models - 1, 2))
    total = counts.sum(0)
    truth = support.sum(0)
    observed = _scores(truth, total)[:, 0]
    controls = slice(1, 1 + len(_FAMILY))
    threshold = np.abs(observed[0] - observed[controls])
    extreme = np.zeros(len(_FAMILY), dtype=np.int64)
    difference = counts[:, :1] - counts[:, controls]
    for start in range(0, draws, _BLOCK):
        n = min(_BLOCK, draws - start)
        sample = bootstrap.integers(d, size=(n, d))
        key = sample + d * np.arange(n)[:, None]
        weights = np.bincount(key.ravel(), minlength=n*d).reshape(n, d)
        pooled = (weights @ counts.reshape(d, -1)).reshape(n, models, 2, k)
        scores = _scores(weights @ support, pooled)
        contrasts[start:start+n] = scores[:, :1] - scores[:, 1:]

        # A swap moves the whole conversation's predicted totals and TP.
        swaps = randomization.integers(2, size=(n, d))
        moved = (swaps @ difference.reshape(d, -1)).reshape(n, len(_FAMILY), 2, k)
        delta = _scores(truth, total[0] - moved) - _scores(truth, total[controls] + moved)
        extreme += (np.abs(delta[..., 0]) >= threshold).sum(0)

    p = (extreme + 1) / (draws + 1)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return np.percentile(contrasts, [2.5, 97.5], axis=0), p, adjusted


def _paired(correct, trial):
    fixed = int((correct & ~trial).sum())
    broken = int((~correct & trial).sum())
    return dict(fixed=fixed, broken=broken, net_correct=fixed - broken)


def _subgroup(labels, predictions, members, classes):
    y = labels[members]
    if not len(y):
        return [dict(n=0, weighted_f1=None, accuracy=None, fixed=0, broken=0, net_correct=0)
                for _ in predictions[1:]]
    pred = predictions[:, members]
    support, counts = _counts(y, pred, np.zeros_like(y), classes)
    scores = _scores(support[0], counts[0])
    return [dict(n=len(y), weighted_f1=float(scores[0, 0] - score[0]),
                 accuracy=float(scores[0, 1] - score[1]), **_paired(pred[0] == y, trial == y))
            for trial, score in zip(pred[1:], scores[1:])]


def analyze(dataset, population, runs, *, tiny=False):
    """Return JSON-ready paired differences in fractions, frozen R16 shared minus each trial."""
    if dataset not in DATASETS or type(tiny) is not bool:
        raise ValueError("invalid dataset or tiny flag")
    if not {_REFERENCE, *_FAMILY} <= runs.keys():
        raise ValueError("missing frozen_shared, no_change or adjacent")
    classes = PLAN[dataset]["classes"]
    labels, index, groups = _population(population, classes)
    names = [_REFERENCE, *_FAMILY, *sorted(runs.keys() - {_REFERENCE, *_FAMILY})]
    results, predictions = {}, []
    for name in names:
        scores = np.asarray(runs[name])
        if (scores.shape != (len(labels), classes) or scores.dtype.kind not in "iuf"
                or not np.isfinite(scores).all()):
            raise ValueError(f"invalid paired logits for {name}")
        row = metrics(labels, scores, classes)
        if not np.isfinite(row["loss"]):
            raise ValueError(f"nonfinite loss for {name}")
        results[name] = dict(row, uar=float(np.mean(row["recall"])))
        predictions.append(scores.argmax(1))

    predictions = np.stack(predictions)
    support, counts = _counts(labels, predictions, index, classes)
    draws = 100 if tiny else 10_000
    intervals, p, adjusted = _resample(support, counts, draws)
    subgroups = {group: _subgroup(labels, predictions, members, classes) for group, members in groups.items()}
    ref = results[_REFERENCE]
    comparisons = {}
    for i, name in enumerate(names[1:]):
        row = results[name]
        item = dict(weighted_f1=ref["weighted_f1"] - row["weighted_f1"],
                    accuracy=ref["accuracy"] - row["accuracy"],
                    weighted_f1_ci95=intervals[:, i, 0].tolist(), accuracy_ci95=intervals[:, i, 1].tolist(),
                    groups={key: values[i] for key, values in subgroups.items()},
                    **_paired(predictions[0] == labels, predictions[i + 1] == labels))
        if name in _FAMILY:
            item.update(p_value=float(p[i]), p_holm=float(adjusted[i]))
        comparisons[name] = item
    procedure = dict(direction="frozen_shared minus trial", unit="dialogue", draws=draws,
                     bootstrap="paired percentile 95%", bootstrap_seed=SEED,
                     randomization="paired two-sided weighted-F1, Monte Carlo +1",
                     randomization_seed=SEED + 1, generator="PCG64", holm_family=list(_FAMILY),
                     fixed="reference correct, trial incorrect", broken="reference incorrect, trial correct")
    return dict(dataset=dataset, reference=_REFERENCE, n=len(labels), dialogues=len(support),
                procedure=procedure, metrics=results, comparisons=comparisons)
