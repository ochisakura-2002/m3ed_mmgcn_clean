"""Paired development-set analysis for the speaker-history controls (Python 3.9)."""

from collections import Counter
from hashlib import sha256
import json
import math
import random
from statistics import mean, stdev


LABELS = ("happy", "sad", "neutral", "angry", "excited", "frustrated")
CLASSES = range(len(LABELS))
ENDPOINTS = ("Best", "E30")
METRICS = ("correct", "accuracy", "weighted_f1", "macro_f1", "uar", "nll")
# Ordered [dialogue_id, position, utterance_id, speaker, true_label] from the
# previously archived development set. The same population is required in every arm.
DEV_SHA256 = "8910ba1839571d775e165cf8feaa65057a50d75e109e67d80450f0b9e82bc941"
DRAWS = 10000
DRAW_SEED = 20261220


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_scores(row):
    logits, probabilities = row.get("logits"), row.get("probabilities")
    for vector in (logits, probabilities):
        _require(isinstance(vector, (list, tuple)) and len(vector) == len(LABELS)
                 and all(type(x) in (int, float) and math.isfinite(x) for x in vector),
                 "expected six finite scores")
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = math.fsum(weights)
    _require(all(0 <= p <= 1 and math.isclose(p, w / total, rel_tol=2e-5, abs_tol=1e-7)
                 for p, w in zip(probabilities, weights))
             and abs(math.fsum(probabilities) - 1) <= 1e-6, "softmax mismatch")
    predicted = row["predicted_label"]
    _require(predicted == logits.index(peak) and probabilities[predicted] == max(probabilities),
             "argmax mismatch")
    # Stable even if the exported single-precision probability of the label is zero.
    nll = (peak - logits[row["true_label"]]) + math.log(total)
    _require(math.isfinite(nll), "non-finite negative log likelihood")
    return predicted, nll, tuple(logits), tuple(probabilities)


def _validate(rows, arms, seeds, formal):
    _require("speaker" in arms and len(arms) == len(set(arms))
             and (set(arms) <= {"speaker", "balanced", "parity", "transition"}
                 or set(arms) == {"speaker", "turn", "self_only", "original"}
                 or set(arms) == {"speaker", "recent", "product_dropout"}
                 or set(arms) == {"speaker", "mass", "prior"}
                 or set(arms) == {"speaker", "mass", "equal", "fixed", "agreement"}
                 or set(arms) == {"speaker", "mass", "prototype", "contrast", "neutral", "locked", "joint"}
                 or set(arms) == {"speaker", "prototype", "local", "single", "full", "stable"}
                 or set(arms) == {"speaker", "prototype", "margin", "gate", "utility", "full"}
                 or set(arms) == {"speaker", "prototype", "overlap", "static", "inertia", "relational", "full"}
                 or set(arms) == {"speaker", "prototype", "inertia", "plain", "change", "average", "stable", "joint", "full"}
                 or set(arms) == {"speaker", "prototype", "inertia", "change", "cool", "delta", "steady",
                                  "pooled", "bands", "split", "dual", "full"}
                 or set(arms) == {"speaker", "prototype", "inertia", "cool", "delta",
                                  "side", "shared", "shield", "merge", "guard", "full"}
                 or set(arms) == {"speaker", "reference"}), "invalid arms")
    _require(seeds and all(type(s) is int and s >= 0 for s in seeds)
             and len(seeds) == len(set(seeds)), "invalid seeds")
    groups = {(e, a, s): {} for e in ENDPOINTS for a in arms for s in seeds}
    epochs = {}
    for row in rows:
        _require(isinstance(row, dict) and all(type(row.get(k)) is int for k in (
            "seed", "epoch", "position", "speaker", "true_label", "predicted_label")),
            "missing or invalid integer fields")
        group = row.get("endpoint"), row.get("arm"), row["seed"]
        _require(group in groups, "unexpected endpoint, arm or seed")
        _require(0 < row["epoch"] == epochs.setdefault(group, row["epoch"]), "invalid or mixed epochs")
        did, uid = row.get("dialogue_id"), row.get("utterance_id")
        _require(all(isinstance(x, str) and x.strip() for x in (did, uid))
                 and row["position"] >= 0 and row["speaker"] in (0, 1)
                 and row["true_label"] in CLASSES and row["predicted_label"] in CLASSES,
                 "invalid utterance identity, speaker or label")
        key = (did, row["position"], uid, row["speaker"], row["true_label"])
        _require(key not in groups[group], "duplicate prediction")
        groups[group][key] = _check_scores(row)
    _require(epochs.keys() == groups.keys(), "missing prediction group")
    terminal = epochs["E30", "speaker", seeds[0]]
    _require((terminal == 30 or not formal) and all(
        value == terminal if group[0] == "E30" else value <= terminal
        for group, value in epochs.items()), "invalid endpoint epoch")
    reference = groups["Best", "speaker", seeds[0]]
    _require(all(group.keys() == reference.keys() for group in groups.values()),
             "development populations differ")
    keys = sorted(reference)
    _require(len({key[2] for key in keys}) == len(keys), "repeated utterance ID")
    sizes = Counter()
    for did, pos, *_ in keys:
        _require(sizes[did] == pos, "duplicate or missing dialogue position")
        sizes[did] += 1
    digest = sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    if formal:
        _require((len(sizes), len(keys), digest) == (20, 980, DEV_SHA256),
                 "unexpected formal development population")
    for a in arms:
        for s in seeds:
            if epochs["Best", a, s] == terminal:
                _require(groups["Best", a, s] == groups["E30", a, s],
                         "same checkpoint gave different predictions")
    return groups, epochs, keys, sizes, digest


def _score(group, keys, epoch):
    matrix = [[0] * len(LABELS) for _ in CLASSES]
    for k in keys:
        matrix[k[-1]][group[k][0]] += 1
    support = list(map(sum, matrix))
    predicted = list(map(sum, zip(*matrix)))
    tp = [matrix[i][i] for i in CLASSES]
    f1 = [2 * tp[i] / max(1, support[i] + predicted[i]) for i in CLASSES]
    return {"epoch": epoch, "confusion_matrix": matrix, "correct": sum(tp),
            "accuracy": sum(tp) / len(keys),
            "weighted_f1": math.fsum(f1[i] * support[i] for i in CLASSES) / len(keys),
            "macro_f1": mean(f1), "uar": mean(tp[i] / max(1, support[i]) for i in CLASSES),
            "nll": math.fsum(group[k][1] for k in keys) / len(keys)}


def _aggregate(by_seed, fields):
    stats = {}
    for name in fields:
        values = [row[name] for row in by_seed.values()]
        stats[name] = None if all(x is None for x in values) else {
            "mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None}
    return {"by_seed": by_seed, "across_seeds": stats}


def _speaker_groups(keys):
    # Gold labels are accessed only in this offline descriptive analysis.
    previous = {}
    strata = {"first": [], "unchanged": [], "changed": []}
    for key in keys:
        dialogue, _, _, speaker, label = key
        prior = previous.get((dialogue, speaker))
        name = "first" if prior is None else "unchanged" if label == prior else "changed"
        strata[name].append((key, prior))
        previous[dialogue, speaker] = label
    return strata


def _history_counts(groups, strata, endpoint, arm, seeds):
    result = {}
    for name, items in strata.items():
        counts = {}
        for seed in seeds:
            group = groups[endpoint, arm, seed]
            errors = repeats = 0
            for key, prior in items:
                predicted = group[key][0]
                if predicted != key[-1]:
                    errors += 1
                    repeats += predicted == prior
            counts[str(seed)] = {"utterances": len(items), "correct": len(items) - errors,
                                 "errors": errors,
                                 "errors_predicting_previous_true_label": None if name == "first" else repeats}
        result[name] = _aggregate(counts, counts[str(seeds[0])])
    return result


def _contrast(groups, keys, scores, endpoint, control, seeds):
    paired, net = {}, Counter()
    for s in seeds:
        trial, base = groups[endpoint, "speaker", s], groups[endpoint, control, s]
        rescue = damage = 0
        for key in keys:
            diff = int(trial[key][0] == key[-1]) - int(base[key][0] == key[-1])
            rescue += diff > 0
            damage += diff < 0
            net[key[0]] += diff
        a = scores["speaker"]["by_seed"][str(s)]
        b = scores[control]["by_seed"][str(s)]
        delta = {m: a[m] - b[m] for m in METRICS}
        _require(delta["correct"] == rescue - damage, "paired count mismatch")
        paired[str(s)] = dict(delta, rescue=rescue, damage=damage)
    result = _aggregate(paired, METRICS + ("rescue", "damage"))
    result["difference_direction"] = f"speaker minus {control}"
    result["net_correct_by_dialogue_summed_over_seeds"] = dict(net)
    return result


def _intervals(contrasts, sizes, n_seeds):
    # Draw each cluster once for every comparison and seed. Repeated dialogues
    # contribute all their turns each time, so the denominator varies by draw.
    rng = random.Random(DRAW_SEED)
    lengths = list(sizes.values())
    vectors = [[row["net_correct_by_dialogue_summed_over_seeds"][d] for d in sizes]
               for row in contrasts]
    distributions = [[] for _ in contrasts]
    for _ in range(DRAWS):
        draw = rng.choices(range(len(lengths)), k=len(lengths))
        denominator = n_seeds * sum(lengths[i] for i in draw)
        for values, dist in zip(vectors, distributions):
            dist.append(sum(values[i] for i in draw) / denominator)
    for row, dist in zip(contrasts, distributions):
        dist.sort()
        row["accuracy_interval_95"] = [dist[math.ceil(q * DRAWS) - 1] for q in (0.025, 0.975)]
    return {"method": "paired dialogue cluster bootstrap, nearest-rank percentiles",
            "draws": DRAWS, "random_seed": DRAW_SEED, "dialogue_order": list(sizes),
            "scope": "Utterance accuracy difference averaged over fixed paired seeds. "
                     "One common dialogue resample per draw across seeds, endpoints and controls. "
                     "Conditional on the development dialogues and selected checkpoints. "
                     "Intervals exclude seed selection, retraining and test-set uncertainty."}


def summarize(rows, arms, seeds, *, formal=True):
    """Recompute metrics and speaker-minus-control contrasts from aligned predictions."""
    arms, seeds = list(arms), list(seeds)
    groups, epochs, keys, sizes, digest = _validate(rows, arms, seeds, formal)
    endpoints, contrasts = {}, []
    strata = _speaker_groups(keys)
    for e in ENDPOINTS:
        scores = {a: _aggregate({
            str(s): _score(groups[e, a, s], keys, epochs[e, a, s]) for s in seeds
        }, METRICS) for a in arms}
        for arm in arms:
            scores[arm]["offline_speaker_history"] = _history_counts(groups, strata, e, arm, seeds)
        deltas = {a: _contrast(groups, keys, scores, e, a, seeds) for a in arms if a != "speaker"}
        contrasts.extend(deltas.values())
        endpoints[e] = {"arms": scores, "speaker_minus_control": deltas}
    return {"formal": formal, "seeds": seeds, "labels": list(LABELS),
            "utterances": len(keys), "dialogues": len(sizes), "population_sha256": digest,
            "conventions": "Confusion rows are true labels. Rates are fractions. "
                           "Undefined class scores count as zero. Negative log likelihood uses natural logs. "
                           "All differences subtract the compared arm from the original speaker model. "
                           "Negative accuracy or F1 differences favor the compared arm. "
                           "Positive negative-log-likelihood differences favor the compared arm. "
                           "Rescue means only the speaker model is correct. Damage means only the compared arm is correct.",
            "offline_speaker_history_scope": "Descriptive counts grouped by the previous true label "
                                             "of the same real speaker in the same dialogue. "
                                             "Previous-label errors are undefined for first turns and "
                                             "necessarily zero when the label is unchanged.",
            "endpoints": endpoints, "bootstrap": _intervals(contrasts, sizes, len(seeds))}
