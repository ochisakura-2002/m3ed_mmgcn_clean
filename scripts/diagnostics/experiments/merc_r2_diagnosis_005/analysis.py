"""Paired OOF inference and preregistered interpretation."""

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

from . import LABELS, SESSIONS

COMPARISONS = {"raw": ("T1024", "TAV2948"), "private": ("pT160", "pTAV320"),
               "private_vs_full": ("FULL", "pTAV320")}
PAIRS = (("hap", "exc"), ("ang", "fru"), ("neu", "fru"))
METRICS = ("acc_pp", "weighted_f1_pp")
K = len(LABELS)


def confusion(gold, predicted):
    return np.bincount(K * gold + predicted, minlength=K * K).reshape(K, K)


def rates(matrix):
    support = matrix.sum(axis=-1)
    correct = np.diagonal(matrix, axis1=-2, axis2=-1)
    denom = support + matrix.sum(axis=-2)
    f1 = np.divide(2.0 * correct, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    return 100 * np.stack((correct.sum(-1), (support * f1).sum(-1)), axis=-1) / support.sum(-1)[..., None]


def metric_row(gold, predicted):
    if not len(gold):
        return {"support": 0, "acc_pp": None, "weighted_f1_pp": None, "reason": "empty_population"}
    matrix = confusion(gold, predicted)
    return {**dict(zip(METRICS, rates(matrix).tolist())), "support": len(gold),
            "correct": int(np.trace(matrix)), "class_support": matrix.sum(1).tolist(),
            "class_correct": matrix.diagonal().tolist(), "confusion": matrix.tolist()}


def migration(before, after, picks, identical=None):
    before, after = before[picks], after[picks]
    repair = int((~before & after).sum())
    damage = int((before & ~after).sum())
    n = len(before)
    return {"n": n, "both_correct": int((before & after).sum()), "both_wrong": int((~before & ~after).sum()),
            "repair": repair, "damage": damage, "net": repair - damage,
            "prediction_agree": int(identical[picks].sum()) if identical is not None else None,
            "net_pp": 100 * (repair - damage) / n if n else None,
            "reason": None if n else "empty_population"}


def pair_scores(gold, logits, pair, low_support):
    first, second = map(LABELS.index, pair)
    keep = (gold == first) | (gold == second)
    true_positive = gold[keep] == first
    pos, neg = int(true_positive.sum()), int((~true_positive).sum())
    margin = logits[keep, first] - logits[keep, second]
    ranks = rankdata(margin, method="average")
    # All preregistered first classes precede the second in canonical order.
    predicted_positive = (margin > 0) | ((margin == 0) & (first < second))
    return {"support_first": pos, "support_second": neg, "low_support": min(pos, neg) < low_support,
            "auroc_pp": 100 * (float(ranks[true_positive].sum()) - pos * (pos + 1) / 2) / (pos * neg)
            if pos and neg else None,
            "binary_acc_pp": 100 * float((predicted_positive == true_positive).mean()) if pos + neg else None,
            "auroc_reason": None if pos and neg else "missing_class",
            "binary_acc_reason": None if pos + neg else "empty_population"}


def subtract(a, b):
    return None if a is None or b is None else a - b


def scope(gold, logits, predictions, picks, low_support):
    truth = gold[picks]
    scores = {arm: metric_row(truth, x[picks]) for arm, x in predictions.items()}
    correct = {arm: (x == gold) for arm, x in predictions.items()}
    full_wrong = ~correct["FULL"]
    deltas, migrations = {}, {}
    for name, (base, extended) in COMPARISONS.items():
        before, after = correct[base], correct[extended]
        identical = predictions[base] == predictions[extended]
        deltas[name] = {m: subtract(scores[extended][m], scores[base][m]) for m in METRICS}
        result = migration(before, after, picks, identical)
        if len(picks) and not np.isclose(result["net_pp"], deltas[name]["acc_pp"], atol=1e-10):
            raise ValueError("paired repair-damage identity failed")
        migrations[name] = {"all": result}
        if name != "private_vs_full":
            migrations[name].update(
                full_wrong=migration(before, after, picks[full_wrong[picks]], identical),
                full_correct=migration(before, after, picks[~full_wrong[picks]], identical))
    deltas["G"] = {m: subtract(deltas["raw"][m], deltas["private"][m]) for m in METRICS}
    raw_state = correct["T1024"].astype(int) * 2 + correct["TAV2948"]
    private_state = correct["pT160"].astype(int) * 2 + correct["pTAV320"]
    joint = np.bincount((4 * raw_state + private_state)[picks], minlength=16).reshape(4, 4)
    pairs = {}
    for pair in PAIRS:
        estimates = {arm: pair_scores(truth, x[picks], pair, low_support) for arm, x in logits.items()}
        contrast = {name: {m: subtract(estimates[extended][m], estimates[base][m])
                           for m in ("auroc_pp", "binary_acc_pp")}
                    for name, (base, extended) in COMPARISONS.items()}
        first, second = map(LABELS.index, pair)
        selected = picks[(truth == first) | (truth == second)]

        def pair_correct(arm):
            margins = logits[arm][selected, first] - logits[arm][selected, second]
            return np.where(margins >= 0, first, second) == gold[selected]

        full_binary, private_binary = pair_correct("FULL"), pair_correct("pTAV320")
        pairs["/".join(pair)] = {
            "arms": estimates, "deltas_pp": contrast,
            "full_misranked_repaired_by_pTAV": int((~full_binary & private_binary).sum()),
            "full_misranked": int((~full_binary).sum()),
            "full_binary_to_pTAV_binary": migration(full_binary, private_binary, np.arange(len(selected))),
        }
    return {"arms": scores, "deltas_pp": deltas, "migrations": migrations, "class_pairs": pairs,
            "joint_raw_private_migrations": {"order": ["both_wrong", "repair", "damage", "both_correct"],
                                             "counts": joint.tolist(),
                                             "both_text_correct": int(joint[2:, 2:].sum())}}


def bootstrap_indices(rows, seed, count):
    groups = {s: defaultdict(list) for s in SESSIONS}
    for index, row in enumerate(rows):
        groups[row["session"]][row["dialogue_id"]].append(index)
    indices, draws = [], []
    rng = np.random.Generator(np.random.PCG64(seed))
    for session in SESSIONS:
        dialogues = list(groups[session].values())
        if not dialogues:
            raise ValueError("bootstrap requires all four Sessions")
        indices.extend(np.array(turns) for turns in dialogues)
        draws.append(rng.integers(len(dialogues), size=(count, len(dialogues)), dtype=np.int64))
    return indices, draws


def bootstrap(rows, gold, predictions, settings):
    indices, draws = bootstrap_indices(rows, settings["seed"], settings["resamples"])
    # Summing dialogue-level confusion matrices is equivalent to repeating every turn
    # in a sampled dialogue in the same shared sample for every readout and FULL.
    names = tuple(predictions)
    dialogue_matrices = np.array([[confusion(gold[index], predictions[arm][index])
                                   for arm in names] for index in indices])
    private_delta = ((predictions["pTAV320"] == gold).astype(int) - (predictions["pT160"] == gold))
    full_wrong = predictions["FULL"] != gold
    dialogue_full = np.array([[int(private_delta[index][full_wrong[index]].sum()), int(full_wrong[index].sum())]
                              for index in indices])
    matrices, full_counts = [], []
    offset = 0
    for draw in draws:
        matrices.append(dialogue_matrices[draw + offset].sum(axis=1))
        full_counts.append(dialogue_full[draw + offset].sum(axis=1))
        offset += draw.shape[1]
    pooled = rates(np.sum(matrices, axis=0))
    equal = np.mean([rates(matrix) for matrix in matrices], axis=0)
    boot = {}
    for prefix, estimates in (("pooled", pooled), ("session_equal", equal)):
        raw = estimates[:, names.index("TAV2948")] - estimates[:, names.index("T1024")]
        private = estimates[:, names.index("pTAV320")] - estimates[:, names.index("pT160")]
        versus = estimates[:, names.index("pTAV320")] - estimates[:, names.index("FULL")]
        for key, values in (("raw", raw), ("private", private), ("G", raw - private), ("private_vs_full", versus)):
            for j, metric in enumerate(METRICS):
                boot[f"{prefix}.{key}.{metric}"] = values[:, j]
    net, denom = np.sum(full_counts, axis=0).T
    boot["pooled.private_on_full_wrong.net_pp"] = np.divide(
        100.0 * net, denom, out=np.full(len(net), np.nan), where=denom != 0)
    summary, samples = {}, {}
    for key, values in boot.items():
        valid = np.isfinite(values)
        summary[key] = {"interval_pp": np.percentile(values[valid], [2.5, 97.5]).tolist() if valid.any() else None,
                        "valid": int(valid.sum()), "invalid": int((~valid).sum()),
                        "invalid_reason": "zero_full_wrong_denominator" if not valid.all() else None}
        samples[key] = [float(value) if ok else None for value, ok in zip(values, valid)]
    # Archive fixed dialogue order and the common draw fingerprint for independent replay.
    return {"method": "session_stratified_dialogue_percentile", "rng": "PCG64", **settings,
            "draw_sha256": json_identity([draw.tolist() for draw in draws]),
            "dialogue_order": {s: list(dict.fromkeys(r["dialogue_id"] for r in rows if r["session"] == s))
                               for s in SESSIONS}, "summary": summary, "samples_pp": samples}


def summarize(rows, logits, visibility, cfg):
    ids = [r["utterance_id"] for r in rows]
    sessions = np.array([r["session"] for r in rows])
    if (len(ids) != len(set(ids)) or set(sessions) != set(SESSIONS)
            or set(logits) != (set(cfg["arms"]) | {"FULL"})
            or any(x.shape != (len(ids), K) or not np.isfinite(x).all() for x in logits.values())
            or visibility.shape != (len(ids), 3) or visibility.dtype != bool):
        raise ValueError("invalid, duplicate or incomplete aligned OOF population")
    gold = np.array([r["gold"] for r in rows], dtype=np.int64)
    if not set(gold) <= set(range(K)):
        raise ValueError("OOF gold is outside the frozen label order")
    preds = {arm: x.argmax(1) for arm, x in logits.items()}
    folds = {s: scope(gold, logits, preds, np.flatnonzero(sessions == s), cfg["low_support"]) for s in SESSIONS}

    def equal(fold_names):
        return {arm: {m: float(np.mean([folds[s]["arms"][arm][m] for s in fold_names])) for m in METRICS}
                for arm in preds}

    def deltas(arms):
        result = {key: {m: arms[b][m] - arms[a][m] for m in METRICS} for key, (a, b) in COMPARISONS.items()}
        return {**result, "G": {m: result["raw"][m] - result["private"][m] for m in METRICS}}

    weighted_auc = {}
    for pair in ("/".join(p) for p in PAIRS):
        weighted_auc[pair] = {}
        for arm in preds:
            values = [folds[s]["class_pairs"][pair]["arms"][arm] for s in SESSIONS]
            usable = [v for v in values if v["auroc_pp"] is not None]
            weights = [v["support_first"] * v["support_second"] for v in usable]
            weighted_auc[pair][arm] = {"auroc_pp": float(np.average([v["auroc_pp"] for v in usable], weights=weights))
                                       if usable else None, "folds_valid": len(usable), "cross_pairs": sum(weights)}
        weighted_auc[pair]["deltas_pp"] = {
            key: subtract(weighted_auc[pair][b]["auroc_pp"], weighted_auc[pair][a]["auroc_pp"])
            for key, (a, b) in COMPARISONS.items()}
    pooled = scope(gold, logits, preds, np.arange(len(gold)), cfg["low_support"])
    # Preserve class-level migrations so the overlap and the harm remain auditable.
    class_migrations = {}
    for i, label in enumerate(LABELS):
        picks = np.flatnonzero(gold == i)
        class_migrations[label] = {
            name: migration(preds[a] == gold, preds[b] == gold, picks, preds[a] == preds[b])
            for name, (a, b) in COMPARISONS.items()}
    all_available = visibility.all(1)
    complete = None
    if not all_available.all():
        complete = {name: scope(gold, logits, preds, np.flatnonzero(picks), cfg["low_support"])
                    for name, picks in {"pooled": all_available, **{s: all_available & (sessions == s)
                                                                     for s in SESSIONS}}.items()}
    arms_equal = equal(SESSIONS)
    return {"folds": folds, "pooled": pooled, "session_equal": {"arms": arms_equal, "deltas_pp": deltas(arms_equal)},
            "leave_one_session": {s: {
                "pooled_deltas_pp": scope(gold, logits, preds, np.flatnonzero(sessions != s), cfg["low_support"])["deltas_pp"],
                "session_equal_deltas_pp": deltas(equal([f for f in SESSIONS if f != s]))} for s in SESSIONS},
            "class_migrations": class_migrations, "within_fold_weighted_auroc": weighted_auc,
            "all_modalities_available": complete, "bootstrap": bootstrap(rows, gold, preds, cfg["bootstrap"])}


def diagnostics(result, thresholds):
    folds, pooled = result["folds"], result["pooled"]
    intervals = result["bootstrap"]["summary"]

    def interval(name, metric):
        return intervals[f"pooled.{name}.{metric}"]["interval_pp"]

    def positive(bounds):
        return bounds is not None and bounds[0] > 0

    def equivalence(bounds):
        return bounds is not None and -thresholds["small"] <= bounds[0] <= bounds[1] <= thresholds["small"]

    tests = {}
    for name in ("raw", "private", "G"):
        delta = pooled["deltas_pp"][name]
        directions = {s: folds[s]["deltas_pp"][name]["weighted_f1_pp"] for s in SESSIONS}
        wf1_positive = (delta["weighted_f1_pp"] >= thresholds["stable"] and
                        positive(interval(name, "weighted_f1_pp")) and sum(x > 0 for x in directions.values()) >= 3)
        stable = wf1_positive
        if name != "G":
            stable = stable and delta["acc_pp"] > 0 and pooled["migrations"][name]["all"]["net"] > 0
        tests[name] = {"stable_positive": stable, "session_wf1_pp": directions,
                       "small_interval": all(equivalence(interval(name, m)) for m in METRICS)}
    repetitions = {}
    for name in ("raw", "private"):
        repetitions[name] = {}
        for pair in ("/".join(p) for p in PAIRS):
            supported = {s: folds[s]["class_pairs"][pair]["deltas_pp"][name]["auroc_pp"] for s in SESSIONS
                         if not folds[s]["class_pairs"][pair]["arms"][COMPARISONS[name][0]]["low_support"]}
            positive_sessions = [s for s, value in supported.items() if value >= thresholds["class_pair"]]
            repetitions[name][pair] = {"qualified_sessions": supported, "positive_sessions": positive_sessions,
                                       "local_signal": len(positive_sessions) >= 3}
    directions = {s: folds[s]["migrations"]["private"]["full_wrong"]["net_pp"] for s in SESSIONS}
    bounds = interval("private_on_full_wrong", "net_pp")
    direct = pooled["migrations"]["private_vs_full"]["all"]
    text = {}
    for name, (base, _) in COMPARISONS.items():
        if name != "private_vs_full":
            text[base] = {k: pooled["arms"][base][k] for k in (*METRICS, "correct", "support")}
    joint = np.asarray(pooled["joint_raw_private_migrations"]["counts"])
    return {"thresholds": tests, "class_pair_repetitions": repetitions,
            "text_baselines": text,
            "paired_populations": {"both_text_correct": int(joint[2:, 2:].sum()),
                                   "shared_repairs": int(joint[1, 1]), "shared_damages": int(joint[2, 2]),
                                   "raw_repair_private_damage": int(joint[1, 2]),
                                   "raw_damage_private_repair": int(joint[2, 1])},
            "full_wrong": {"session_net_pp": directions, "interval_pp": bounds,
                           "supports": positive(bounds) and sum(v is not None and v > 0 for v in directions.values()) >= 3},
            "pTAV_against_FULL": {**direct, "acc_interval_pp": interval("private_vs_full", "acc_pp"),
                                  "net_direction": "positive" if direct["net"] > 0
                                  else "negative" if direct["net"] < 0 else "balanced"}}


def needs_sensitivity(primary):
    t = primary["thresholds"]
    return not (t["raw"]["stable_positive"] and t["private"]["stable_positive"]) or t["G"]["stable_positive"]


def adjudicate(primary, sensitivity):
    if (sensitivity is not None) != needs_sensitivity(primary):
        raise ValueError("capacity sensitivity branch does not match the predeclared trigger")

    def flags(branch):
        return [phase["thresholds"][branch] for phase in (primary, sensitivity) if phase is not None]

    def stable(branch):
        return all(f["stable_positive"] for f in flags(branch))

    def small(branch):
        return sensitivity is not None and all(f["small_interval"] for f in flags(branch))

    local_signal = any(pair["local_signal"] for phase in (primary, sensitivity) if phase is not None
                       for branch in phase["class_pair_repetitions"].values() for pair in branch.values())
    h1 = small("raw") and small("private") and not local_signal
    h2 = stable("raw") and small("private") and stable("G")
    h3 = stable("private") and all(phase["full_wrong"]["supports"]
                                    for phase in (primary, sensitivity) if phase is not None)
    verdicts = {"H1": h1, "H2": h2, "H3": h3}
    mixed = stable("raw") and stable("private") and stable("G")
    return {"supported": verdicts,
            "status": "MIXED_OR_LOCAL" if mixed or (local_signal and not any(verdicts.values()))
            else "SUPPORTED_WITHIN_PROBE" if any(verdicts.values()) else "UNRESOLVED",
            "sensitivity_triggered": sensitivity is not None, "local_class_pair_signal": local_signal,
            "mixed_raw_and_private_gains_with_gap": mixed,
            "interpretation": [
                "G measures the contrast of conditional readout increments. Review T1024 and pT160 scores, "
                "6d+5 coordinates, fitted weight norms and sensitivity to regularization, "
                "both-text-correct counts, joint repairs/damages, "
                "and class and Session heterogeneity before attributing changes to the private encoding.",
                "Read FULL-wrong net repair together with the FULL-to-pTAV correctness table. "
                "Repairs on FULL errors establish local complementarity under the gate; losses on FULL-correct "
                "turns can offset them in the direct whole-population comparison.",
                "Intervals condition on the observed four held-out Sessions and fixed supplied features, "
                "including any upstream provenance limitations. Protocol A promotion criteria are unchanged.",
            ]}
