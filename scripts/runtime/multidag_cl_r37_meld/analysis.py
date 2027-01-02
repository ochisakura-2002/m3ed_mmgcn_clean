"""Same-seed Dev probability mixtures from saved logits. Never pool different seeds."""
from collections import defaultdict
from statistics import mean

import torch

from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r35 import analysis as r35
from scripts.runtime.multidag_cl_r36 import analysis as r36

ORDER = (*r35.TEXT, "long192", "shared")
CONTROLS = {"mix_a": [10, 25, 50, 0, 15], "mix_b": [0, 25, 60, 0, 15], "long192": [0, 0, 0, 100, 0]}
MIXES = {"a_long": [10, 25, 0, 50, 15], "b_long": [0, 25, 0, 60, 15], "b_dual": [0, 25, 30, 30, 15]}
OWN = {"a_long": "mix_a", "b_long": "mix_b", "b_dual": "mix_b"}
BASES = ("mix_a", "mix_b")
PAIRS = [(m, ref) for m in MIXES for ref in CONTROLS] + [("long192", ref) for ref in BASES]


def _meta(mode):
    if mode in CONTROLS:
        return r36._meta("text" if mode == "long192" else "fusion", mode)
    return dict(dataset="meld", split="Dev", stage="fusion", mode=mode,
                source="r37_probability_fusion", role="candidate")


def mixture(weights, probs, logs, labels):
    """Compute the arithmetic mixture and its CE without underflow for tiny target mass."""
    active = [(m, w) for m, w in zip(ORDER, weights) if w]
    prob = sum(probs[m]*w for m, w in active)/100
    peak = torch.stack([logs[m] for m, _ in active]).amax(0)
    target = peak + (sum((logs[m]-peak).exp()*w for m, w in active)/100).log()
    rates, classes, matrix = r35._score(("mix",), {"mix": prob}, {"mix": target}, labels)
    return prob.argmax(1), rates, classes, matrix


@torch.no_grad()
def evaluate(records, shared, labels, endpoint, *, controls, tiny=False):
    """Evaluate controls before candidates. Return private predictions for paired statistics."""
    require(endpoint in ("best", "last"), "unknown endpoint")
    require(set(records) == {(m, s) for m in ORDER[:-1] for s in shared}, "unexpected Dev score inventory")
    raw = {k: torch.tensor(r[endpoint], dtype=torch.float64) for k, r in records.items()}
    seeds = r35._validate({k: z for k, z in raw.items() if k[0] in r35.TEXT}, shared, labels, tiny)
    results = {}
    for seed in seeds:
        z = {m: raw[m, seed] for m in ORDER[:-1]}
        z["shared"] = shared[seed].double()
        require(z["long192"].shape == (len(labels), len(r35.LABELS)) and torch.isfinite(z["long192"]).all(),
                "invalid long192 Dev logits")
        probs = {m: v.softmax(1) for m, v in z.items()}
        logs = {m: v.log_softmax(1).gather(1, labels[:, None]).squeeze(1) for m, v in z.items()}
        for mode, weights in (CONTROLS if controls else MIXES).items():
            # The pure long192 control is a single model, with no rounding from a weighted sum.
            if mode == "long192":
                result = (probs[mode].argmax(1), *r35._score((mode,), probs, logs, labels))
            else:
                result = mixture(weights, probs, logs, labels)
            results[mode, seed] = result
    return results


def per_seed(mode, seed, result, n):
    _, rates, classes, _ = result
    return dict(_meta(mode), seed=seed, n=n, correct=sum(r["tp"] for r in classes),
                **{k: float(v) for k, v in rates.items()}, **r35._thresholds(rates["weighted_f1_pct"]))


def _strata(out, predictions, seed, labels):
    """Cross-tabulate dual mistakes and the two directions of complementarity."""
    for ref in BASES:
        ref_ok = predictions[ref] == labels
        long_ok = predictions["long192"] == labels
        for a in (0, 1):
            for b in (0, 1):
                mask = (ref_ok == a) & (long_ok == b)
                n = int(mask.sum())
                for mode in MIXES:
                    correct = int(((predictions[mode] == labels) & mask).sum())
                    out.append(dict(_meta(mode), seed=seed, reference=ref, reference_correct=a,
                                    long192_correct=b, n=n, candidate_correct=correct, candidate_wrong=n-correct))


def _aggregate(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        key = tuple((k, v) for k, v in row.items() if k not in fields and k != "seed")
        groups[key].append(row)
    return [dict(key, n_seeds=len(g), **r35._summary(g, fields)) for key, g in groups.items()]


def tables(results, seeds, labels):
    names = ("per_seed", "summary", "paired", "classwise", "classwise_paired", "confusion",
             "neutral", "transitions", "strata")
    out = {k: [] for k in names}
    rates = {k: r[1] for k, r in results.items()}
    for seed in seeds:
        predictions = {}
        for mode in (*CONTROLS, *MIXES):
            item = results[mode, seed]
            pred, _, by_class, matrix = item
            predictions[mode] = pred
            detail = per_seed(mode, seed, item, len(labels))
            meta = dict(_meta(mode), seed=seed)
            out["per_seed"].append(detail)
            neutral = by_class[0]
            out["neutral"].append(dict(meta, n=len(labels), true_neutral=neutral["support"],
                                       pred_neutral=neutral["predicted"], neutral_correct=neutral["tp"],
                                       nonneutral_correct=detail["correct"]-neutral["tp"],
                                       nonneutral_to_neutral=neutral["predicted"]-neutral["tp"],
                                       neutral_to_nonneutral=neutral["support"]-neutral["tp"]))
            for i, row in enumerate(by_class):
                out["classwise"].append(dict(meta, **row))
                for j, n in enumerate(matrix[i]):
                    out["confusion"].append(dict(meta, true_id=i, pred_id=j, count=n))
        for mode, ref in PAIRS:
            meta = dict(_meta(mode), seed=seed, reference=ref)
            changes = r36._changes(predictions[mode], predictions[ref], labels)
            out["transitions"].append(dict(meta, **changes))
            for c, name in enumerate(r35.LABELS):
                now, prev = [results[m, seed][2][c] for m in (mode, ref)]
                out["classwise_paired"].append(dict(meta, class_id=c, emotion=name, support=now["support"],
                                                    delta_recall_pp=now["recall_pct"]-prev["recall_pct"],
                                                    delta_f1_pp=now["f1_pct"]-prev["f1_pct"],
                                                    delta_correct=now["tp"]-prev["tp"]))
        _strata(out["strata"], predictions, seed, labels)
    for mode in (*CONTROLS, *MIXES):
        rows = [rates[mode, s] for s in seeds]
        wf = [r["weighted_f1_pct"] for r in rows]
        out["summary"].append(dict(_meta(mode), n_seeds=len(seeds), n=len(labels),
                                   **r35._summary(rows, r35.METRICS), **r35._thresholds(mean(wf)),
                                   seeds_ge_64=sum(v >= 64 for v in wf), seeds_ge_68=sum(v >= 68 for v in wf)))
    for mode, ref in PAIRS:
        meta = dict(_meta(mode), reference=ref, vs_a=int(mode in MIXES and ref == "mix_a"),
                    vs_own_recipe=int(OWN.get(mode) == ref))
        r36._paired(out["paired"], meta, rates, seeds)
    for name, fields in (
        ("classwise", r35.CLASS_METRICS),
        ("classwise_paired", ("delta_recall_pp", "delta_f1_pp", "delta_correct")),
        ("confusion", ("count",)),
        ("neutral", ("pred_neutral", "neutral_correct", "nonneutral_correct", "nonneutral_to_neutral",
                     "neutral_to_nonneutral")),
        ("transitions", ("both_correct", "both_wrong", "wrong_to_correct", "correct_to_wrong",
                         "changed_wrong_label", "nonneutral_to_neutral_errors_added",
                         "nonneutral_to_neutral_errors_removed")),
        ("strata", ("n", "candidate_correct", "candidate_wrong")),
    ):
        out[name+"_summary"] = _aggregate(out[name], fields)
    # Preserve historical metadata for checking, relabel controls only on export.
    for rows in out.values():
        for row in rows:
            if row["mode"] in CONTROLS:
                row["role"] = "r36_control"
    return out
