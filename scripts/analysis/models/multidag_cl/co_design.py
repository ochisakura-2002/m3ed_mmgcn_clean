"""Paired, plot-ready Protocol A analysis from the committed endpoints."""

import csv
import io
from itertools import combinations

import numpy as np

from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import classification_report

ARMS = ("AB", "A", "B", "S+B", "A+U")
ENDPOINTS = ("Best", "E30")
EDGES = tuple(combinations(range(6), 2))
FOCAL = {(3, 5), (0, 4), (2, 5)}
METRICS = ("accuracy", "weighted_f1")
CONTRASTS = {
    "A-V1": {"A": 1, "V1": -1}, "B-V1": {"B": 1, "V1": -1},
    "AB-A": {"AB": 1, "A": -1}, "AB-B": {"AB": 1, "B": -1},
    "AB-V1": {"AB": 1, "V1": -1},
    "I_AB": {"AB": 1, "A": -1, "B": -1, "V1": 1},
    "AB-(S+B)": {"AB": 1, "S+B": -1}, "AB-(A+U)": {"AB": 1, "A+U": -1},
}


def evaluate_endpoint(report):
    rows = report["predictions"]
    expected = [(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in rows]
    recomputed, calibration, _, _ = _endpoint(rows, expected, report["metrics"]["loss"])
    if any(value != recomputed["metrics"][k] for k, value in report["metrics"].items()):
        raise ValueError("committed endpoint metrics do not reproduce")
    return {**recomputed, "calibration": calibration}


def performance_gate(result):
    metrics = evaluate_endpoint(result["Best"])["metrics"]
    rows = result["Best"]["predictions"]
    correct = sum(r["true_label"] == r["predicted_label"] for r in rows)
    return {"pass": len(rows) == 980 and correct >= 701 and metrics["weighted_f1"] >= 0.7109162689688828,
            "correct": correct, "targets": len(rows), "ideal_accuracy": len(rows) == 980 and correct >= 706,
            **{m: metrics[m] for m in METRICS}}


def group_scores(confusion):
    gold, predicted = confusion.sum(-1), confusion.sum(-2)
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    f1 = np.divide(2 * correct, gold + predicted, where=gold + predicted > 0, out=np.zeros_like(gold, dtype=float))
    total = gold.sum(-1)
    return np.stack((correct.sum(-1) / total, (f1 * gold).sum(-1) / total), axis=-1)


def contrasts(ids, y, predictions, *, repetitions=10000):
    dialogue_order = list(dict.fromkeys(row[0] for row in ids))
    slots = {did: i for i, did in enumerate(dialogue_order)}
    dialogue = [slots[row[0]] for row in ids]
    n = len(slots)
    indices = np.random.default_rng(100).integers(n, size=(repetitions, n))
    draws = np.zeros((repetitions, n), dtype=np.int64)
    np.add.at(draws, (np.arange(repetitions)[:, None], indices), 1)
    scores, paired, leave = {}, {}, {}
    for arm, picked in predictions.items():
        cm = np.zeros((n, 6, 6), dtype=np.int64)
        np.add.at(cm, (dialogue, y, picked), 1)
        total = cm.sum(0)
        scores[arm] = group_scores(total)
        paired[arm] = group_scores((draws @ cm.reshape(n, 36)).reshape(-1, 6, 6))
        leave[arm] = group_scores(total - cm) if n > 1 else None
    statistics = {}
    for name, weights in CONTRASTS.items():
        if not set(weights) <= set(predictions):
            continue
        values = sum(weight * scores[arm] for arm, weight in weights.items())
        intervals = np.quantile(sum(weight * paired[arm] for arm, weight in weights.items()), [.025, .975], axis=0)
        loo = sum(weight * leave[arm] for arm, weight in weights.items()) if n > 1 else ()
        statistics[name] = {key: {"difference": float(values[i]), "paired_interval": intervals[:, i].tolist()}
                            for i, key in enumerate(METRICS)}
        statistics[name]["leave_one_dialogue"] = [
            {"dialogue_id": did, **dict(zip(METRICS, row.tolist()))} for did, row in zip(dialogue_order, loo)]
    return statistics


def migrations(y, before, after, selected):
    b, a, gold = before[selected], after[selected], y[selected]
    good, correct = b == gold, a == gold
    repair, damage = int((~good & correct).sum()), int((good & ~correct).sum())
    return {"n": len(gold), "baseline_correct": int(good.sum()), "repair": repair, "damage": damage,
            "net": repair - damage, "preservation": float(correct[good].mean()) if good.any() else None,
            "wrong_to_wrong": int((~good & ~correct & (a != b)).sum())}


def fixed_readout(rows, y, actual):
    u, v, g, r = (np.asarray([row[name] for row in rows], dtype=np.float64) for name in ("u", "v", "g", "r"))
    q = np.asarray([row["q"] for row in rows], dtype=bool)
    if (not all(np.isfinite(x).all() for x in (u, v, g, r)) or not np.array_equal(q, [r["position"] > 0 for r in rows])):
        raise ValueError("invalid co-design frozen readout evidence")
    d = np.square(u.max(1, keepdims=True) - u)
    delta = v - u
    recomputed = np.zeros_like(u)
    diag = np.zeros_like(u)
    for k, (i, j) in enumerate(EDGES):
        if not np.allclose(g[:, k], .25 + .75 / (1 + d[:, i] + d[:, j]), atol=1e-7):
            raise ValueError("exported pair gate differs from the locked formula")
        change = g[:, k] * (delta[:, i] - delta[:, j]) / 6
        recomputed[:, i] += change
        recomputed[:, j] -= change
        diag[:, i] += g[:, k] / 6
        diag[:, j] += g[:, k] / 6
    recomputed[~q] = 0
    if not np.allclose(r, recomputed, atol=2e-6) or not np.allclose(actual, np.where(q[:, None], u + r, v), atol=2e-6):
        raise ValueError("committed AB endpoint differs from frozen readout reconstruction")
    scalar = g.mean(1, keepdims=True) * (delta - delta.mean(1, keepdims=True))
    scalar[~q] = 0
    z_s = np.asarray([row["fixed_s_logits"] for row in rows], dtype=np.float64)
    if not np.allclose(z_s, np.where(q[:, None], u + scalar, v), atol=2e-6):
        raise ValueError("committed fixed S logits differ from the same-trace readout")
    scores = {"local": u.argmax(1), "native": v.argmax(1), "A": actual.argmax(1), "S": z_s.argmax(1)}
    gap = np.diff(np.sort(u, axis=1)[:, -2:], axis=1)[:, 0]
    populations = {"all": np.ones(len(y), dtype=bool), "strict": q, "no_history": ~q,
                   "low_local_margin": gap < 1, "high_local_margin": gap >= 1}
    reports = {name: {mode: migrations(y, scores["local"], scores[mode], selected)
                      for mode in ("native", "A", "S")} for name, selected in populations.items()}
    reports["by_direction"] = [{"true": i, "opponent": j, "support": int((y == i).sum()),
                                **{mode: {"repair": int(((y == i) & (scores["local"] == j) & (p == i)).sum()),
                                          "damage": int(((y == i) & (scores["local"] == i) & (p == j)).sum()),
                                          "local_margin_change_mean": float((logits[y == i, i] - logits[y == i, j]
                                                                              - u[y == i, i] + u[y == i, j]).mean())
                                          if (y == i).any() else None}
                                   for mode, p, logits in (("A", scores["A"], actual), ("S", scores["S"], z_s))}}
                               for edge in EDGES for i, j in (edge, edge[::-1])]
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    reports["rms"] = {"A": rms(r), "S": rms(scalar), "A_over_S": rms(r) / rms(scalar) if rms(scalar) else None,
                      "A_minus_S": rms(r - scalar),
                      "per_utterance_A": np.sqrt((r ** 2).mean(1)).tolist(),
                      "per_utterance_S": np.sqrt((scalar ** 2).mean(1)).tolist()}
    reports["gate_quantiles"] = np.quantile(g, [.25, .5, .75], axis=0).tolist()
    reports["diagonal_quantiles"] = np.quantile(diag, [.25, .5, .75], axis=0).tolist()
    reports["same_trace_max_abs"] = float(np.abs(diag.sum(1) - 5 * g.mean(1)).max())
    reports["fixed_S_metrics"] = classification_report(y, scores["S"], loss=0)["metrics"]
    del reports["fixed_S_metrics"]["loss"]
    return reports


def directions(rows):
    y = np.asarray([r["true_label"] for r in rows])
    z = np.asarray([r["logits"] for r in rows])
    if z.shape != (len(y), 6) or not np.isfinite(z).all():
        raise ValueError("invalid directional risk logits")
    picked = z.argmax(1)
    strict = np.asarray([r["position"] > 0 for r in rows])
    result = {}
    for name, q in (("strict", strict), ("all", np.ones(len(y), dtype=bool))):
        pairs = []
        for i, j in EDGES:
            directions_ij = []
            for a, b in ((i, j), (j, i)):
                present = q & (y == a)
                losses = np.logaddexp(0, z[present, b] - z[present, a])
                directions_ij.append({"from": a, "to": b, "n": len(losses),
                                      "risk": float(losses.mean()) if len(losses) else None,
                                      "errors": int((picked[present] == b).sum()) if len(losses) else None})
            risks = [d["risk"] for d in directions_ij]
            pairs.append({"pair": [i, j], "risk": sum(risks) / 2 if None not in risks else None,
                          "directions": directions_ij})
        eligible = [p["risk"] for p in pairs if p["risk"] is not None]
        result[name] = {"pairs": pairs, "supported_pairs": len(eligible),
                        "equal_pair_risk": float(np.mean(eligible)) if eligible else None}
    return result


def analyze(results, baseline, *, synthetic):
    entries = {"V1": baseline, **results}
    bundles = {}
    for endpoint in ENDPOINTS:
        vectors = {arm: vector(result[endpoint]["predictions"]) for arm, result in entries.items()}
        ids, y, base, *_ = vectors["V1"]
        if any(value[0] != ids for value in vectors.values()):
            raise ValueError("comparison requires full V1 dialogue/utterance/speaker/position/label alignment")
        picks = {arm: value[2] for arm, value in vectors.items()}
        records = {arm: evaluate_endpoint(result[endpoint]) for arm, result in entries.items()}
        changes = contrasts(ids, y, picks)
        for name, comparison in changes.items():
            for metric in METRICS:
                comparison[metric]["difference"] = sum(
                    weight * records[arm]["metrics"][metric] for arm, weight in CONTRASTS[name].items())
        bundle = {"endpoints": records, "contrasts": changes, "paired": {}, "direction_risk": {}}
        for arm, result in results.items():
            rowset = result[endpoint]["predictions"]
            bundle["paired"][arm] = compare_population(baseline[endpoint]["predictions"], rowset, bootstrap=False)
            bundle["paired"][arm]["directions"] = [
                {"from": i, "to": j, "support": int((y == i).sum()),
                 "repair": int(((y == i) & (base == j) & (picks[arm] == i)).sum()),
                 "damage": int(((y == i) & (base == i) & (picks[arm] == j)).sum())}
                for pair in EDGES for i, j in (pair, pair[::-1])]
            bundle["direction_risk"][arm] = {"dev": directions(rowset), "fit": directions(result[endpoint]["fit_predictions"])}
        if "AB" in results:
            bundle["fixed_readout"] = fixed_readout(results["AB"][endpoint]["predictions"], y, vectors["AB"][3])
        if endpoint == "Best" and "local_logits" in baseline[endpoint]:
            local = np.asarray(baseline[endpoint]["local_logits"])
            historical = (base == y) & (local.argmax(1) != y)
            gap = np.diff(np.sort(local, axis=1)[:, -2:], axis=1)[:, 0]
            bundle["v1_protection"] = {
                arm: {"historical_repair": migrations(y, base, p, historical),
                      "high_local_margin_correct": migrations(y, base, p, (gap >= 1) & (local.argmax(1) == y))}
                for arm, p in picks.items()
            }
        bundles[endpoint] = bundle
    gate = performance_gate(results["AB"]) if "AB" in results else None
    scientific = science(bundles["Best"], gate, complete=set(results) == set(ARMS), synthetic=synthetic)
    tail = {arm: [row for row in result["history"] if row["epoch"] >= 21] for arm, result in results.items()}
    risk_by_phase = {}
    for arm, result in results.items():
        phases = {}
        for name, first, last in (("E01-10", 1, 10), ("E11-30", 11, 30)):
            steps = [step for row in result["history"] if first <= row["epoch"] <= last
                     for step in row["steps"] if "direction_risk" in step]
            if steps:
                targets = sum(step["valid_targets"] for step in steps)
                phases[name] = {"updates": len(steps), "main_support": targets,
                                "strict_support": sum(step["direction"]["support"] for step in steps),
                                "weighted_history_gradient_norm_mean": float(np.mean([
                                    step["direction"]["weighted_history_gradient_norm"] for step in steps])),
                                "exposure_weighted_direction_risk": sum(
                                    step["direction_risk"] * step["valid_targets"] for step in steps) / targets}
        if phases:
            risk_by_phase[arm] = phases
    return {"gate": gate, "scientific": scientific, "analysis": bundles,
            "tail_epoch_grid": {arm: [r["epoch"] for r in rows] for arm, rows in tail.items()},
            "auxiliary_risk_by_phase": risk_by_phase,
            "inputs_sha256": json_identity({"baseline": baseline, "arms": results})}


def science(best, gate, *, complete, synthetic):
    if synthetic or gate is None or not gate["pass"] or not complete:
        status = "SYNTHETIC" if synthetic else "PERFORMANCE_STOP" if gate and not gate["pass"] else "INCOMPLETE"
        return {"status": status}
    matrix = best["contrasts"]
    delta = lambda comparison, metric: matrix[comparison][metric]["difference"]
    conditional = all(delta(name, "accuracy") > 0 and delta(name, "weighted_f1") >= 0 for name in ("AB-A", "AB-B"))
    interaction = delta("I_AB", "accuracy") > 0
    controls = all(delta(name, metric) > 0 for name in ("AB-(S+B)", "AB-(A+U)") for metric in METRICS)
    fixed = best["fixed_readout"]["all"]
    readout = fixed["A"]["damage"] < fixed["S"]["damage"] and fixed["A"]["net"] > fixed["S"]["net"]
    pair_risk = best["direction_risk"]
    ab, au = (pair_risk[name]["dev"]["strict"] for name in ("AB", "A+U"))
    directional = (ab["equal_pair_risk"] is not None and au["equal_pair_risk"] is not None
                   and ab["equal_pair_risk"] < au["equal_pair_risk"]
                   and any(tuple(p["pair"]) in FOCAL and p["risk"] is not None and q["risk"] is not None
                           and all(a["errors"] <= b["errors"] for a, b in zip(p["directions"], q["directions"]))
                           and any(a["errors"] < b["errors"] for a, b in zip(p["directions"], q["directions"]))
                           for p, q in zip(ab["pairs"], au["pairs"])))
    protection = best["v1_protection"]
    ab_repair, sb_repair = (protection[arm]["historical_repair"] for arm in ("AB", "S+B"))
    groups = {arm: next(row for row in best["paired"][arm]["groups"] if row["group"] == "all")
              for arm in ("AB", "S+B")}
    robustness = (ab_repair["damage"] <= sb_repair["damage"] and groups["AB"]["damage"] <= groups["S+B"]["damage"]
                  and all(row["accuracy"] > 0 for row in matrix["AB-V1"]["leave_one_dialogue"]))
    launch_evidence = conditional and controls and readout and directional and robustness
    status = ("STRONG_SYNERGY_ELIGIBLE_FOR_REVIEW" if launch_evidence and interaction
              else "COMPLEMENTARY_ELIGIBLE_FOR_REVIEW" if launch_evidence else "MECHANISM_REVIEW")
    return {"status": status, "conditional": conditional, "positive_ACC_interaction": interaction,
            "beats_controls": controls, "fixed_A": readout, "directional_B": directional,
            "protection_and_leave_one_dialogue": robustness}


def metric_csv(results, baseline):
    with io.StringIO(newline="") as stream:
        fields = ("arm", "population", "epoch", "best", "valid_target_count", "accuracy", "weighted_f1", "macro_f1", "uar", "loss")
        table = csv.DictWriter(stream, fields)
        table.writeheader()
        for row in baseline.get("trajectory", ()):
            table.writerow({**{k: row.get(k) for k in fields}, "arm": "V1", "best": row["epoch"] == baseline["Best"]["epoch"]})
        for arm, result in results.items():
            for row in result["history"]:
                for population in ("fit", "dev"):
                    table.writerow({"arm": arm, "population": population, "epoch": row["epoch"],
                                    "best": row["epoch"] == result["best_epoch"],
                                    **{k: row[population][k] for k in fields[4:]}})
        trajectory = stream.getvalue().encode("utf-8")
    with io.StringIO(newline="") as stream:
        fields = ("arm", "epoch", "step", "valid_targets", "objective", "hard_ce", "text_ce", "extra_ce",
                  "direction_risk", "weighted_direction_risk", "strict_targets", "weighted_history_gradient_norm")
        table = csv.DictWriter(stream, fields)
        table.writeheader()
        for arm, result in results.items():
            for row in result["history"]:
                for step in row["steps"]:
                    table.writerow({"arm": arm, "epoch": row["epoch"], **{k: step.get(k) for k in fields[2:]},
                                    "strict_targets": step["direction"]["support"],
                                    "weighted_history_gradient_norm": step["direction"]["weighted_history_gradient_norm"]})
        steps = stream.getvalue().encode("utf-8")
    return {"trajectory.csv": trajectory, "update_objective.csv": steps}


def write_tables(directory, results, baseline, *, synthetic):
    directory.mkdir(parents=True, exist_ok=True)
    analysis = analyze(results, baseline, synthetic=synthetic)
    for name, raw in metric_csv(results, baseline).items():
        (directory / name).write_bytes(raw)
    write_json_atomic(directory / "analysis.json", analysis)
    return analysis
