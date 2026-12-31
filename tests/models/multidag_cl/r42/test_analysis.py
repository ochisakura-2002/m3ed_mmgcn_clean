"""R42 paired analysis with synthetic records only."""
import math
from statistics import mean, stdev

import numpy as np
import pytest

from scripts.runtime.multidag_cl_r42 import analysis as a


def _metrics(truth, pred, classes):
    hits = sum(x == y for x, y in zip(truth, pred))
    wf, f1, recall = 0, [], []
    for k in range(classes):
        n, p = truth.count(k), pred.count(k)
        tp = sum(x == y == k for x, y in zip(truth, pred))
        f1.append(200*tp/max(1, n+p))
        recall.append(100*tp/max(1, n))
        wf += f1[-1]*n/len(pred)
    return dict(n=len(pred), correct=hits, weighted_f1_pct=wf, macro_f1_pct=mean(f1),
                uar_pct=mean(recall), accuracy_pct=100*hits/len(pred))


def _panel(ds="meld"):
    predictions, epochs = [], []
    outer = ds == "iemocap"
    groups = [([0, 1, 0], v) for v in ([1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 0])]
    groups += [([0, 1, 1, 0, 1, 1, 1, 0], [1]*8)]
    truth = [i % 3 for i in range(20)]
    for j, seed in enumerate((42, 100, 2026)):
        for mode in ((a.S, a.M) if outer else (a.S, a.M, a.A, a.N)):
            meta = dict(dataset=ds, split="Dev", seed=seed, mode=mode)
            chosen = 5 if outer else 2
            labels = truth.copy()
            # One seed favors each arm, and the third seed ties. Both wrong can still disagree.
            labels[2] = 1 if mode == a.M else 0
            if (j == 0 and mode == a.M) or (j == 1 and mode == a.S):
                labels[5] = 0
            scores = _metrics(truth, labels, len(a.LABELS[ds]))
            for e in range(1, 6):
                row = dict(meta, epoch=e, is_selected=int(e == chosen), dev_ce=.7 if e == 1 else .5, **scores)
                if outer and e < 5:
                    row.update({k: None for k in (*scores, "dev_ce")})
                if not outer and e == 5:
                    row[a.WF] -= 2 if mode == a.M else 1
                epochs.append(row)
            i = 0
            for d, (speakers, visual) in enumerate(groups):
                last = {}
                for t, speaker in enumerate(speakers):
                    ref = {a.S: last.get(speaker), a.M: t-1 if speaker in last else None,
                           a.A: t-1 if t else None, a.N: None}[mode]
                    predictions.append(dict(meta, epoch=chosen, utterance_id=i, dialogue_id=d, turn=t,
                                            speaker_id=speaker, true_id=truth[i], pred_id=labels[i],
                                            correct=int(truth[i] == labels[i]), visible_A=1, visible_T=1,
                                            visible_V=visual[t], reference_turn=ref, eligible=int(ref is not None)))
                    last[speaker] = t
                    i += 1
    return predictions, epochs


def _row(rows, **match):
    result = [r for r in rows if all(r[k] == v for k, v in match.items())]
    assert len(result) == 1
    return result[0]


def test_two_panels_fixed_outer_endpoints_class_contributions_and_seed_pairs():
    p, e = _panel()
    q, f = _panel("iemocap")
    out = a.tables(p+q, e+f, tiny=True)
    assert all(rows and all(set(r) == set(rows[0]) for r in rows) for rows in out.values())
    assert out == a.tables(q[::-1]+p[::-1], f[::-1]+e[::-1], tiny=True)
    paired = out["paired.csv"]
    assert {r["selection"] for r in paired if r["dataset"] == "iemocap"} == {"fixed_last"}
    assert {(r["left"], r["right"]) for r in paired} == {(a.S, a.M), (a.M, a.A), (a.S, a.N)}
    where = dict(dataset="meld", left=a.S, right=a.M)
    wf = dict(where, metric=a.WF, selection="selected")
    avg = _row(paired, **wf, seed="")
    assert avg["positive"] == avg["negative"] == avg["ties"] == 1
    assert avg["bootstrap_seed"] == 37001 and avg["bootstrap_reps"] == 64
    deltas = [_row(paired, **wf, seed=s)["delta_pp"] for s in (42, 100, 2026)]
    assert avg["mean_pp"] == mean(deltas) and avg["sd_pp"] == stdev(deltas)
    assert avg["loo_min_pp"] == _row(paired, **wf, seed=42)["loo_mean_pp"] == mean(deltas[1:])
    assert avg["loo_max_pp"] == mean(deltas[::2])
    for seed in (42, 100, 2026, ""):
        contrib = sum(r["contribution_pp"] for r in out["class_contributions.csv"]
                      if r["seed"] == seed and all(r[k] == v for k, v in where.items()))
        v = _row(paired, **wf, seed=seed)
        assert contrib == pytest.approx(v["mean_pp"] if seed == "" else v["delta_pp"])
    for rule, gap in (("late5", .2), ("last", 1)):
        value = _row(paired, **where, seed="", metric=a.WF, selection=rule)
        assert value["mean_pp"] == pytest.approx(avg["mean_pp"]+gap) and value["joint_lo"] == ""
    best = _row(out["best_single.csv"], dataset="meld", mode=a.S)
    src = _row(e, dataset="meld", mode=a.S, seed=42, epoch=2)
    assert best == {k: src[k] for k in best}


def test_visual_intersections_gap_and_both_wrong_disagreement():
    out = a.tables(*_panel(), tiny=True)

    def group(name, visual="all"):
        return _row(out["strata.csv"], seed=42, turn_group=name, common_visibility=visual)

    hist = "history_prev_other"
    assert [group(hist, v)["n"] for v in ("both", "S_only", "M_only", "neither")] == [4, 1, 1, 1]
    assert [group(k)["n"] for k in ("gap_2", "gap_3", "gap_4_plus")] == [5, 1, 1]
    assert group("prev_same")["n"] == 3 and group("eligible")["n"] == 10
    assert group(hist, "both")["both_wrong"] == group(hist, "both")["both_wrong_different"] == 1
    assert group(hist, "S_only")["left_only_correct"] == 1
    for r in out["strata.csv"]:
        assert r["n"] == sum(r[k] for k in ("both_correct", "both_wrong", "left_only_correct", "right_only_correct"))
        assert r["predictions_differ"] == r["left_only_correct"]+r["right_only_correct"]+r["both_wrong_different"]


@pytest.mark.parametrize("ds", ["meld", "iemocap"])
def test_intervals_match_whole_dialogue_paired_seed_oracle(ds):
    # Compare with actual concatenation of unequal-length dialogues, crossing a block boundary.
    seeds = (42, 100)
    truth, starts = np.array([1, 1, 0, 2, 2, 1, 0, 1]), [0, 1, 5]
    rng = np.random.default_rng(123)
    runs = {(m, s): rng.integers(3, size=len(truth)) for m in (a.S, a.M, a.A, a.N) for s in seeds}
    reps = 523
    actual = a._intervals(ds, runs, truth, starts, seeds, reps)
    rng = np.random.default_rng(37001)
    dialogs = np.split(np.arange(len(truth)), starts[1:])
    draws = rng.integers(3, size=(reps, 3))
    sampled = rng.integers(2, size=(reps, 2))
    deltas = {pair: [] for pair in a.PAIRS[ds]}
    for which, positions in zip(draws, sampled):
        idx = np.concatenate([dialogs[j] for j in which])
        scores = {key: _metrics(truth[idx].tolist(), pred[idx].tolist(), 3)[a.WF] for key, pred in runs.items()}
        for l, r in deltas:
            deltas[l, r].append(mean(scores[l, seeds[j]]-scores[r, seeds[j]] for j in positions))
    for pair, values in deltas.items():
        np.testing.assert_allclose(actual[pair], np.percentile(values, [2.5, 97.5]), atol=1e-10)


def test_reject_drift_before_aggregation():
    p, e = _panel("iemocap")
    with pytest.raises(ValueError, match="outer"):
        a.tables(p, [dict(e[0], dev_ce=.9)]+e[1:], tiny=True)
    p, e = _panel()
    with pytest.raises(ValueError, match="selection"):
        a.tables(p, [dict(e[0], dev_ce=.5)]+e[1:], tiny=True)
    for field, bad, match in (("split", "train", "Dev"), ("visible_V", 0, "identities"),
                              ("reference_turn", 0, "reference"), ("pred_id", 9, "prediction")):
        with pytest.raises(ValueError, match=match):
            a.tables([{**p[0], field: bad}]+p[1:], e, tiny=True)
    with pytest.raises(ValueError, match="paired panel"):
        a.tables([r for r in p if r["mode"] != a.N], [r for r in e if r["mode"] != a.N], tiny=True)
    with pytest.raises(ValueError, match="invalid Dev scores"):
        a.tables(p, [dict(e[0], dev_ce=math.nan)]+e[1:], tiny=True)
    with pytest.raises(ValueError, match="disagree"):
        a.tables(p, [e[0], dict(e[1], uar_pct=0)]+e[2:], tiny=True)
    with pytest.raises(ValueError, match="paired panel"):
        a.tables(p, e)
