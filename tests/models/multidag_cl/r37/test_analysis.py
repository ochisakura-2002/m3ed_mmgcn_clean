"""Synthetic R37 Dev tables. No real recordings, model inputs or checkpoints."""
import numpy as np
import pytest

from scripts.runtime.multidag_cl_r37 import analysis as a


def _wf1(truth, pred, classes=6):
    matrix = np.zeros((classes, classes), dtype=int)
    for y, p in zip(truth, pred):
        matrix[y, p] += 1
    n = matrix.sum(axis=1)
    return 100 * sum(2 * matrix[k, k] * n[k] / max(1, n[k] + matrix[:, k].sum())
                     for k in range(classes)) / len(truth)


def _panel(ds="iemocap", seeds=(42,), modes=(a.NP, "np_adjacent")):
    truth = [0, 0, 0, 1, 2, 0, 1, 0]
    speakers = [0, 0, 1, 0, 0, 1, 0, 1]
    visible = [1, 1, 0, 1, 1, 1, 1, 1]
    labels = ([0, 0, 0, 0, 2, 1, 1, 1], [1, 0, 0, 1, 1, 1, 1, 0])
    predictions, epochs = [], []
    for j, seed in enumerate(seeds):
        for i, mode in enumerate(modes):
            pred = labels[(j+i) % 2]
            key = dict(dataset=ds, split="Dev", mode=mode, seed=seed)
            for k in range(len(pred)):
                d, t = (0, k) if k < 6 else (1, k-6)
                predictions.append(dict(key, epoch=2, dialogue_id=str(d), turn=t, utterance_id=f"x{t}",
                                        speaker_id=speakers[k], visible_A=1, visible_V=visible[k], visible_T=1,
                                        true_id=truth[k], pred_id=pred[k], correct=int(pred[k] == truth[k])))
            for e in range(1, 7):
                pct = _wf1(truth, pred) if e in (1, 2, 3) else 2 + i
                epochs.append(dict(key, epoch=e, is_selected=int(e == 2), n=len(pred),
                                   correct=sum(y == p for y, p in zip(truth, pred)), dev_ce=1 + int(e == 1),
                                   weighted_f1_pct=pct, accuracy_pct=50, macro_f1_pct=45, uar_pct=40))
    return predictions, epochs


def _one(table, **match):
    result = [r for r in table if all(r[k] == v for k, v in match.items())]
    assert len(result) == 1
    return result[0]


def test_bootstrap_recomputes_wf1_on_dialogues_then_averages_paired_seeds():
    truth = np.array([0, 1, 1, 0, 2, 1, 2, 2, 1])
    starts = [0, 1, 5]
    labels = {
        ("a", 42): np.array([0, 0, 1, 2, 2, 1, 2, 1, 2]),
        ("b", 42): np.array([2, 1, 0, 0, 1, 2, 0, 2, 0]),
        ("a", 100): np.array([1, 0, 0, 0, 0, 2, 2, 2, 1]),
        ("b", 100): truth.copy(),
    }
    seeds = (42, 100)
    reps = 529  # Include a partial final block.
    result = a._intervals("iemocap", labels, [("a", "b"), ("b", "a")], truth, starts, seeds, reps)
    rng = np.random.default_rng(a.BOOT_SEED["iemocap"])
    draws = rng.integers(3, size=(reps, 3))
    sample = rng.integers(2, size=(reps, 2))
    dialogs = np.split(np.arange(len(truth)), starts[1:])
    diffs = []
    for which, seed_ids in zip(draws, sample):
        idx = np.concatenate([dialogs[d] for d in which])
        diffs.append(np.mean([_wf1(truth[idx], labels["a", seeds[j]][idx])
                              - _wf1(truth[idx], labels["b", seeds[j]][idx]) for j in seed_ids]))
    expected = np.percentile(diffs, [2.5, 97.5])
    np.testing.assert_allclose(result["a", "b"], expected)
    np.testing.assert_allclose(result["b", "a"], -expected[::-1])


def test_crossed_counts_reversions_standardization_and_joint_visibility():
    rows, logs = _panel()
    out = a.tables(rows, logs, tiny=True)
    rng = np.random.default_rng(79)
    rng.shuffle(rows)
    rng.shuffle(logs)
    assert out == a.tables(rows, logs, tiny=True)

    def stratum(group, change="all", vis="all"):
        return _one(out["strata.csv"], turn_group=group, label_change=change, common_visibility=vis)

    assert stratum("opening", "first")["n"] == stratum("first_later", "first")["n"] == 2
    assert stratum("all")["n"] == 8
    assert stratum("eligible")["n"] == 4
    # Each reference has three usable visual pairs. Only two support both simultaneously.
    assert stratum("eligible", vis="V")["n"] == stratum("eligible", vis="AVT")["n"] == 2
    assert stratum("history_prev_other", vis="V")["n"] == 0
    assert stratum("prev_same", "shift")["left_only_correct"] == 1
    assert stratum("history_prev_other", "shift")["right_only_correct"] == 1
    for group, side in [("prev_same", "right"), ("history_prev_other", "left")]:
        r = stratum(group, "shift")
        assert r[side+"_reversion_errors"] == r["shift_errors_"+side] == 1
    rates = _one(out["strata_rates.csv"], turn_group="prev_same", label_change="shift", common_visibility="all")
    assert rates["left_reversion_per_shift_error_pct"] == ""
    assert rates["right_reversion_per_shift_error_pct"] == rates["accuracy_gap_pp"] == 100
    rat = _one(out["standardized.csv"], turn_group="history_prev_other", common_visibility="all")
    assert (rat["pooled_same_n"], rat["pooled_shift_n"]) == (2, 2)
    assert (rat["left_error_pct"], rat["right_error_pct"], rat["error_gap_pp"]) == (100, 50, 50)
    assert _one(out["standardized.csv"], turn_group="history_prev_other",
                common_visibility="V")["error_gap_pp"] == ""


def test_rules_and_excluding_design_pair():
    pred, logs = _panel("meld", (42, 2026), modes=(a.NP, "multidag_matched", "shared"))
    out = a.tables(pred, logs, tiny=True)
    selected = dict(left=a.NP, right="multidag_matched", metric="weighted_f1_pct", seed="")
    agg = _one(out["paired.csv"], **selected, selection="selected")
    assert agg["mean_pp"] == 0 and agg["n_pairs"] == 2 and agg["sd_pp"] > 0
    assert agg["positive"] == agg["negative"] == 1 and agg["bootstrap_reps"] == 64
    assert _one(out["paired.csv"], **selected, selection="last")["mean_pp"] == -1
    assert _one(out["paired.csv"], **selected, selection="late5")["mean_pp"] == pytest.approx(-.6)
    excl = _one(out["paired.csv"], **selected, selection="selected_without_2026")
    assert excl["n_pairs"] == 1 and excl["sd_pp"] == "" and excl["joint_lo"] == ""
    assert _one(out["paired_protocol.csv"], right="shared")["interval_source"] == "R37_S18"


def test_schedules_and_fail_closed_checks():
    modes = (a.NP, "shared", "multidag_matched", "track_matched", "no_tracks", "no_balance")
    p, e = _panel(modes=(*modes, "last_hop", *sorted({m for pair in a.NEW for m in pair if m != a.NP})))
    p2, e2 = _panel("meld", modes=modes)
    out = a.tables(p+p2, e+e2, tiny=True)
    rows = out["paired_protocol.csv"]
    assert len(rows) == 8 + 9 + 2
    assert sum(r["bootstrap_reps"] == 64 for r in rows) == 17
    pred, logs = _panel(modes=("np_adjacent",))
    assert not any(a.tables(pred, logs, tiny=True).values())
    for change, message in [({"turn": 8}, "identities"), ({"speaker_id": 99}, "identities"),
                            ({"epoch": 4}, "selected"), ({"visible_V": 0}, "identities"),
                            ({"split": "other"}, "Dev"), ({"correct": 1}, "hits")]:
        p, e = _panel()
        p[8].update(change)
        with pytest.raises(ValueError, match=message):
            a.tables(p, e, tiny=True)
    p, e = _panel()
    with pytest.raises(ValueError, match="population"):
        a.tables(p, e)
    e[0]["dev_ce"] = 0
    with pytest.raises(ValueError, match="selection rule"):
        a.tables(p, e, tiny=True)


def test_partial_r29_replay_does_not_invent_late_epochs():
    pred, logs = _panel(seeds=(42, 100), modes=("shared", "last_hop"))
    rows = [r for r in logs if r["mode"] != "last_hop" or r["seed"] == 42 or r["is_selected"]]
    for row in rows:
        if row["mode"] == "last_hop" and not row["is_selected"]:
            row["uar_pct"] = None
            row["macro_f1_pct"] = ""
    paired = a.tables(pred, rows, tiny=True)["paired.csv"]
    assert _one(paired, selection="selected", metric="weighted_f1_pct", seed="")["n_pairs"] == 2
    assert _one(paired, selection="late5", metric="weighted_f1_pct", seed="")["n_pairs"] == 1
    assert not any(r["selection"] != "selected" and r["metric"] == "uar_pct" for r in paired)
    only = a.tables(pred, [r for r in logs if r["is_selected"]], tiny=True)["paired.csv"]
    assert {r["selection"] for r in only} == {"selected"}
    assert not any(a.tables(pred, [], tiny=True).values())
