"""R34 confidence summaries from synthetic seven-class predictions only."""

import json
from math import log

import pytest

from scripts.runtime.multidag_cl_meld_tuning.r34_calibration import tables


def _info():
    return dict(epochs=2, counts={"dev": [1, 7]}, dev_keys=[[123456789, i, 0, i] for i in range(7)])


def _run(first, last, selected=1):
    # Constant per-turn logits. All tests below predict class zero, also on ties.
    history = [dict(predicted=[0]*7, dev=dict(loss=loss, correct=1, accuracy=1/7)) for _, loss in (first, last)]
    return dict(selected=selected, best=[(first if selected == 1 else last)[0]]*7,
                last=[last[0]]*7, history=history)


UNIFORM = ([0.]*7, log(7))
SHARP = ([1000.] + [0.]*6, 6000/7)


def test_uniform_extreme_and_paired_endpoints():
    base, other = _run(UNIFORM, SHARP), _run(SHARP, UNIFORM, selected=2)
    results = {("baseline", 42): base, ("baseline", 100): other,
               ("arm", 42): other, ("arm", 100): base}
    out = tables(_info(), results)
    assert len(out["calibration_bins.csv"]) == 80
    rows = {(x["mode"], x["seed"], x["endpoint"]): x for x in out["calibration.csv"]}
    assert len(rows) == 8
    b = rows["baseline", 42, "selected"]
    assert b["ece"] == pytest.approx(0.) and b["brier"] == pytest.approx(6/7)
    assert b["nll"] == pytest.approx(log(7)) and b["accuracy"] == pytest.approx(1/7)
    assert b["high_n"] == b["high_wrong"] == 0
    a = rows["baseline", 42, "last"]
    assert a["ece"] == pytest.approx(6/7) and a["brier"] == pytest.approx(12/7)
    assert a["nll"] == pytest.approx(6000/7) and a["high_n"] == 7 and a["high_wrong"] == 6
    assert a["delta_ece"] == a["delta_high_wrong"] == 0
    paired = rows["arm", 42, "selected"]
    assert paired["epoch"] == 2 and paired["baseline_epoch"] == 1 and paired["delta_nll"] == 0
    assert rows["arm", 42, "last"]["delta_high_wrong"] == -6
    assert rows["arm", 100, "last"]["delta_high_wrong"] == 6
    assert rows["arm", 42, "last"]["delta_brier"] == pytest.approx(-6/7)
    assert all(token not in json.dumps(out, allow_nan=False)
               for token in ("dev_keys", "123456789", "logits", "predicted", "history"))


def test_fixed_edges_and_weighted_absolute_gap():
    # Two classes with equal logits put max confidence exactly at the left edge of the 0.5 bin.
    half = [0., 0.] + [-1000.]*5
    run = _run(UNIFORM, SHARP)
    run["best"] = [half]*2 + [UNIFORM[0]]*4 + [SHARP[0]]
    run["history"][0]["dev"]["loss"] = (2*log(2) + 4*log(7) + 1000)/7
    out = tables(_info(), {("baseline", 42): run})
    rows = out["calibration_bins.csv"][:10]
    assert [x["n"] for x in rows] == [0, 4, 0, 0, 0, 2, 0, 0, 0, 1]
    assert rows[5]["correct"] == 1 and rows[5]["mean_confidence"] == .5
    assert all(r["mean_confidence"] is None for r in rows if r["n"] < 2)
    assert out["calibration.csv"][0]["ece"] == pytest.approx((4/7 + 1)/7)


def test_high_confidence_inclusive():
    edge = ([log(4), 0.] + [-1000.]*5, log(5) + (5000 - log(4))/7)
    run = _run(edge, SHARP)
    out = tables(_info(), {("baseline", 42): run})
    assert out["calibration_bins.csv"][8]["n"] == 7
    assert out["calibration.csv"][0]["high_wrong"] == 6


def test_malformed_inputs_fail_closed():
    data = _info()
    run = _run(UNIFORM, SHARP)
    with pytest.raises(ValueError, match="W30"):
        tables(data, {("arm", 42): run})
    with pytest.raises(ValueError, match="epochs"):
        tables(data, {("baseline", 42): dict(run, selected=3)})
    with pytest.raises(ValueError, match="population"):
        tables(dict(data, dev_keys=[]), {("baseline", 42): run})
    with pytest.raises(ValueError, match="mismatch"):
        tables(data, {("baseline", 42): dict(run, last=run["best"])})
    with pytest.raises(ValueError, match="logits"):
        tables(data, {("baseline", 42): dict(run, last=[[float("nan")]*7]*7)})
