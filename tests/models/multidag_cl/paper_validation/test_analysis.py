"""Cross-check pooled predictions against direct whole-dialogue resampling."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.runtime.multidag_cl_paper_validation import analysis


def _fixture(k=6):
    rows = [["a", 0, 0, 0, "first", True], ["a", 1, 0, 0, "same", False],
            ["a", 2, 0, 1, "shift", True], ["b", 0, 1, 1, "first", True],
            ["c", 0, 0, 2, "first", False], ["c", 1, 1, 0, "first", True],
            ["d", 0, 0, 2, "first", True], ["d", 1, 0, 2, "same", True],
            ["d", 2, 0, 0, "shift", True], ["d", 3, 0, 1, "shift", False]]
    predictions = dict(frozen_shared=[0, 0, 1, 1, 2, 1, 2, 2, 1, 1],
                       no_change=[1, 0, 2, 2, 0, 0, 2, 0, 1, 1],
                       adjacent=[1, 0, 1, 1, 2, 0, 2, 1, 0, 1])
    predictions["shared"] = predictions["frozen_shared"]
    predictions["extra"] = predictions["no_change"]
    return rows, {name: np.eye(k)[v].tolist() for name, v in predictions.items()}


def _direct(y, pred, k):
    matrix = np.bincount(y * k + pred, minlength=k*k).reshape(k, k)
    support = matrix.sum(1)
    f1 = 2.0 * matrix.diagonal() / (support + matrix.sum(0)).clip(min=1)
    return np.array([(support * f1).sum() / len(y), (pred == y).mean()])


@pytest.mark.parametrize("dataset,k", [("iemocap", 6), ("meld", 7)])
def test_dialogue_intervals_randomization_and_holm(dataset, k, monkeypatch):
    rows, runs = _fixture(k)
    result = analysis.analyze(dataset, rows, runs, tiny=True)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    monkeypatch.setattr(analysis, "_BLOCK", 13)
    assert analysis.analyze(dataset, rows, dict(reversed(runs.items())), tiny=True) == result
    assert (result["n"], result["dialogues"], result["procedure"]["draws"]) == (10, 4, 100)
    y = np.array([row[3] for row in rows])
    ids = np.array([row[0] for row in rows])
    blocks = [np.flatnonzero(ids == did) for did in ("a", "b", "c", "d")]
    ref = np.argmax(runs["frozen_shared"], axis=1)
    samples = np.random.default_rng(2026).integers(4, size=(100, 4))
    swaps = np.random.default_rng(2027).integers(2, size=(100, 4))
    comparisons = result["comparisons"]
    for mode in ("adjacent", "no_change"):
        pred = np.argmax(runs[mode], axis=1)
        observed = _direct(y, ref, k) - _direct(y, pred, k)
        trial = comparisons[mode]
        np.testing.assert_allclose([trial["weighted_f1"], trial["accuracy"]], observed, atol=1e-15)
        boot = []
        for sample in samples:
            ix = np.concatenate([blocks[i] for i in sample])
            boot.append(_direct(y[ix], ref[ix], k) - _direct(y[ix], pred[ix], k))
        bounds = np.percentile(boot, [2.5, 97.5], axis=0)
        np.testing.assert_allclose(trial["weighted_f1_ci95"], bounds[:, 0])
        np.testing.assert_allclose(trial["accuracy_ci95"], bounds[:, 1])
        extreme = 0
        for coins in swaps:
            a, b = ref.copy(), pred.copy()
            for swap, ix in zip(coins, blocks):
                if swap:
                    a[ix], b[ix] = pred[ix], ref[ix]
            extreme += int(abs(_direct(y, a, k)[0] - _direct(y, b, k)[0]) >= abs(observed[0]))
        assert trial["p_value"] == (extreme + 1) / 101
    small, large = sorted((comparisons[m] for m in ("no_change", "adjacent")), key=lambda x: x["p_value"])
    assert small["p_holm"] == min(1., 2 * small["p_value"])
    assert large["p_holm"] == max(small["p_holm"], large["p_value"])
    assert comparisons["extra"] == {k: v for k, v in comparisons["no_change"].items()
                                    if k not in ("p_value", "p_holm")}


def test_full_draws_group_directions_and_ties():
    rows, runs = _fixture()
    result = analysis.analyze("iemocap", rows, runs)
    assert result["procedure"]["draws"] == 10_000
    scores = result["metrics"]["frozen_shared"]
    assert scores["correct"] == 8 and scores["confusion"][0][1] == 2
    identical = result["comparisons"]["shared"]
    assert identical["accuracy_ci95"] == identical["weighted_f1_ci95"] == [0., 0.]
    trial = result["comparisons"]["no_change"]
    assert (trial["fixed"], trial["broken"], trial["net_correct"]) == (5, 1, 4)
    for key, n in dict(first=5, same=2, shift=3, visual_absent=3, visual_present=7).items():
        group = trial["groups"][key]
        assert group["n"] == n and "p_value" not in group
        assert group["accuracy"] == pytest.approx(group["net_correct"] / n)
    runs = {k: v[:1] for k, v in runs.items()}
    runs["no_change"] = runs["frozen_shared"]
    one = analysis.analyze("iemocap", rows[:1], runs, tiny=True)
    trial = one["comparisons"]["no_change"]
    assert trial["p_value"] == trial["p_holm"] == 1.
    assert trial["groups"]["shift"]["weighted_f1"] is None
    assert trial["groups"]["visual_absent"]["accuracy"] is None


def test_reject_wrong_population_invalid_logits_or_missing_prespecified_control():
    rows, runs = _fixture()
    for bad in (rows[:-1], rows + [rows[0]], [], rows[::-1]):
        with pytest.raises(ValueError):
            analysis.analyze("iemocap", bad, runs, tiny=True)
    for wrong in ({"adjacent": [[0.]] * len(rows)}, {"shared": runs["shared"][:-1]}):
        with pytest.raises(ValueError):
            analysis.analyze("iemocap", rows, {**runs, **wrong}, tiny=True)
    bad = deepcopy(runs)
    bad["adjacent"][0][0] = float("nan")
    with pytest.raises(ValueError):
        analysis.analyze("iemocap", rows, bad, tiny=True)
    rows[0][4] = "shift"
    with pytest.raises(ValueError):
        analysis.analyze("iemocap", rows, runs, tiny=True)
    rows[0][4] = "first"
    del runs["no_change"]
    with pytest.raises(ValueError):
        analysis.analyze("iemocap", rows, runs, tiny=True)
