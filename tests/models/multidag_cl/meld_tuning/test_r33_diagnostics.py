"""Small ordered synthetic Dev examples, including absent visual endpoints."""
import json

import pytest
import torch

from scripts.runtime.multidag_cl_meld_tuning.r33_diagnostics import strata, tables
from scripts.runtime.multidag_cl_paper_validation.training import population
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import synthetic


def _data():
    def dialogue(did, speakers, truth, visual):
        blank = torch.zeros(len(truth), 1)
        return dict(id=did, speakers=torch.tensor(speakers), labels=torch.tensor(truth),
                    visual=torch.tensor(visual, dtype=torch.float32)[:, None], audio=blank, text=blank)

    dev = [dialogue(121212, [0, 1, 0, 0, 0], [0, 1, 2, 3, 4], [1, 0, 0, 0, -2]),
           dialogue(131313, [0, 0], [0, 6], [1, 1])]
    info = dict(batch_size=2, counts={"dev": [2, 7]})
    info["dev_keys"] = population("meld", {"dev": dev}, {"meld": info})
    return dev, info


def _fit(pred):
    return dict(selected=1, best=[[float(k == p) * 2 for k in range(7)] for p in pred],
                history=[dict(predicted=pred)])


def test_same_speaker_endpoints_order_and_dialogue_reset():
    dev, info = _data()
    assert strata(dev, info) == ["1x", "0x", "01", "00", "10", "1x", "11"]
    with pytest.raises(ValueError, match="order"):
        strata(dev[::-1], info)
    dev[0]["visual"][2] = 1
    with pytest.raises(ValueError, match="visibility"):
        strata(dev, info)


def test_confusions_and_transitions_are_same_seed_and_partition_dev():
    dev, info = _data()
    groups = strata(dev, info)
    base = _fit([0, 0, 1, 0, 4, 5, 2])
    trial = _fit([1, 1, 2, 6, 0, 0, 2])
    panel = {("trial", 42): trial, ("baseline", 42): base, ("baseline", 100): trial}
    result = tables(groups, info, panel)
    assert result == tables(None, info, panel)
    raw = json.dumps(result, allow_nan=False)
    assert all(k not in raw for k in ("121212", "131313", "predicted", "dev_keys", "best", "turn"))
    cells, bins = result["neutral_by_stratum.csv"], result["neutral_confidence.csv"]
    assert len(cells) == 3 * 7 * 8 and len(bins) == 3 * 7 * 6
    for row in cells + bins:
        assert row["n"] == row["correct"] + row["to_neutral"] + row["from_neutral"] + row["other_error"]
    totals = {(r["mode"], r["seed"]): r for r in cells if r["group"] == r["true_class"] == "all"}
    b, t = totals["baseline", 42], totals["trial", 42]
    assert (b["correct"], b["to_neutral"], b["from_neutral"], b["other_error"]) == (2, 2, 1, 2)
    assert (t["correct"], t["to_neutral"], t["from_neutral"], t["other_error"]) == (3, 1, 1, 2)
    assert (t["gained"], t["lost"], t["entered_to_neutral"], t["left_to_neutral"]) == (3, 2, 1, 2)
    assert t["entered_from_neutral"] == t["left_from_neutral"] == 1
    assert all(r["gained"] == r["lost"] == 0 for r in cells if r["mode"] == "baseline")
    assert all(r["mean_p_true"] is None for r in cells if r["n"] < 2)
    for field in ("n", "correct", "to_neutral", "from_neutral", "other_error"):
        assert sum(r[field] for r in cells if r["mode"] == "trial" and "all" not in
                   (r["group"], r["true_class"])) == t[field]
        assert sum(r[field] for r in bins if r["mode"] == "trial" and r["group"] != "all") == t[field]


def test_confidence_edges_and_argmax_are_separate():
    _, info = _data()
    logits = [[0.] * 7, [0., 0.] + [-1000.] * 5] + [[1000.] + [0.] * 6] * 5
    result = tables(None, info, {("baseline", 42): dict(selected=4, best=logits)})
    bins = [r for r in result["neutral_confidence.csv"] if r["group"] == "all"]
    assert [r["n"] for r in bins] == [1, 0, 0, 1, 0, 5]
    assert sum(r["pred_neutral"] for r in bins) == 7
    row = next(r for r in result["neutral_by_stratum.csv"] if r["group"] == r["true_class"] == "all")
    assert row["mean_p_neutral"] == pytest.approx((1/7 + .5 + 5) / 7)


def test_small_workflow_and_bad_pairs():
    data, info = synthetic()
    info["batch_size"] = 3
    info["dev_keys"] = population("meld", data, {"meld": info})
    groups = strata(data["dev"], info)
    fit = _fit([0] * len(groups))
    panel = {("baseline", 42): fit}
    assert all(tables(groups, info, panel).values())
    with pytest.raises(ValueError, match="group codes"):
        tables(groups[:-1], info, panel)
    with pytest.raises(ValueError, match="paired"):
        tables(groups, info, {("trial", 100): fit, **panel})
    fit["best"][0][1] = 3.
    with pytest.raises(ValueError, match="predictions"):
        tables(groups, info, panel)
    fit["best"][0][1] = float("inf")
    with pytest.raises(ValueError, match="logits"):
        tables(groups, info, panel)
