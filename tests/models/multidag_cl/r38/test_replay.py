"""Synthetic archived-score replay checks for R38. No model files or real data."""
import pytest
import torch

from scripts.runtime.multidag_cl_r38 import replay
from tests.models.multidag_cl.r37_meld.test_fusion37 import case  # noqa: F401


def test_both_endpoints_and_exact_proportions(case):
    _, paths36, paths35, _, data = case
    records, proof = replay.load(paths36, paths35, data, tiny=True)
    shared = data[4]
    assert len(records) == 8 and all(r["selected"] in (1, 2) for r in records.values())
    assert proof["r37"]["matrices"] == 24
    assert proof["r37"]["updates"] == proof["r37"]["forwards"] == 0
    assert proof["r37"]["sha256"] is None and proof["r37"]["synthetic"]
    assert len(set(proof["r37"]["confusion_sha256"].values())) == 2
    for endpoint in ("best", "last"):
        probs = replay.probabilities(records, shared, endpoint)
        assert len(probs) == 20
        assert all(p.dtype == torch.float64 and p.device.type == "cpu" and p.shape == (19, 7)
                   and torch.allclose(p.sum(1), torch.ones(19, dtype=p.dtype)) for p in probs.values())
        for seed, scores in shared.items():
            names = ("current", "prefix", "focus", "long192")
            current, prefix, focus, long = [
                torch.tensor(records[m, seed][endpoint], dtype=torch.double).softmax(1) for m in names]
            original = scores.double().softmax(1)
            assert torch.equal(probs["shared", seed], original)
            assert torch.equal(probs["long192", seed], long)
            assert torch.equal(probs["mix_a", seed], (10*current+25*prefix+50*focus+15*original)/100)
            assert torch.equal(probs["b_long", seed], (25*prefix+60*long+15*original)/100)
            assert torch.equal(probs["b_dual", seed], (25*prefix+30*focus+30*long+15*original)/100)


def test_bad_logits_and_missing_records(case):
    _, paths36, paths35, _, data = case
    records, _ = replay.load(paths36, paths35, data, tiny=True)
    with pytest.raises(ValueError, match="endpoint"):
        replay.probabilities(records, data[4], "unregistered")
    with pytest.raises(ValueError, match="inventory"):
        replay.probabilities(records, {42: data[4][42]}, "best")
    records["long192", 42]["last"][0][1] = float("nan")
    with pytest.raises(ValueError, match="Dev scores"):
        replay.probabilities(records, data[4], "last")
    records.pop(("focus", 100))
    with pytest.raises(ValueError, match="inventory"):
        replay.probabilities(records, data[4], "best")


def test_pinned_confusion_and_ce_are_independent(monkeypatch):
    seed = replay.SEEDS[0]
    ce = replay.CE["best"]["b_long"][0]
    result = {("b_long", seed): (None, {"dev_ce": ce}, None, [[42]])}
    digest = replay._anchor("best", result, True)
    with pytest.raises(ValueError, match="confusion mismatch"):
        replay._anchor("best", result, False)
    monkeypatch.setitem(replay.CONFUSION, "best", digest)
    result["b_long", seed][1]["dev_ce"] += 1e-13
    assert replay._anchor("best", result, False) == digest
    result["b_long", seed][1]["dev_ce"] += 1e-6
    with pytest.raises(ValueError, match="CE mismatch"):
        replay._anchor("best", result, False)
