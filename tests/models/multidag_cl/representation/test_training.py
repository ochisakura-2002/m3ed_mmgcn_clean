"""The two pathways must agree on graph, augmentation, losses and restore indices."""
import pytest
import torch

from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_representation import training as t


@pytest.mark.parametrize("meld", [True, False])
def test_locked_dialogue_mask_without_advancing_any_global_stream(meld):
    suffix = "" if meld else "_features"
    features = {m + suffix: torch.ones(4, 6, 100) for m in ("text", "audio", "visual")}
    for v in features.values():
        v[:, -1].zero_()
        v[0, -2, 1:] = 0
    original = {k: v.clone() for k, v in features.items()}
    before = torch.get_rng_state()
    first = t.locked_inputs(features, "joint", 4, meld=meld)
    retry = t.locked_inputs(features, "locked", 4, meld=meld)
    second = t.locked_inputs(features, "joint", 5, meld=meld)
    for k, value in first.items():
        assert torch.equal(features[k], original[k]) and torch.equal(retry[k], value)
        assert torch.equal(value[:, 0], value[:, 3])
        assert not torch.equal(value[0], value[1]) and not torch.equal(value, second[k])
        assert torch.equal(value.ne(0).any(-1), original[k].ne(0).any(-1))
    assert not torch.equal(first["audio"+suffix], first["visual"+suffix])
    assert t.locked_inputs(features, "prototype", 4, meld=meld) is features
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("mode", t.ARMS[1:])
def test_deployment_and_training_meld(mode):
    source = _synthetic(t.SEED, torch.device("cpu"))
    args = dict(zip(("text", "audio", "visual", "speakers", "mask"), source))
    labels = args["speakers"].remainder(7)
    labels[:, :4] = torch.tensor([0, 1, 0, 2])
    baseline = t.meld_model("mass").eval()
    trial = t.meld_model(mode).eval()
    out = trial(**args)
    target = baseline(**args)
    assert "current" not in out
    for k in target:
        torch.testing.assert_close(out[k], target[k], atol=0, rtol=0)
    loss, step = t.meld_step(trial.train(), args, labels, mode, 12)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trial.parameters())
    if mode == "mass":
        assert not step
    else:
        detail = step["representation"]
        assert ("penalty" in detail) == (mode != "locked")
        assert detail["locked"] == (mode in {"locked", "joint"})
        with pytest.raises(ValueError):
            t.validate_detail(detail, mode, 13, loss.item(), 7)
        with pytest.raises(ValueError):
            t.validate_detail(detail, mode, 12, loss.item() + 1, 7)
        if "eligible" in detail:
            assert sum(detail["eligible"]) >= 8
            detail["eligible"][0] += 100
            with pytest.raises(ValueError):
                t.validate_detail(detail, mode, 12, loss.item(), 7)


def test_unknown_mode_and_negative_step_rejected():
    with pytest.raises(ValueError):
        t.graph("typo")
    with pytest.raises(ValueError):
        t.locked_inputs({}, "locked", -1, meld=False)
