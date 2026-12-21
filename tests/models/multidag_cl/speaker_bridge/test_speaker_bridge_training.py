"""Replay the control updates, validate branch accounting and the E8 schedule boundary."""
from copy import deepcopy

import pytest
import torch

from scripts.runtime.multidag_cl_speaker_bridge import training as train, model
from scripts.runtime.multidag_cl_speaker_bridge.spec import NEW, PAIRED
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_speaker_bands import model as bands


def _update(net, mode, index=0):
    opt = torch.optim.AdamW(net.parameters(), lr=.0005, foreach=False, weight_decay=0, eps=1e-6)
    x = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(2026, "cpu")))
    y = x["speakers"].remainder(7)
    torch.manual_seed(9)
    loss, extra = train.meld_step(net.train(), x, y, mode, index)
    rng = torch.get_rng_state()
    loss.backward()
    norm = train.clip_gradients(net, mode, extra)
    train.optimizer_step(opt, mode, index, 33, extra)
    step = dict(loss=float(loss.detach()), gradient_norm=float(norm), **extra)
    train.validate_meld(step, mode, index)
    return step, rng


@pytest.mark.parametrize("mode", NEW)
def test_gradient_flow_and_branch_protocol(mode):
    net = model.meld_model(mode)
    row, rng = _update(net, mode)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert row["learning_rate"] == .0005
    if mode == "shield":
        assert "branch" not in row
    else:
        branch = row["branch"]
        factor = .5 if mode == "shared" else 1.
        assert (branch["primary"] + branch["alternate"]) * factor == pytest.approx(row["loss"])
        bad = deepcopy(row)
        bad["branch"]["alternate"] += .2
        with pytest.raises(ValueError):
            train.validate_meld(bad, mode, 0)
        if mode != "shared":
            bad = deepcopy(row)
            bad["branch"]["clip_norms"][0] = float("inf")
            with pytest.raises(ValueError, match="clipping"):
                train.validate_meld(bad, mode, 0)
    if mode == "shared":
        return
    control = bands.meld_model("cool" if mode == "side" else "delta")
    _, reference = _update(control, "cool" if mode == "side" else "delta")
    assert torch.equal(rng, reference)
    actual = dict(net.named_parameters())
    assert all(torch.equal(p, actual[k]) for k, p in control.named_parameters())
    if mode in PAIRED:
        peer = bands.meld_model("cool")
        _update(peer, "cool")
        assert all(torch.equal(p, actual["peer."+k]) for k, p in peer.named_parameters())


@pytest.mark.parametrize("n", [7, 33])
@pytest.mark.parametrize("mode", NEW)
def test_learning_rate_and_resume_at_first_changed_step(n, mode):
    def setup():
        x = torch.nn.Parameter(torch.ones(2))
        return x, torch.optim.AdamW([x], lr=.0005, foreach=False)
    x, opt = setup()
    for i in range(n * 8):
        x.grad = torch.tensor([1., -.1])
        extra = {}
        train.optimizer_step(opt, mode, i, n, extra)
        assert extra["learning_rate"] == .0005
    y, restored = setup()
    y.data.copy_(x.detach())
    restored.load_state_dict(deepcopy(opt.state_dict()))
    for i in [n * 8, n * 8 + 1]:
        for parameter, optimizer in [(x, opt), (y, restored)]:
            parameter.grad = torch.tensor([-.1, 1.])
            detail = {}
            train.optimizer_step(optimizer, mode, i, n, detail)
            expected = 5e-5 / 7 if mode in ("guard", "shield") else 5e-5
            assert detail["learning_rate"] == pytest.approx(expected)
            assert optimizer.param_groups[0]["lr"] == .0005
        assert torch.equal(x, y)


def test_only_epoch_boundaries_capture_anchor():
    calls = []
    class Monitor:
        finish_epoch = staticmethod(calls.append)
    for i in range(9*7):
        train.finish_step(Monitor(), i, 7)
    assert calls == list(range(1, 10))
