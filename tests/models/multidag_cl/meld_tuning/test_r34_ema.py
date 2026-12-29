"""Synthetic EMA trajectories and MELD deployment replay without dataset access."""
from copy import deepcopy
from io import BytesIO

import pytest
import torch
from torch import nn

from scripts.runtime.multidag_cl_meld_tuning import r34_ema, variants
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([-13., 123.], dtype=torch.float64))
        self.register_buffer("running", torch.zeros(2))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))


@pytest.mark.parametrize("decay", [.90, .95, .98, .99, .995])
def test_fixed_post_step_trajectory_and_resume(decay):
    live = _Tiny().train()
    rng = torch.get_rng_state()
    ema = r34_ema.EMA(live, decay)
    assert not ema.model.training and not ema.model.weight.requires_grad
    assert live.training and live.weight.requires_grad and ema.steps == 0
    assert ema.model.weight.data_ptr() != live.weight.data_ptr()
    expected = None
    for step in range(1, 7):
        with torch.no_grad():
            live.weight.copy_(torch.tensor([step, -step**2]))
            live.count.add_(1)
            live.running.fill_(step)
        parameter = live.weight.detach().clone()
        expected = parameter if step == 1 else decay*expected + (1.-decay)*parameter
        ema.update(live)
        torch.testing.assert_close(ema.model.weight, expected, rtol=0, atol=1e-13)
        assert torch.equal(live.weight, parameter)
        assert ema.model.weight.grad is None and live.weight.grad is None
        assert ema.steps == step == ema.model.count.item()
        assert torch.equal(ema.model.running, live.running)
        if step == 3:
            snapshot = ema.state_dict()
            buf = BytesIO()
            torch.save(snapshot, buf)
            buf.seek(0)
            restored = r34_ema.EMA(live, decay)
            restored.load_state_dict(torch.load(buf, weights_only=True, map_location="cpu"), step)
        if step > 3:
            restored.update(live)
            assert restored.steps == step
            assert torch.equal(restored.model.weight, ema.model.weight)
            assert snapshot["model"]["count"].item() == 3
    assert torch.equal(rng, torch.get_rng_state())


def test_invalid_shadow_rejected_before_restore():
    live = _Tiny()
    for invalid in (0., .901, 1., True, float("nan")):
        with pytest.raises(ValueError, match="EMA"):
            r34_ema.EMA(live, invalid)
    ema = r34_ema.EMA(live, .95)
    ema.update(live)
    state = ema.state_dict()
    r34_ema.validate(state, .95, 1, live.state_dict())
    broken = [None, {}, dict(state, steps=True), dict(state, steps=2),
              dict(state, decay=.90), dict(state, extra=0)]
    for value in (None, torch.zeros(1), torch.zeros(2), torch.full_like(live.weight, float("nan"))):
        broken.append(dict(state, model=dict(state["model"], weight=value)))
    missing = deepcopy(state)
    del missing["model"]["count"]
    broken.append(missing)
    for case in broken:
        with pytest.raises(ValueError, match="EMA"):
            ema.load_state_dict(case, 1)
        assert ema.steps == 1 and torch.equal(ema.model.weight, live.weight)


def test_meld_ema_isolated_from_optimizer_and_deployable():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            live = variants.build(42, 0.).train()
            ema = r34_ema.EMA(live, .95)
            optimizer = torch.optim.AdamW(live.parameters(), lr=.001, foreach=False)
            inputs = _synthetic(42, "cpu")
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                live(*inputs)["logits"].square().sum().backward()
                optimizer.step()
                grads = [p.grad.clone() if p.grad is not None else None for p in live.parameters()]
                rng = torch.get_rng_state()
                ema.update(live)
                assert torch.equal(rng, torch.get_rng_state())
                assert all(p.grad is g or torch.equal(p.grad, g) for p, g in zip(live.parameters(), grads))
                assert all(not p.requires_grad and p.grad is None for p in ema.model.parameters())
                matches = all(torch.equal(q, p) for q, p in zip(ema.model.parameters(), live.parameters()))
                assert matches == (step == 0)
            with torch.no_grad():
                scores = ema.model(*inputs)["logits"]
                assert torch.equal(ema.model.deployment()(*inputs)["logits"], scores)
                restored = variants.build(42, 0.).eval()
                restored.load_state_dict(ema.state_dict()["model"], strict=True)
                assert torch.equal(restored.deployment()(*inputs)["logits"], scores)
                assert live.training and not ema.model.training
    finally:
        torch.set_num_threads(threads)
