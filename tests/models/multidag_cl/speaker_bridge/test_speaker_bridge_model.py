"""Synthetic CPU regressions for single-graph inference and paired training."""

from copy import deepcopy

import pytest
import torch

from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_speaker_bands import model as bands
from scripts.runtime.multidag_cl_speaker_bridge import model as bridge
from scripts.runtime.multidag_cl_speaker_bridge.spec import (
    ARMS, CONTROLS, MELD_MODES, PAIRED, VIEWS, parameter_counts,
)


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(161)
            yield
    finally:
        torch.set_num_threads(threads)


def _model(mode, meld, module=bridge):
    return module.meld_model(mode, 2026) if meld else module.candidate(2026, mode)


def _inputs(meld):
    if meld:
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(161, "cpu")),
                    return_current=True)
    data = _synthetic_inputs(161, "cpu")
    visible = data["attention_mask"][..., None].expand(-1, -1, 3).clone()
    visible[0, 1, 0] = visible[0, 2, 1] = visible[1, 0, 2] = False
    return dict(data, availability=visible)


def _forward(run, data, **kwargs):
    out = run(**data, **kwargs)
    if "mask" in data:
        return out["logits"], out["current"], tuple(out[k] for k in ("text_logits", "av_logits") if k in out)
    return out.logits_ta, out.layer_states[0], tuple(out.auxiliary.values())


def _exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_probe_counts_and_random_stream():
    before = torch.get_rng_state()
    report = bridge.probe(2026, "cpu")
    _exact(before, torch.get_rng_state())
    assert report["status"] == "PASS" and report["synthetic_only"]
    for key, modes in (("iemocap", ARMS), ("meld", MELD_MODES)):
        counts = {m: parameter_counts(m, key == "meld") for m in modes}
        assert report[key] == {
            "modes": list(modes),
            "training_parameters": {m: pair[0] for m, pair in counts.items()},
            "deployment_parameters": {m: pair[1] for m, pair in counts.items()},
        }


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_controls_and_shield_match_original_training(meld):
    data = _inputs(meld)
    for mode in (*CONTROLS, "shield"):
        model = _model(mode, meld)
        original = _model("delta" if mode == "shield" else mode, meld, bands)
        assert type(model) is type(original)
        _exact(dict(model.named_parameters()), dict(original.named_parameters()))
        with torch.random.fork_rng(devices=[]):
            expected = _forward(original.train(), data)
            after = torch.get_rng_state()
        _exact(_forward(model.train(), data), expected)
        _exact(torch.get_rng_state(), after)


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", [*VIEWS, *PAIRED])
def test_replayed_dropout_and_gradient_routing(mode, meld):
    model, data = _model(mode, meld).train(), _inputs(meld)
    control, delta = _model("cool", meld), _model("delta", meld)
    with torch.no_grad():
        model.change.weight.normal_(std=.1)
        delta.change.weight.copy_(model.change.weight)
    calls = []
    model.classifier[4].register_forward_hook(lambda *args: calls.append("main"))
    if mode in PAIRED:
        model.peer.classifier[4].register_forward_hook(lambda *args: calls.append("peer"))
    with torch.random.fork_rng(devices=[]):
        main = _forward(model, data)
        assert calls == ["main"]
        after = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        alt = _forward(model.alternate, data)
        _exact(after, torch.get_rng_state())
    assert calls == ["main", "peer" if mode in PAIRED else "main"]
    for run, expected in ((delta, main if mode in PAIRED else alt), (control, alt if mode in PAIRED else main)):
        with torch.random.fork_rng(devices=[]):
            _exact(_forward(run, data), expected)
            _exact(after, torch.get_rng_state())
    main[0].sum().backward()
    assert (model.change.weight.grad is None) == (mode in VIEWS)
    assert model.interaction.weight.grad.count_nonzero()
    if mode in PAIRED:
        assert all(p.grad is None for p in model.peer.parameters())
    model.zero_grad(set_to_none=True)
    alt[0].sum().backward()
    active = {k for k, p in model.named_parameters() if p.grad is not None}
    if mode == "side":
        assert active == {"change.weight"}
    elif mode == "shared":
        assert {"interaction.weight", "classifier.0.weight", "change.weight"} <= active
    else:
        assert all(k.startswith("peer.") for k in active)
        assert "peer.classifier.0.weight" in active
    for k in active:
        grad = model.get_parameter(k).grad
        assert torch.isfinite(grad).all() and grad.count_nonzero()


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", VIEWS)
@torch.no_grad()
def test_half_after_tanh_and_single_deployed_view(meld, mode):
    model, data = _model(mode, meld).eval(), _inputs(meld)
    model.change.weight.normal_(std=1.)
    shifts = []
    model.change.register_forward_hook(lambda m, args, y: shifts.append(y))
    base = _forward(model, data, without_change=True)[1]
    actual, current, _ = _forward(model, data)
    assert len(shifts) == 1 and shifts[0].abs().max() > .9
    _exact(current[..., :-64], base[..., :-64])
    _exact(current[..., -64:], base[..., -64:] + .5 * shifts[0])
    deployed = model.deployment()
    _exact(model.change.weight, deployed.change.weight)
    _exact(_forward(deployed, data), (actual, current, ()))


def _midpoint(model):
    peer = dict(model.peer.named_parameters())
    return {k: (p + peer.get(k, 0.)) / 2 for k, p in model.named_parameters() if not k.startswith("peer.")}


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", PAIRED)
@torch.no_grad()
def test_raw_pair_and_single_graph_midpoint(mode, meld):
    model, data = _model(mode, meld).eval(), _inputs(meld)
    model.change.weight.normal_(std=.1)
    model.peer.classifier[5].bias[0].add_(.75)
    model.peer.graph_core.readouts[0].weight.mul_(1.25)
    before, rng = deepcopy(model.state_dict()), torch.get_rng_state()
    raw = model.raw_pair(**data)
    expected = _model("delta", meld).eval()
    for name, p in expected.named_parameters():
        p.copy_(model.get_parameter(name))
    _exact(raw, (_forward(expected, data)[0], _forward(model.peer, data)[0]))
    midpoint = _midpoint(model)
    for name, p in expected.named_parameters():
        p.copy_(midpoint[name])
    target = _forward(expected, data)
    assert not torch.allclose(target[0], (raw[0] + raw[1]) / 2)
    calls = []
    model.graph_core.register_forward_hook(lambda *args: calls.append("graph"))
    model.classifier[4].register_forward_hook(lambda *args: calls.append("classifier"))
    model.peer.graph_core.register_forward_hook(lambda *args: calls.append("peer"))
    _exact(_forward(model, data), target)
    assert calls == ["graph", "classifier"]
    deployed = model.deployment()
    assert not deployed.training and not hasattr(deployed, "peer") and not hasattr(deployed, "auxiliary_heads")
    assert not list(deployed.named_buffers())
    _exact(dict(deployed.named_parameters()), dict(expected.deployment().named_parameters()))
    _exact(_forward(deployed, data), (*target[:2], ()))
    _exact(torch.get_rng_state(), rng)
    after = model.state_dict()
    assert after.pop("_extra_state", None) == before.pop("_extra_state", None)
    _exact(after, before)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_full_epoch_anchor_restores_without_mutating_training_parameters(meld):
    model, data = _model("full", meld).eval(), _inputs(meld)
    with pytest.raises(ValueError, match="anchor"):
        model.finish_epoch(9)
    model.finish_epoch(7)
    model.change.weight.normal_(std=.04)
    model.peer.interaction.weight.mul_(.9)
    anchor = _midpoint(model)
    model.finish_epoch(8)
    for k, v in model.deployment().named_parameters():
        _exact(v, anchor[k])
    model.change.weight.add_(.01)
    model.peer.interaction.weight.add_(.01)
    model.classifier[5].bias[1].add_(1.)
    live, midpoint = deepcopy(dict(model.named_parameters())), _midpoint(model)
    raw = model.raw_pair(**data)
    for epoch in (9, 12, 30):
        model.finish_epoch(epoch)
        _exact(dict(model.named_parameters()), live)
        _exact(model.raw_pair(**data), raw)
        deployed = model.deployment()
        for k, value in deployed.named_parameters():
            _exact(value, anchor[k] + (midpoint[k] - anchor[k]) / (epoch - 7))
        state = deepcopy(model.state_dict())
        assert {k for k, v in state.items() if not torch.is_tensor(v)} == (set() if meld else {"_extra_state"})
        restored = _model("full", meld).eval()
        restored.load_state_dict(state, strict=True)
        _exact(_forward(restored, data), _forward(model, data))
        _exact(_forward(restored.deployment(), data), _forward(deployed, data))
        _exact(_forward(deployed, data)[0], _forward(model, data)[0])
        model = restored


@pytest.mark.parametrize("mode", [*VIEWS, *PAIRED])
def test_iemocap_mechanism_gradients_and_hidden_features(mode):
    model, data = _model(mode, False).eval(), _inputs(False)
    with torch.no_grad():
        model.change.weight.normal_(std=.025)
    if mode == "full":
        model.finish_epoch(8)
        model.finish_epoch(11)
    out = model(**data, collect_mechanism=True)
    assert len(out.readout_components) == 8 and set(out.auxiliary) == {"T", "AV"}
    targets = [model.change.weight, model.interaction.weight, out.interactions["current"]]
    if mode in PAIRED:
        targets.append(model.peer.interaction.weight)
    grads = torch.autograd.grad(out.logits_ta.sum(), targets)
    assert all(g.count_nonzero() and torch.isfinite(g).all() for g in grads)
    hidden = deepcopy(data)
    hidden["audio_features"][0, 1].add_(100.)
    hidden["visual_features"][0, 2].add_(100.)
    hidden["text_features"][1, 0].add_(100.)
    _exact(out.logits_ta, model(**hidden).logits_ta)
    _exact(out.logits_ta, model.deployment()(**data, collect_mechanism=True).logits_ta)
