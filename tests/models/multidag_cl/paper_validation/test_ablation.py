"""Synthetic CPU tests of R18 interventions on native R16 candidates."""

from copy import deepcopy

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import FACTOR, SQRT2
from scripts.runtime.multidag_cl_paper_validation.ablation import MODES, model_for, set_strength
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_speaker_bridge import model as bridge
from scripts.runtime.multidag_cl_speaker_bridge.spec import parameter_counts
from scripts.runtime.multidag_cl_speaker_bridge.training import _alternate


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(params=[False, True], ids=["iemocap", "meld"])
def batch(request):
    if request.param:
        inputs = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(2026, "cpu")))
        return True, dict(inputs, return_current=True), inputs["mask"]
    inputs = _synthetic_inputs(2026, "cpu")
    mask = inputs["attention_mask"]
    visible = mask[..., None].expand(-1, -1, 3).clone()
    visible[0, 1, 0] = visible[0, 2, 1] = visible[1, 0, 2] = False
    return False, dict(inputs, availability=visible, collect_mechanism=True), mask


def _current(out):
    return out["current"] if isinstance(out, dict) else out.interactions["current"]


def _exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def _reference(meld):
    return bridge.meld_model("shared", 2026) if meld else bridge.candidate(2026, "shared")


@pytest.mark.parametrize("mode", MODES)
def test_paired_initialization_replay_gradients_and_round_trip(batch, mode):
    meld, data, mask = batch
    ref = _reference(meld)
    rng = torch.get_rng_state()
    model = model_for(mode, meld=meld)
    _exact(torch.get_rng_state(), rng)
    assert model.ablation == mode and model.mode == "shared"
    assert list(dict(model.named_parameters())) == list(dict(ref.named_parameters()))
    _exact(dict(model.named_parameters()), dict(ref.named_parameters()))
    model.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        model.change.weight.normal_(std=0.08)
    ref.load_state_dict(model.state_dict(), strict=True)
    before = torch.get_rng_state()
    alt = _alternate(model, "shared", data)
    _exact(torch.get_rng_state(), before)
    primary = model(**data)
    after_primary = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(before)
        ref_alt = _alternate(ref, "shared", data)
        ref_primary = ref(**data)
        _exact(torch.get_rng_state(), after_primary)
    if mode in ("shared", "no_prototype", "no_aux"):
        _exact(bridge._logits(alt), bridge._logits(ref_alt))
        _exact(bridge._logits(primary), bridge._logits(ref_primary))
    if mode == "half_delta":
        assert not torch.equal(bridge._logits(alt), bridge._logits(ref_alt))
        torch.testing.assert_close(_current(alt), (_current(ref_primary) + _current(ref_alt)) * .5)
    same = mode in ("no_change", "no_context")
    assert torch.equal(bridge._logits(primary), bridge._logits(alt)) == same
    objective = (bridge._logits(primary).sum() + bridge._logits(alt).sum()) * 0.5
    objective.backward()
    grad = model.change.weight.grad
    assert torch.isfinite(grad).all()
    assert bool(grad.count_nonzero()) == (mode not in ("no_change", "no_context"))
    if mode == "no_modulation":
        assert not grad[:, 3 * FACTOR:].count_nonzero()

    with torch.no_grad():
        model.eval()
        expected = bridge._logits(model(**data))
        assert torch.isfinite(expected).all() and not expected[~mask].count_nonzero()
        clone = model_for(mode, meld=meld).eval()
        clone.load_state_dict(deepcopy(model.state_dict()), strict=True)
        deployed = clone.deployment()
        _exact(bridge._logits(clone(**data)), expected)
        _exact(bridge._logits(deployed(**data)), expected)
        assert not deployed.training and not hasattr(deployed, "auxiliary_heads")
        assert tuple(sum(p.numel() for p in m.parameters()) for m in (model, deployed)) == parameter_counts(
            "shared", meld)
        if mode in ("shared", "no_prototype", "no_aux", "half_delta"):
            _exact(expected, bridge._logits(ref.eval()(**data)))
        else:
            assert not torch.allclose(expected, bridge._logits(ref.eval()(**data)))
        changed = deepcopy(data)
        changed["text" if meld else "text_features"][0, 2:].neg_()
        _exact(bridge._logits(deployed(**changed))[:, :2], expected[:, :2])
        with pytest.raises(ValueError):
            clone.alternate(**data)


@torch.no_grad()
def test_post_tanh_strength_on_strict_r16_state(batch):
    meld, data, _ = batch
    original = _reference(meld).eval()
    original.change.weight.normal_(std=0.5)
    state = deepcopy(original.state_dict())
    model = model_for("shared", meld=meld).eval()
    model.load_state_dict(state, strict=True)
    base = _current(original(**data, without_change=True))
    raw = bridge.meld_model("delta", 2026) if meld else bridge.candidate(2026, "delta")
    for key, param in raw.named_parameters():
        param.copy_(original.get_parameter(key))
    full = _current(raw.eval()(**data))
    assert not torch.allclose(base, full)
    for alpha, expected in [(0, base), (0.5, _current(original(**data))), (1, full)]:
        assert set_strength(model, alpha) is model
        _exact(_current(model(**data)), expected)
        _exact(_current(model.deployment()(**data)), expected)
        _exact(model.change.weight, state["change.weight"])


@torch.no_grad()
def test_additive_inputs_and_missing_endpoints(batch):
    meld, data, mask = batch
    model = model_for("no_product", meld=meld).eval()
    if meld:
        visible = torch.stack((data["audio"].ne(0).any(-1), data["visual"].ne(0).any(-1), mask), -1)
        factors = {m: model.encoders[m](data[key], visible[..., i])[1]
                   for i, (m, key) in enumerate(zip("AVT", ("audio", "visual", "text")))}
    else:
        visible = data["availability"]
        factors = model(**data).factors
    summed = [(factors["T"] + factors[m]) / SQRT2 * (visible[..., 2] & visible[..., i])[..., None]
              for i, m in enumerate(("A", "V"))]
    expected = model.interaction(torch.cat(summed, -1)) / SQRT2
    _exact(_current(model(**data))[..., -FACTOR:], expected)


@torch.no_grad()
def test_adjacent_change_and_true_speaker_tracks(batch):
    meld, data, mask = batch
    key = "speakers" if meld else "speaker_ids_int"
    ids = data[key]
    renamed = dict(data, **{key: torch.where(mask, 0, ids)})
    model = model_for("adjacent", meld=meld).eval()
    model.change.weight.normal_(std=0.1)
    ref = _reference(meld).eval()
    ref.load_state_dict(model.state_dict(), strict=True)
    _exact(_current(model(**data)), _current(ref(**renamed)))
    _exact(bridge._logits(model(**data, without_change=True)), bridge._logits(ref(**data, without_change=True)))
    anonymous = model_for("no_tracks", meld=meld).eval()
    anonymous.load_state_dict(model.state_dict(), strict=True)
    _exact(_current(anonymous(**data)), _current(ref(**data)))
    assert not torch.equal(_current(anonymous(**data)), _current(anonymous(**renamed)))
    _exact(bridge._logits(anonymous(**data, without_change=True)),
           bridge._logits(anonymous(**renamed, without_change=True)))


@torch.no_grad()
def test_balanced_readout_and_no_context(batch):
    meld, data, _ = batch
    model = model_for("no_tracks", meld=meld).eval()
    captured = []
    model.graph_core.readouts[0].register_forward_pre_hook(lambda _, x: captured.append(x[0]))
    node = _current(model(**data))
    first, second = captured[0].chunk(2, dim=-1)
    # Receiver 1 sees (h0[0]+h0[1])/2 + 0.1*h0[1]. Split only the first term's past.
    torch.testing.assert_close(second[0, 1], 0.25 * node[0, 0])
    torch.testing.assert_close(first[0, 1], 0.6 * node[0, 1] + 0.25 * node[0, 0])
    local = model_for("no_context", meld=meld).eval()
    local.change.weight.normal_(std=0.1)
    changed = deepcopy(data)
    changed["text" if meld else "text_features"][0, 0].neg_()
    expected = bridge._logits(local(**data))
    actual = bridge._logits(local(**changed))
    assert not torch.equal(expected[0, 0], actual[0, 0])
    _exact(expected[:, 1:], actual[:, 1:])


def test_invalid_options():
    for kwargs in (dict(mode="unknown"), dict(mode="shared", seed=2025), dict(mode="shared", meld=1)):
        with pytest.raises(ValueError):
            model_for(**kwargs)
    model = model_for("shared")
    for strength in (-1, 0.25, float("nan"), True):
        with pytest.raises(ValueError):
            set_strength(model, strength)


@torch.no_grad()
def test_no_balance_is_the_original_unscaled_projection(batch):
    meld, data, _ = batch
    raw = bridge.meld_model("speaker", 2026) if meld else bridge.candidate(2026, "speaker")
    model = model_for("no_balance", meld=meld).eval()
    model.change.weight.normal_(std=0.1)
    expected = _reference(meld).eval()
    expected.load_state_dict(model.state_dict(), strict=True)
    expected.graph_core = raw.graph_core
    _exact(bridge._logits(model(**data)), bridge._logits(expected(**data)))


@torch.no_grad()
def test_no_modulation_matches_zeroing_only_text_delta_columns(batch):
    meld, data, _ = batch
    model = model_for("no_modulation", meld=meld).eval()
    model.change.weight.normal_(std=0.1)
    expected = _reference(meld).eval()
    expected.load_state_dict(model.state_dict(), strict=True)
    expected.change.weight[:, 3 * FACTOR:].zero_()
    _exact(bridge._logits(model(**data)), bridge._logits(expected(**data)))
