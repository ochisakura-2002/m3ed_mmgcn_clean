"""Hand computations and model-level checks for causal speaker references."""

import json

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import BLOCKS, PRODUCT, SQRT2
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_speaker_reference.model import (
    MODES, ReferenceModel, _synthetic_inputs, probe, speaker_reference,
)


def _exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def _same(ids):
    return ids[:, :, None] == ids[:, None, :]


def test_hand_computation_three_people_missing_history_and_derivative():
    ids = torch.tensor([[5, 8, 2, 5, 5, 8, 5, 5]])
    x = torch.tensor([3, 11, 8, 9, 100, 4, 15, 18], dtype=torch.float64).view(1, 8, 1).requires_grad_()
    visible = torch.tensor([[True, True, True, True, False, True, True, True]])
    y = speaker_reference(x, _same(ids), visible)
    expected = x.new_tensor([3, 11, 8, 8, 0, 4 - 11/3, 12, 18 - 27/5])
    torch.testing.assert_close(y.flatten(), expected)
    grad, = torch.autograd.grad(y[0, -1, 0], x)
    torch.testing.assert_close(grad.flatten(), x.new_tensor([-0.2, 0, 0, -0.2, 0, 0, -0.2, 1]))


def test_kernel_uses_only_observed_strict_past_and_resets_per_dialogue():
    ids = torch.tensor([[31, 9, 31, 31], [31, 31, 9, 31]])
    visible = torch.tensor([[True, True, True, False], [False, True, True, True]])
    x = torch.arange(16, dtype=torch.float64).reshape(2, 4, 2).requires_grad_()
    y = speaker_reference(x, _same(ids), visible)
    _exact(y[0, 0], x[0, 0])
    _exact(y[1, 1], x[1, 1])
    _exact(y[0, 2], x[0, 2] - x[0, 0] / 3)
    _exact(y[1, 3], x[1, 3] - x[1, 1] / 3)
    assert not torch.count_nonzero(y[~visible])
    grads, = torch.autograd.grad(y[0, 2].sum(), x)
    _exact(grads[0, 0], x.new_full((2,), -1/3))
    assert not torch.count_nonzero(grads[1])
    assert not torch.count_nonzero(grads[0, [1, 3]])
    assert torch.autograd.gradcheck(lambda t: speaker_reference(t, _same(ids), visible), x)


def _direct_product(factors, ids, available, m):
    # An independent loop uses only actually visible observations, including
    # previous frames for which the text was unavailable.
    out = torch.zeros_like(factors["T"])
    for b, row in enumerate(ids.tolist()):
        for i, current in enumerate(row):
            if not (available[b, i, 2] and available[b, i, BLOCKS.index(m)]):
                continue
            prior = [factors[m][b, j] for j in range(i)
                     if row[j] == current and available[b, j, BLOCKS.index(m)]]
            value = factors[m][b, i]
            if prior:
                value = value - torch.stack(prior).sum(0) / (len(prior) + 2)
            out[b, i] = factors["T"][b, i] * value
    return out


def test_missing_frames_correct_only_product_paths_and_preserve_original_graph():
    net = ReferenceModel(2026, "reference").eval()
    data = _synthetic_inputs(2026, "cpu")
    visible = torch.ones((*data["attention_mask"].shape, 3), dtype=torch.bool)
    visible[0, 0, 2] = False  # audio and video still observed
    visible[0, 2, 1] = False  # at item 3, audio has two references and video just one
    visible[1, 0, 0] = False  # different source support in the second dialogue
    data["availability"] = visible
    out = net(**data, collect_mechanism=True)
    base = SeededTrack(PRODUCT, seed=2026).eval()
    original = base(**data, collect_mechanism=True)
    for attr in ("encoded_modalities", "auxiliary", "factors"):
        for k, value in getattr(original, attr).items():
            _exact(getattr(out, attr)[k], value)
    _exact(out.availability, original.availability)
    _exact(out.adjacency, original.adjacency)
    assert not out.availability[~out.mask].any()
    products = []
    for m in ("A", "V"):
        pair = _direct_product(original.factors, data["speaker_ids_int"], out.availability, m)
        torch.testing.assert_close(out.interactions["T" + m], pair)
        products.append(pair)
    q = base.interaction(torch.cat(products, -1)) / SQRT2
    torch.testing.assert_close(out.interactions["q"], q)
    assert not torch.allclose(out.interactions["q"], original.interactions["q"])
    h0 = torch.cat((*original.encoded_modalities.values(), q), dim=-1)
    relations = base.relation_builder.build(data["speaker_ids_int"], out.mask)
    layers = base.graph_core(h0, out.adjacency, relations, out.mask)
    torch.testing.assert_close(out.h_ta, torch.cat((h0, *layers), dim=-1))
    for i, layer in enumerate(layers, start=1):
        parts = out.readout_components
        summed = parts[f"track_p_depth_{i}"] + parts[f"track_q_depth_{i}"]
        torch.testing.assert_close(summed, layer, atol=2e-5, rtol=2e-5)
    # Respect both masks in the backward pass. Earlier audio receives the
    # current text gradient scaled by -1/4, video only at the first frame.
    target = out.interactions["TA"][0, 3].sum() + out.interactions["TV"][0, 3].sum()
    audio, video, text = torch.autograd.grad(target, tuple(out.factors[k] for k in BLOCKS))
    t = out.factors["T"][0, 3]
    wanted_a, wanted_v = torch.zeros_like(audio), torch.zeros_like(video)
    wanted_a[0, 3] = wanted_v[0, 3] = t
    wanted_a[0, 0] = wanted_a[0, 2] = -t / 4
    wanted_v[0, 0] = -t / 3
    torch.testing.assert_close(audio, wanted_a)
    torch.testing.assert_close(video, wanted_v)
    assert not torch.count_nonzero(text[0, :3])


@pytest.mark.parametrize("active", ["A", "V", "T", "AV", "TA", "TV", "TAV"])
@torch.no_grad()
def test_modality_selectors(active):
    data = _synthetic_inputs(42, "cpu")
    net = ReferenceModel(42, "reference").eval()
    out = net(**data, active_modalities=active)
    for m in ("A", "V"):
        expected = _direct_product(out.factors, data["speaker_ids_int"], out.availability, m)
        torch.testing.assert_close(out.interactions["T" + m], expected)
    if active in ("T", "A", "V", "AV"):
        baseline = SeededTrack(PRODUCT, seed=42).eval()(**data, active_modalities=active)
        _exact(out.logits_ta, baseline.logits_ta)


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_prefix_padding_dialogue_boundaries_and_speaker_renaming(mode):
    model = ReferenceModel(2026, mode).eval()
    data = _synthetic_inputs(2026, "cpu")
    full = model(**data)
    assert not torch.count_nonzero(full.h_ta[~full.mask])
    for b, length in enumerate(data["lengths"].tolist()):
        for t in range(1, length + 1):
            prefix = {k: v[b:b+1, :t] for k, v in data.items() if v.ndim == 2 or v.ndim == 3}
            prefix["lengths"] = torch.tensor([t])
            torch.testing.assert_close(model(**prefix).logits_ta, full.logits_ta[b:b+1, :t], atol=2e-5, rtol=2e-5)
    data["speaker_ids_int"] = 43 - data["speaker_ids_int"]
    _exact(model(**data).logits_ta, full.logits_ta)
    data["speaker_ids_int"][0, 0] = 21
    with pytest.raises(ValueError, match="two speaker"):
        model(**data)


def test_speaker_mode_matches_frozen_training_forward_backward_and_dropout():
    data = _synthetic_inputs(42, "cpu")
    baseline = SeededTrack(PRODUCT, seed=42)
    control = ReferenceModel(42, "speaker")
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        for model in (baseline, control):
            torch.set_rng_state(state)
            out = model(**data)
            loss = out.logits_ta.square().sum() + sum(v.square().sum() for v in out.auxiliary.values())
            loss.backward()
            if model is baseline:
                expected, rng = out.logits_ta, torch.get_rng_state()
            else:
                _exact(out.logits_ta, expected)
                assert torch.equal(rng, torch.get_rng_state())
    for p, q in zip(baseline.parameters(), control.parameters()):
        _exact(p.grad, q.grad)


@pytest.mark.parametrize("mode", MODES)
def test_checkpoint_identity_training_gradients_and_trained_weight_deployment(mode):
    net = ReferenceModel(3407, mode)
    data = _synthetic_inputs(3407, "cpu")
    out = net(**data)
    loss = out.logits_ta.square().sum() + sum(v.square().sum() for v in out.auxiliary.values())
    loss.backward()
    with torch.no_grad():
        for p in net.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            p.add_(p.grad, alpha=-1e-5)
        deployed = net.deployment()
        _exact(deployed(**data).logits_ta, net.eval()(**data).logits_ta)
        assert not hasattr(deployed, "auxiliary_heads")
    state = net.state_dict()
    assert state["_extra_state"]["mode"] == mode
    restored = ReferenceModel(3407, mode)
    restored.load_state_dict(state)
    _exact(restored.eval()(**data).logits_ta, net(**data).logits_ta)
    other = "reference" if mode == "speaker" else "speaker"
    for candidate in (ReferenceModel(3407, other), ReferenceModel(42, mode), deployed, SeededTrack(PRODUCT, seed=3407)):
        with pytest.raises(ValueError, match="identity"):
            candidate.load_state_dict(state, strict=False)


def test_invalid_inputs_are_rejected():
    for args in [(2026, "turn"), (2010, "reference"), (2026, "speaker", 1)]:
        with pytest.raises(ValueError):
            ReferenceModel(*args)
    net = ReferenceModel(2026, "reference")
    data = _synthetic_inputs(2026, "cpu")
    for bad in ({"active_modalities": "XV"}, {"availability": torch.ones(3, 5, 3)},
                {"lengths": data["lengths"].float()}, {"lengths": data["lengths"] + 1}):
        with pytest.raises(ValueError):
            net(**{**data, **bad})
    data["audio_features"][2, 3, 0] = 1.0
    with pytest.raises(ValueError, match="padding"):
        net(**data)


def test_probe_preserves_random_stream_and_counts():
    before = torch.get_rng_state()
    result = json.loads(json.dumps(probe(2026, "cpu")))
    assert torch.equal(torch.get_rng_state(), before)
    assert result["status"] == "PASS" and result["synthetic_only"]
    assert result["modes"] == ["speaker", "reference"]
    for mode in MODES:
        assert result["training_parameters"][mode] == 2326402
        assert result["deployment_parameters"][mode] == 2325238
