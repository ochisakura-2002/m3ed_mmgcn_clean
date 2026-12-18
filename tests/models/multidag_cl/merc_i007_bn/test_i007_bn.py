"""SYNTHETIC_ONLY checks for B-N's independent tracks and prior-edge ledger."""

from copy import deepcopy
from math import sqrt

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.experimental.merc_i007_bn.model import AUX_KEYS, Model, directed_edges
from scripts.runtime.multidag_cl_merc_i007.recipe import objective


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _batch():
    speakers = torch.tensor([[8, 9, 8, 9, 9, 8, 8], [3, 3, 3, 3, 3, -1, -1]])
    mask = speakers >= 0
    generator = torch.Generator().manual_seed(100)
    batch = {f"{name}_features": torch.randn(2, 7, width, generator=generator) * mask[..., None]
             for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    return dict(batch, attention_mask=mask, speaker_ids_int=speakers, lengths=mask.sum(1))


def _reference_edges(factors, availability, speakers):
    batch, length, width = factors["T"].shape
    reference = {
        "nearest_position": torch.full((batch, length, 2), -1, dtype=torch.int64),
        "distance": torch.zeros(batch, length, 2, dtype=torch.int64),
        "valid_edges": torch.zeros(batch, length, 2, 2, dtype=torch.bool),
        "prior_n": torch.zeros(batch, length, 2, 2, dtype=torch.int64),
        "e": torch.zeros(batch, length, 2, 2, width, dtype=torch.float64),
        "d": torch.zeros(batch, length, 2, 2, width, dtype=torch.float64),
    }
    for b, dialogue in enumerate(speakers.tolist()):
        previous = [-1, -1]
        sums = torch.zeros(2, 2, 2, width, dtype=torch.float64)
        counts = torch.zeros(2, 2, 2, dtype=torch.int64)
        for i, speaker in enumerate(dialogue):
            if speaker < 0:
                break
            slot = int(speaker != dialogue[0])
            for relation, source in enumerate((previous[slot], previous[1 - slot])):
                reference["nearest_position"][b, i, relation] = source
                reference["prior_n"][b, i, relation] = counts[slot, relation]
                if source < 0:
                    continue
                reference["distance"][b, i, relation] = i - source
                for pair, name in enumerate("AV"):
                    if not (availability[b, i, 2] and availability[b, i, pair]
                            and availability[b, source, 2] and availability[b, source, pair]):
                        continue
                    reference["valid_edges"][b, i, relation, pair] = True
                    value = (factors["T"][b, source].double() * factors[name][b, i].double()
                             - factors[name][b, source].double() * factors["T"][b, i].double()) / (2 * sqrt(i - source))
                    ref_sum, ref_n = sums[slot, relation, pair], counts[slot, relation, pair]
                    reference["e"][b, i, relation, pair] = value
                    reference["d"][b, i, relation, pair] = value - ref_sum / (ref_n + 2)
                    sums[slot, relation, pair] += value
                    counts[slot, relation, pair] += 1
            previous[slot] = i
    return reference


def test_initialization_order_parameter_and_deployment_identity():
    random_state = torch.random.get_rng_state()
    model = Model()
    assert torch.equal(random_state, torch.random.get_rng_state())
    expected_names = [f"encoders.{m}.{key}" for m in "AVT" for key in ("input", "expand", "reduce", "factor")]
    expected_names += [f"tracks.{m}.readouts.{i}" for m in "AVT" for i in range(4)]
    expected_names += ["fc1", "fc2", "out", "auxiliary_heads.T", "auxiliary_heads.AV"]
    layers = dict(model.named_modules())
    assert expected_names == [name for name, layer in layers.items() if isinstance(layer, nn.Linear)]
    generator = torch.Generator().manual_seed(1000702)
    for name in expected_names:
        layer = layers[name]
        radius = 1 / sqrt(layer.in_features)
        expected = torch.empty_like(layer.weight).uniform_(-radius, radius, generator=generator)
        torch.testing.assert_close(layer.weight, expected, atol=0, rtol=0)
        if layer.bias is not None:
            assert layer.bias.count_nonzero() == 0
    named = list(model.named_parameters(remove_duplicate=False))
    assert len({p.untyped_storage().data_ptr() for _, p in named}) == len(named)
    assert sum(p.numel() for _, p in named) == 1718770
    assert sum(p.numel() for p in model.deployment().parameters()) == 1718182
    assert set(model.state_dict()) - set(model.deploy_state_dict()) == set(AUX_KEYS)
    bad = deepcopy(model.state_dict())
    bad["_extra_state"]["arm"] = "A-N"
    with pytest.raises(ValueError, match="identity"):
        model.load_state_dict(bad)


@torch.no_grad()
def test_exclusive_statistics_match_independent_loop_with_missing_observations():
    batch = _batch()
    mask = batch["attention_mask"]
    availability = mask[..., None].repeat(1, 1, 3)
    availability[0, 3, 2] = False
    availability[0, 4, 0] = False
    availability[1, 1, 1] = False
    model = Model().eval()
    output = model(**batch, availability=availability, collect_mechanism=True)
    expected = _reference_edges(output.factors, availability, batch["speaker_ids_int"])
    for key, target in expected.items():
        actual = output.interactions[key].to(target.dtype)
        if target.dtype == torch.float64:
            torch.testing.assert_close(actual, target, atol=1e-7, rtol=1e-6)
        else:
            torch.testing.assert_close(actual, target, atol=0, rtol=0)
    # Row 4 must use the missing text at row 3 as its nearest same-speaker
    # source, rather than search past it for an older observation.
    assert output.interactions["nearest_position"][0, 4, 0] == 3
    assert not output.interactions["valid_edges"][0, 4, 0].any()
    assert output.interactions["d"][0, 4, 0].count_nonzero() == 0
    views = model.views(output)
    for key in ("edge00", "edge01", "edge10", "z00", "z01", "z10"):
        torch.testing.assert_close(views[key][:, 0], output.logits_ta[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(output.logits_ta, model.deployment()(**batch, availability=availability).logits_ta,
                               atol=0, rtol=0)
    assert output.h_ta.shape == (2, 7, 2080)
    assert all(layer.shape == (2, 7, 352) for layer in output.layer_states)
    assert all(not layer._forward_pre_hooks for core in model.tracks.values() for layer in core.readouts)


def test_antisymmetry_and_gradient_into_older_edges():
    t = torch.tensor([[[1.], [0.], [0.]]], requires_grad=True)
    a = torch.tensor([[[0.], [1.], [0.]]], requires_grad=True)
    factors = {"T": t, "A": a, "V": torch.zeros_like(t)}
    available = torch.ones(1, 3, 3, dtype=torch.bool)
    occupied = torch.ones(1, 3, dtype=torch.bool)
    output = directed_edges(factors, available, occupied, occupied)
    inverse = directed_edges({**factors, "T": a, "A": t}, available, occupied, occupied)
    torch.testing.assert_close(output["e"], -inverse["e"], atol=0, rtol=0)
    assert output["e"][0, 1, 0, 0, 0].item() == .5
    assert output["d"][0, 1, 0, 0, 0].item() == .5
    torch.testing.assert_close(output["d"][0, 2, 0, 0, 0], torch.tensor(-1 / 6), atol=1e-7, rtol=0)
    grad_t, grad_a = torch.autograd.grad(output["d"][0, 2, 0, 0, 0], (t, a))
    torch.testing.assert_close(grad_t[0, 0, 0], torch.tensor(-1 / 6), atol=1e-7, rtol=0)
    torch.testing.assert_close(grad_a[0, 1, 0], torch.tensor(-1 / 6), atol=1e-7, rtol=0)


def test_independent_modalities_causal_gradient_and_groups():
    model = Model().eval()
    batch = _batch()
    batch["visual_features"].requires_grad_()
    out = model(**batch)
    gradient, = torch.autograd.grad(out.logits_ta[0, 1].square().sum(), batch["visual_features"])
    assert gradient[0, 2:].count_nonzero() == gradient[1].count_nonzero() == 0
    changed_visual = batch["visual_features"].detach().clone()
    changed_visual[0, 2:] += 2
    with torch.no_grad():
        changed = model(**dict(batch, visual_features=changed_visual))
        torch.testing.assert_close(changed.logits_ta[0, :2], out.logits_ta[0, :2], atol=0, rtol=0)
        for actual, previous in zip(changed.layer_states, out.layer_states):
            torch.testing.assert_close(actual[..., :112], previous[..., :112], atol=0, rtol=0)
            torch.testing.assert_close(actual[..., 192:], previous[..., 192:], atol=0, rtol=0)
        for index, modality in enumerate("AVT"):
            available = torch.zeros(2, 7, 3, dtype=torch.bool)
            available[..., index] = True
            observed = model(**batch, availability=available)
            assert observed.factors[modality].count_nonzero() > 0
            assert not observed.interactions["valid_edges"].any()
            assert all(x.count_nonzero() == 0 for m, x in observed.factors.items() if m != modality)
    model.train()
    calls = []
    handle = model.dropout.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    try:
        out = model(**batch)
    finally:
        handle.remove()
    assert calls == [(2, 7, 192)]
    labels = torch.full_like(out.mask, -100, dtype=torch.int64)
    labels[out.mask] = torch.arange(int(out.mask.sum())) % 6
    hard = F.cross_entropy(out.logits_ta[out.mask], labels[out.mask])
    losses, _, schedule = objective("B-N", 1, model, out, labels, hard)
    assert schedule["aux_weight"] == .25 and schedule["backward_scale"] == int(out.mask.sum()) / 690
    losses["backward_objective"].backward()
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        group = model.gradient_group(name)
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        groups[group] = groups.get(group, 0.0) + parameter.grad.norm().item()
    assert len(groups) == 20 and min(groups.values()) > 0
