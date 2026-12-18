"""SYNTHETIC_ONLY checks for P-R's full graph, initialization and projection."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.experimental.merc_i007_pr.model import AUX_KEYS, Model
from scripts.runtime.multidag_cl_merc_i007.recipe import objective


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _batch():
    speakers = torch.tensor([[9, 4, 4, 9], [10, 10, -1, -1]])
    mask = speakers >= 0
    generator = torch.Generator().manual_seed(100)
    batch = {f"{name}_features": torch.randn(2, 4, width, generator=generator) * mask[..., None]
             for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    return dict(batch, attention_mask=mask, speaker_ids_int=speakers, lengths=mask.sum(1))


def _strict_reference(payload, speakers, layers):
    result = [torch.zeros_like(payload, dtype=torch.float64) for _ in layers]
    for row, dialogue in enumerate(speakers.tolist()):
        size = sum(speaker >= 0 for speaker in dialogue)
        slots = [int(speaker != dialogue[0]) for speaker in dialogue[:size]]
        initial = torch.zeros(2, size, payload.shape[-1], dtype=torch.float64)
        for i, slot in enumerate(slots):
            initial[slot, i] = payload[row, i].double()
        previous = initial
        diagonal = torch.ones(size, dtype=torch.float64)
        for depth, layer in enumerate(layers):
            current = torch.stack([previous[:, :i + 1].mean(1) for i in range(size)], dim=1) + 0.1 * initial
            for i, slot in enumerate(slots):
                diagonal[i] = diagonal[i] / (i + 1) + 0.1
                own = current[slot, i] - diagonal[i] * initial[slot, i]
                other = current[1 - slot, i]
                result[depth][row, i] = F.linear(torch.cat((own, other)), layer.weight.double())
            previous = current
    return result


def test_counts_registration_and_native_random_stream():
    rng_before = torch.get_rng_state()
    model = Model()
    assert torch.equal(torch.get_rng_state(), rng_before)
    expected_linear_names = [
        f"encoders.{modality}.{layer}"
        for modality in "TAV" for layer in ("input", "value", "gate", "out", "factor", "memory")
    ] + ["joint_memory", *[f"graph_core.readouts.{i}" for i in range(4)], "local1", "local2",
         "base", "query", "history", "delta", "auxiliary_heads.T", "auxiliary_heads.AV"]
    actual = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, nn.Linear)]
    assert [name for name, _ in actual] == expected_linear_names
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10071100)
        for _, layer in actual:
            expected = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None)
            for actual_param, expected_param in zip(layer.parameters(), expected.parameters()):
                torch.testing.assert_close(actual_param, expected_param, atol=0, rtol=0)
    named = list(model.named_parameters(remove_duplicate=False))
    assert len({p.untyped_storage().data_ptr() for _, p in named}) == len(named)
    assert sum(p.numel() for _, p in named) == 2175686
    assert sum(p.numel() for p in model.deployment().parameters()) == 2174522
    assert set(model.state_dict()) - set(model.deploy_state_dict()) == set(AUX_KEYS)


@torch.no_grad()
def test_strict_past_reference_and_bounded_local_classifier():
    batch = _batch()
    model = Model().eval()
    output = model(**batch, collect_mechanism=True)
    views = model.views(output)
    assert output.h_ta.shape == (2, 4, 1580)
    assert len(output.layer_states) == 5 and output.layer_states[0].shape[-1] == 320
    for state, expected in zip(output.layer_states[1:],
                               _strict_reference(output.layer_states[0], batch["speaker_ids_int"],
                                                 model.graph_core.readouts)):
        torch.testing.assert_close(state.double(), expected, atol=1e-5, rtol=1e-5)
        assert state[:, 0].count_nonzero() == 0
    torch.testing.assert_close(output.logits_ta, views["z_L"] + views["delta"], atol=0, rtol=0)
    assert views["delta"].abs().amax() <= 1.5
    for inactive in ("z00", "z01", "z10"):
        torch.testing.assert_close(views[inactive][:, 0], views["z11"][:, 0], atol=0, rtol=0)
    winner_gap = views["local_top2_gap"] > 3
    assert torch.equal(views["z_L"].argmax(-1)[winner_gap], views["z11"].argmax(-1)[winner_gap])
    assert output.h_ta[~output.mask].count_nonzero() == 0
    torch.testing.assert_close(model.deployment()(**batch).logits_ta, output.logits_ta, atol=0, rtol=0)
    assert all(not layer._forward_pre_hooks for layer in model.graph_core.readouts)


def test_pure_local_gradient_and_main_gradient_reachability():
    batch = _batch()
    model = Model()
    output = model(**batch)
    labels = torch.full_like(output.mask, -100, dtype=torch.int64)
    labels[output.mask] = torch.arange(int(output.mask.sum())) % 6
    local = F.cross_entropy(output.readout_components["z_L"][output.mask], labels[output.mask])
    history_only = [*model.graph_core.parameters(), *model.history.parameters(),
                    *model.delta.parameters(), *model.query.parameters()]
    assert all(grad is None for grad in torch.autograd.grad(local, history_only, allow_unused=True,
                                                             retain_graph=True))
    main = F.cross_entropy(output.logits_ta[output.mask], labels[output.mask])
    losses, _, schedule = objective("P-R", 1, model, output, labels, main)
    assert schedule["aux_weight"] == 0.1 and schedule["backward_scale"] == 1.0
    torch.testing.assert_close(losses["local_ce"], local, atol=0, rtol=0)
    losses["backward_objective"].backward()
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        group = model.gradient_group(name)
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        groups[group] = groups.get(group, 0.0) + torch.linalg.vector_norm(parameter.grad).item()
    assert len(groups) >= 12 and min(groups.values()) > 0


def test_prefix_padding_missing_modalities_and_tamper_rejection():
    args = _batch()
    model = Model().eval()
    args["audio_features"].requires_grad_()
    output = model(**args)
    gradient, = torch.autograd.grad(output.logits_ta[0, 1].square().sum(), args["audio_features"])
    assert gradient[0, 2:].count_nonzero() == gradient[1].count_nonzero() == 0
    with torch.no_grad():
        future = args["visual_features"].clone()
        future[0, 2:] += 2
        changed = model(**dict(args, visual_features=future)).logits_ta
        torch.testing.assert_close(changed[0, :2], output.logits_ta[0, :2], atol=0, rtol=0)
        for index, modality in enumerate("AVT"):
            availability = torch.zeros(2, 4, 3, dtype=torch.bool)
            availability[..., index] = True
            single = model(**args, availability=availability)
            assert single.encoded_modalities[modality].count_nonzero() > 0
            assert all(x.count_nonzero() == 0 for m, x in single.factors.items() if m != modality)
        no_observations = model(**args, availability=torch.zeros(2, 4, 3, dtype=torch.bool))
        assert all(layer.count_nonzero() == 0 for layer in no_observations.layer_states)
    speakers = args["speaker_ids_int"].clone()
    speakers[0, 2] = 6
    with pytest.raises(ValueError, match="two speaker"):
        model(**dict(args, speaker_ids_int=speakers))
    state = deepcopy(model.state_dict())
    state["base.weight"] = state["base.weight"].double()
    with pytest.raises(ValueError, match="base.weight"):
        model.load_state_dict(state)
