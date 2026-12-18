"""SYNTHETIC_ONLY checks for A-N's direct routes, step application and deployment."""

from copy import deepcopy
from math import sqrt
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from models.experimental.merc_i007_an.model import Model
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_merc_i007.binding import PARENT, synthetic_data
from scripts.runtime.multidag_cl_merc_i007.recipe import objective
from scripts.runtime.multidag_cl_merc_i007_an.runtime import Runtime


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _batch():
    speakers = torch.tensor([[17, 22, 17, 22, 22], [3, 3, 3, -1, -1]])
    mask = speakers >= 0
    generator = torch.Generator().manual_seed(100)
    batch = {f"{name}_features": torch.randn(2, 5, width, generator=generator) * mask[..., None]
             for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    return dict(batch, attention_mask=mask, speaker_ids_int=speakers, lengths=mask.sum(1))


def test_ordered_initialization_and_state_schema():
    before = torch.random.get_rng_state()
    model = Model()
    assert torch.equal(before, torch.random.get_rng_state())
    expected_names = [f"encoders.{m}.{key}" for m in "AVT" for key in ("input", "expand", "reduce", "factor")]
    expected_names += ["interaction", *[f"graph_core.readouts.{i}" for i in range(4)],
                       "raw_text", "raw_av", "local_text", "local_av", "fc1", "fc2", "out"]
    layers = dict(model.named_modules())
    assert expected_names == [name for name, layer in layers.items() if isinstance(layer, nn.Linear)]
    generator = torch.Generator().manual_seed(1000701)
    for name in expected_names:
        layer = layers[name]
        radius = 1 / sqrt(layer.in_features)
        weight = torch.empty_like(layer.weight).uniform_(-radius, radius, generator=generator)
        torch.testing.assert_close(layer.weight, weight, atol=0, rtol=0)
        if layer.bias is not None:
            assert layer.bias.count_nonzero() == 0
    for layer in layers.values():
        if isinstance(layer, nn.LayerNorm):
            assert torch.all(layer.weight == 1) and layer.bias.count_nonzero() == 0
    named = list(model.named_parameters(remove_duplicate=False))
    assert len({p.untyped_storage().data_ptr() for _, p in named}) == len(named)
    assert sum(p.numel() for _, p in named) == 2693226
    assert sum(p.numel() for p in model.deployment().parameters()) == 2693226
    assert set(model.state_dict()) == set(model.deploy_state_dict())
    assert len(list(model.buffers())) == 1
    assert model.recipe_step.shape == () and model.recipe_step.dtype == torch.int64
    assert model.recipe_step.item() == 0


@torch.no_grad()
def test_direct_scores_persisted_step_and_early_best_projection():
    model = Model().eval()
    batch = _batch()
    model.set_recipe_step(35)
    early = model(**batch, collect_mechanism=True)
    early_views = model.views(early)
    early_state = deepcopy(model.state_dict())
    early_projection = model.deployment()
    valid = early.mask
    t = F.layer_norm(batch["text_features"], (1024,))
    a = F.layer_norm(batch["audio_features"], (1582,))
    v = F.layer_norm(batch["visual_features"], (342,))
    t_private = model.local_text(early.encoded_modalities["T"])
    av_private = model.local_av(torch.cat((early.encoded_modalities["A"], early.encoded_modalities["V"]), -1))
    expected_u = (model.raw_text(t) + t_private) / sqrt(2)
    expected_v = (model.raw_av(torch.cat((a, v), -1)) + av_private) / sqrt(2)
    torch.testing.assert_close(early.auxiliary["T"][valid], expected_u[valid], atol=0, rtol=0)
    torch.testing.assert_close(early.auxiliary["AV"][valid], expected_v[valid], atol=0, rtol=0)
    local = (expected_u + expected_v) / sqrt(2)
    torch.testing.assert_close(early_views["z_L"][valid], local[valid], atol=0, rtol=0)
    assert early.h_ta.shape == (2, 5, 2080) and early.layer_states[0].shape[-1] == 416
    for step, gamma in [(0, .2), (1, .2), (35, .2), (36, .2 + .8 / 35),
                        (70, 1.), (71, 1.), (210, 1.)]:
        model.set_recipe_step(step)
        output = model(**batch, collect_mechanism=True)
        views = model.views(output)
        assert torch.all(views["gamma"] == gamma)
        assert torch.all(views["recipe_step"] == step)
        torch.testing.assert_close(output.logits_ta, views["z_L"] + gamma * views["r11"], atol=0, rtol=0)
        torch.testing.assert_close(output.logits_ta, model.deployment()(**batch).logits_ta, atol=0, rtol=0)
    assert not torch.equal(output.logits_ta[valid], early.logits_ta[valid])
    assert early_projection.recipe_step.item() == 35
    with pytest.raises(ValueError, match="stored in its checkpoint"):
        early_projection.set_recipe_step(210)
    torch.testing.assert_close(early_projection(**batch).logits_ta, early.logits_ta, atol=0, rtol=0)
    model.load_state_dict(early_state)
    torch.testing.assert_close(model(**batch).logits_ta, early.logits_ta, atol=0, rtol=0)
    early_state["recipe_step"] = torch.tensor(211)
    with pytest.raises(ValueError, match="checkpoint step"):
        model.load_state_dict(early_state)


def test_raw_route_is_independent_and_residual_is_causal():
    model = Model().eval()
    batch = _batch()
    # The direct raw route stays usable when every encoded route is set to zero.
    with torch.no_grad():
        for encoder in model.encoders.values():
            for par in encoder.parameters():
                par.zero_()
        audio_visual_only = torch.zeros(2, 5, 3, dtype=torch.bool)
        audio_visual_only[..., 0] = True
        output = model(**batch, availability=audio_visual_only)
        assert output.auxiliary["AV"].count_nonzero() > 0
        assert output.auxiliary["T"].count_nonzero() == 0
        assert all(layer.count_nonzero() == 0 for layer in output.layer_states)

    model = Model().eval()
    model.set_recipe_step(36)
    batch["text_features"].requires_grad_()
    original = model(**batch)
    grad, = torch.autograd.grad(original.logits_ta[0, 1].square().sum(), batch["text_features"])
    assert grad[0, 2:].count_nonzero() == grad[1].count_nonzero() == 0
    future = batch["text_features"].detach().clone()
    future[0, 2:] += 4
    with torch.no_grad():
        changed = model(**dict(batch, text_features=future)).logits_ta
        torch.testing.assert_close(changed[0, :2], original.logits_ta[0, :2], atol=0, rtol=0)
        assert original.h_ta[~original.mask].count_nonzero() == 0


def test_supported_gradients_and_one_residual_dropout():
    model = Model()
    model.set_recipe_step(71)
    calls = []
    handle = model.dropout.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    try:
        output = model(**_batch())
    finally:
        handle.remove()
    assert calls == [(2, 5, 192)] and model.dropout.p == 0.4
    labels = torch.full_like(output.mask, -100, dtype=torch.int64)
    labels[output.mask] = torch.arange(int(output.mask.sum())) % 6
    main = F.cross_entropy(output.logits_ta[output.mask], labels[output.mask])
    losses, _, schedule = objective("A-N", 71, model, output, labels, main)
    assert schedule["gamma"] == 1.0 and schedule["aux_weight"] == .05
    losses["backward_objective"].backward()
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        group = model.gradient_group(name)
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        groups[group] = groups.get(group, 0.0) + parameter.grad.norm().item()
    assert len(groups) >= 12 and min(groups.values()) > 0
    assert model.recipe_step.grad is None


def test_a_runtime_probe_restores_step_gradients_and_rng():
    config = yaml.safe_load(Path("configs/multidag_cl/merc_i007_an/seed100.yaml").read_bytes())
    experiment = {**config, **HOLD, "scope": "synthetic", "synthetic_only": True,
                  "endpoint_epoch": 2, "batch_id": "syn_an_zero_update_probe"}
    runtime = Runtime(synthetic_data(2), experiment=experiment, data_identity={"kind": "SYNTHETIC_ONLY"},
                      git_head=PARENT, synthetic=True)
    batch = next(iter(runtime.loader("train", epoch=1)))
    initial_rng = training_rng_identity(runtime.device)
    snapshot = deepcopy(runtime.model.state_dict())
    receipt = runtime.audit_probe(batch, match_rng=True)
    assert receipt["optimizer_updates"] == runtime.optimizer_steps == 0
    assert receipt["gamma"] == .2 and runtime.model.recipe_step.item() == 0
    assert not runtime.optimizer.state and runtime.selector.best is None
    assert training_rng_identity(runtime.device) == initial_rng
    assert all(parameter.grad is None for parameter in runtime.model.parameters())
    for name, tensor in runtime.model.state_dict().items():
        if name != "_extra_state":
            torch.testing.assert_close(tensor, snapshot[name], atol=0, rtol=0)
