from math import sqrt

import pytest
import torch
from torch.nn.functional import gelu, layer_norm, linear

from models.multidag_cl.deep_integrated_003.model import (
    ADDITIVE, ARMS, ORIGINAL, PRODUCT, WIDE, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.paper_reimplementation.dag_layer import MultiDAGLayer
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, gradient_statistics, objectives
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS
from scripts.runtime.multidag_cl_fusion.runtime import paired_model
from scripts.runtime.multidag_cl_fusion.spec import make_final_config
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


@pytest.fixture(autouse=True, scope="module")
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("arm", ARMS)
def test_shapes_parameter_counts_real_graph_backward_and_deploy(arm):
    batch = synthetic_batch([4, 2])
    model = DeepIntegrated003(arm)
    args = checked_input(batch, "cpu")
    result = model(**args)
    assert len(result.layer_states) == 5 and all(s.shape == (2, 4, 384) for s in result.layer_states)
    assert result.h_ta.shape == (2, 4, 1920) and result.logits_ta.shape == (2, 4, 6)
    assert bool(result.auxiliary) == (arm != WIDE)
    assert torch.equal(result.mask, batch["attention_mask"])
    assert torch.count_nonzero(result.logits_ta[~result.mask]) == 0
    if arm == ORIGINAL:
        assert all(type(layer) is MultiDAGLayer and not layer.collect_diagnostics for layer in model.graph_core)
    main, _ = masked_cross_entropy(result.logits_ta, batch["labels"], result.mask)
    losses, counts = objectives(result, batch["labels"], main)
    losses["objective"].backward()
    assert set(counts.values()) == {6}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    deployed = model.deployment()
    assert tuple(sum(p.numel() for p in m.parameters()) for m in (model, deployed)) == PARAMETERS[arm]
    torch.testing.assert_close(deployed(**args).logits_ta, model(**args).logits_ta, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identity mismatch"):
        deployed.load_state_dict(model.state_dict())


def test_w100_matches_frozen_original_f0_in_eval_and_training():
    old, _, _ = paired_model(make_final_config("F0", 100), device="cpu")
    wide = DeepIntegrated003(WIDE, w100_fixture=True)
    state = old.state_dict()
    state["_extra_state"] = wide.get_extra_state()
    wide.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in wide.parameters()) == 1638306
    inputs = checked_input(synthetic_batch([4, 2]), "cpu")
    for training in (False, True):
        old.train(training)
        wide.train(training)
        rng = torch.get_rng_state()
        before = old(**inputs)
        post = torch.get_rng_state()
        torch.set_rng_state(rng)
        after = wide(**inputs)
        assert torch.equal(post, torch.get_rng_state())
        for left, right in zip(before.layer_states, after.layer_states):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        torch.testing.assert_close(before.logits_ta, after.logits_ta, rtol=0, atol=0)
        torch.testing.assert_close(before.prob_ta, after.prob_ta, rtol=0, atol=0)


def test_common_initialization_and_independent_graph_streams():
    rng = torch.get_rng_state()
    models = {arm: dict(DeepIntegrated003(arm).named_parameters()) for arm in ARMS}
    assert torch.equal(rng, torch.get_rng_state())
    additive, product, original = (models[a] for a in (ADDITIVE, PRODUCT, ORIGINAL))
    assert additive.keys() == product.keys()
    for name, value in product.items():
        assert torch.equal(value, additive[name])
        if not name.startswith("graph_core."):
            assert torch.equal(value, original[name])
    assert not any(name in original for name in product if name.startswith("graph_core."))
    for name, value in models[WIDE].items():
        if name.startswith(("classifier.2.", "classifier.5.", "graph_core.")):
            assert torch.equal(value, product[name])


def test_hand_calculated_interactions_and_mask():
    factors = {"T": torch.tensor([[[2.0, -3.0], [9.0, 9.0]]]),
               "A": torch.tensor([[[4.0, 2.0], [9.0, 9.0]]]),
               "V": torch.tensor([[[3.0, -1.0], [9.0, 9.0]]])}
    availability = torch.tensor([[[True, True, True], [False, True, False]]])
    p = interaction_pairs(factors, availability, additive=False)
    n = interaction_pairs(factors, availability, additive=True)
    torch.testing.assert_close(p["TA"], torch.tensor([[[8., -6.], [0., 0.]]]))
    torch.testing.assert_close(p["TV"], torch.tensor([[[6., 3.], [0., 0.]]]))
    torch.testing.assert_close(n["TA"], torch.tensor([[[6., -1.], [0., 0.]]]) / sqrt(2))
    torch.testing.assert_close(n["TV"], torch.tensor([[[5., -4.], [0., 0.]]]) / sqrt(2))
    # Distinct sources demonstrate why aggregation then multiplication is different.
    text, audio = torch.tensor([1., -1.]), torch.tensor([2., -2.])
    assert (text * audio).mean() != text.mean() * audio.mean()


@pytest.mark.parametrize("arm", (ADDITIVE, PRODUCT))
def test_layernorm_q_block_and_legal_zero_values(arm):
    model = DeepIntegrated003(arm).eval()
    batch = synthetic_batch([4, 2])
    batch["text_features"][0, 0].zero_()
    available = batch["attention_mask"][..., None].expand(2, 4, 3).clone()
    available[0, 1, 2] = False
    available[0, 2, 0] = False
    output = model(**checked_input(batch, "cpu"), availability=available, collect_mechanism=True)
    encoder = model.encoders["T"]
    raw = batch["text_features"][0, 0]
    r = layer_norm(linear(raw, encoder.input.weight, encoder.input.bias), [160])
    b = gelu(linear(r, encoder.down.weight, encoder.down.bias))
    projected = layer_norm(r + linear(b, encoder.up.weight, encoder.up.bias), [160])
    torch.testing.assert_close(output.encoded_modalities["T"][0, 0], projected)
    assert torch.count_nonzero(output.encoded_modalities["T"][0, 0])
    assert not torch.count_nonzero(output.factors["T"][0, 1])
    assert not torch.count_nonzero(output.interactions["TA"][0, 2])
    assert not torch.count_nonzero(output.interactions["q"][0, 1])
    q = linear(torch.cat((output.interactions["TA"], output.interactions["TV"]), -1), model.interaction.weight) / sqrt(2)
    torch.testing.assert_close(output.layer_states[0][..., 320:], q)
    assert not torch.count_nonzero(output.h_ta[~output.mask])
    for i in range(1, 5):
        p_out = output.readout_components[f"track_p_depth_{i}"]
        q_out = output.readout_components[f"track_q_depth_{i}"]
        torch.testing.assert_close(p_out + q_out, output.layer_states[i], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_causal_prefix_future_speakers_padding_reorder_isolation(arm):
    model = DeepIntegrated003(arm).eval()
    batch = synthetic_batch([5, 3])
    inputs = checked_input(batch, "cpu")
    original = model(**inputs).logits_ta
    changed = {k: v.clone() for k, v in inputs.items()}
    for key in ("text_features", "audio_features", "visual_features"):
        changed[key][0, 3:] *= -3
        changed[key][1, :3] *= 4
    changed["speaker_ids_int"][0, 3:] ^= 1
    prefix = {k: v[:1, :3] for k, v in inputs.items() if k != "lengths"}
    prefix["lengths"] = torch.tensor([3])
    renumbered = {**inputs, "speaker_ids_int": torch.where(inputs["attention_mask"],
                                                        400 - 50 * inputs["speaker_ids_int"], -1)}
    reordered = {key: tensor.flip(0) for key, tensor in inputs.items()}
    for actual, expected in ((model(**changed).logits_ta[:1, :3], original[:1, :3]),
                             (model(**prefix).logits_ta, original[:1, :3]),
                             (model(**renumbered).logits_ta, original),
                             (model(**reordered).logits_ta, original.flip(0))):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    changed["speaker_ids_int"][0, 2] = 5
    with pytest.raises(ValueError, match="two speaker"):
        model(**changed)
    bad = {**inputs, "text_features": inputs["text_features"].clone()}
    bad["text_features"][1, 4, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        model(**bad)


@pytest.mark.parametrize("arm", (ADDITIVE, PRODUCT, ORIGINAL))
def test_auxiliary_gradient_routes_and_actual_denominators(arm):
    model = DeepIntegrated003(arm)
    batch = synthetic_batch([4, 3])
    args = checked_input(batch, "cpu")
    availability = batch["attention_mask"][..., None].expand(2, 4, 3).clone()
    availability[0, 0, 2] = False
    availability[0, 1:3, 0] = False
    output = model(**args, availability=availability)
    main, size = masked_cross_entropy(output.logits_ta, batch["labels"], output.mask)
    losses, counts = objectives(output, batch["labels"], main)
    assert size == 7 and counts == {"hard_ce": 7, "text_ce": 6, "extra_ce": 5}
    stats = gradient_statistics(losses, tuple(model.named_parameters()))
    for key, allowed in (("weighted_text_ce", {"auxiliary_heads.T", "encoders.T"}),
                         ("weighted_extra_ce", {"auxiliary_heads.AV", "encoders.A", "encoders.V"})):
        assert {group for group, values in stats.items() if group != "all" and values[key]["tensors"]} == allowed
        assert all(stats[group][key]["norm"] > 0 for group in allowed)
    assert stats["auxiliary_heads.T"]["hard_ce"]["tensors"] == 0
    assert stats["auxiliary_heads.AV"]["hard_ce"]["tensors"] == 0
    assert stats["graph_core"]["hard_ce"]["norm"] > 0
    availability[..., 2] = False
    output = model(**args, availability=availability)
    main, _ = masked_cross_entropy(output.logits_ta, batch["labels"], output.mask)
    losses, counts = objectives(output, batch["labels"], main)
    assert counts["text_ce"] == 0 and losses["text_ce"].item() == 0
    grad = torch.autograd.grad(losses["text_ce"], model.auxiliary_heads["T"].weight)[0]
    assert not torch.count_nonzero(grad)
