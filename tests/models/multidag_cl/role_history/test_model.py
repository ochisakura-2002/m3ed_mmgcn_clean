"""Equation, checkpoint and gradient tests. No dataset or historical weights."""

import json

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_role_history.model import MODES, RoleModel, _synthetic_inputs, probe


def test_synthetic_probe_does_not_change_rng():
    before = torch.get_rng_state()
    result = json.loads(json.dumps(probe(2026, "cpu")))
    assert result["modes"] == list(MODES)
    assert result["status"] == "PASS"
    assert (result["training_parameters"], result["deployment_parameters"]) == (2326402, 2325238)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("mode", MODES)
def test_checkpoint_identity(mode):
    model = RoleModel(100, mode)
    state = model.state_dict()
    assert state["_extra_state"]["mode"] == mode
    RoleModel(100, mode).load_state_dict(state, strict=True)
    for mismatch in [RoleModel(100, m) for m in MODES if m != mode] + [
            RoleModel(42, mode), model.deployment(), SeededTrack(PRODUCT, seed=100)]:
        with pytest.raises(ValueError, match="identity"):
            mismatch.load_state_dict(state, strict=False)


def test_reject_unknown_mode_and_seed():
    with pytest.raises(ValueError):
        RoleModel(100, "unknown")
    with pytest.raises(ValueError):
        RoleModel(999, "parity")


@pytest.mark.parametrize("mode", MODES)
def test_original_two_speaker_validation(mode):
    data = _synthetic_inputs(100, "cpu")
    data["speaker_ids_int"][0, 0] = 25
    with pytest.raises(ValueError, match="two speaker"):
        RoleModel(100, mode)(**data)


def test_balanced_equations_and_gradient_by_explicit_matrix():
    # Independent oracle: form the complete propagation matrix at each depth.
    # Its diagonal represents the current response, its strict lower triangle
    # contributes equally to the two slots. Test forward and backward.
    model = RoleModel(42, "balanced").eval()
    data = _synthetic_inputs(42, "cpu")
    out = model(**data)
    features = out.layer_states[0]
    mask = data["attention_mask"]
    identity = torch.diag_embed(mask.float())
    kernel = identity + out.adjacency.float()
    kernel = kernel / kernel.sum(-1, keepdim=True).clamp_min(1)
    transform = identity
    expected = []
    for layer in model.graph_core.readouts:
        transform = kernel @ transform + 0.1 * identity
        half = 0.5 * torch.tril(transform, diagonal=-1)
        values = torch.cat(((transform - half) @ features, half @ features), -1)
        expected.append(layer(values))
    computed = torch.cat(out.layer_states[1:], -1)
    reference = torch.cat(expected, -1)
    torch.testing.assert_close(computed, reference, rtol=2e-5, atol=2e-5)
    params = (features, *model.graph_core.parameters())
    got = torch.autograd.grad(computed.square().sum(), params, retain_graph=True)
    wanted = torch.autograd.grad(reference.square().sum(), params)
    for a, b in zip(got, wanted):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
        assert torch.count_nonzero(a)


@pytest.mark.parametrize("mode", MODES)
def test_padding_and_dialogue_boundaries(mode):
    model = RoleModel(3407, mode).eval()
    batch = _synthetic_inputs(3407, "cpu")
    with torch.no_grad():
        full = model(**batch)
        for i, length in enumerate(batch["lengths"].tolist()):
            short = {k: v[i:i+1, :length] if v.ndim > 1 else v[i:i+1] for k, v in batch.items()}
            torch.testing.assert_close(model(**short).logits_ta, full.logits_ta[i:i+1, :length],
                                       rtol=2e-5, atol=2e-5)
