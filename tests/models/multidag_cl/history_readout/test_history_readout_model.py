"""Independent checks of causal, parameter-free history readouts on synthetic data."""

import json

import pytest
import torch

from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_history_readout.model import (
    MELD_MODES, MODES, Candidate, DyadicReadout, MeldModel, MultipartyReadout,
    _allocate, _synthetic, _synthetic_inputs, probe,
)


def _exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_unequal_masses_aligned_opposed_and_orthogonal_histories():
    # Masses 9:1 become 5:5 (equal) or 7.5:2.5 (square root).
    h0 = torch.tensor([[[1., 0.], [1., 0.]]])
    current = 2 * h0
    own = current + torch.tensor([[[9., 0.], [0., 9.]]])
    other = torch.tensor([[[-1., 0.], [0., 1.]]])
    masses = torch.tensor([[[9., 1.], [9., 1.]]])
    expected = {
        "equal": [[7., 0., -5., 0.], [2., 5., 0., 5.]],
        "fixed": [[7.625, 0., -1.875, 0.], [2., 5.625, 0., 1.875]],
        "agreement": [[9.5, 0., -1.25, 0.], [2., 5.625, 0., 1.875]],
    }
    for mode, rows in expected.items():
        _exact(_allocate(own, other, current, masses, h0, mode), torch.tensor([rows]))


def test_empty_tracks_zero_norm_and_rounding_noise():
    masses = torch.tensor([[[0., 0.], [1., 0.], [0., 1.], [1., 1.]]])
    current = torch.tensor([[[1., 0.], [0., 0.], [0., 0.], [0., 0.]]])
    own = current + torch.tensor([[[0., 0.], [2., 0.], [0., 0.], [0., 0.]]])
    other = torch.tensor([[[0., 0.], [0., 0.], [0., 2.], [0., 0.]]])
    _exact(_allocate(own, other, current, masses, current, "equal"), torch.cat((own, other), -1))
    expected = torch.cat((current + 0.75 * (own - current), 0.75 * other), -1)
    own[0, 0, 1] = other[0, 0, 0] = 1e-7
    for mode in ("fixed", "agreement"):
        _exact(_allocate(own, other, current, masses, current, mode), expected)


def _oracle(graph, x, ids, mode):
    """Expand each source explicitly. Recompute all layers from the ungated weights."""
    valid = ids.ge(0)
    identity = torch.diag_embed(valid.double())
    kernel = identity.cumsum(1) * valid[..., None]
    kernel = kernel / kernel.sum(-1, keepdim=True).clamp(min=1)
    weights = identity
    same = ids[:, :, None] == ids[:, None, :]
    states = []
    for readout in graph.readouts:
        weights = kernel @ weights + 0.1 * identity
        strict = weights.tril(-1)
        tracks = torch.stack((strict * same, strict * ~same), dim=1)
        masses = tracks.sum(-1, keepdim=True)
        shares = (masses > 0).double() if mode == "equal" else masses.sqrt()
        shares = shares / shares.sum(1, keepdim=True).clamp(min=1e-20)
        scales = shares * masses.sum(1, keepdim=True) / masses.clamp(min=1e-20)
        history = (scales * tracks).float() @ x[:, None]
        if mode == "fixed":
            history = 0.75 * history
        elif mode == "agreement":
            with torch.no_grad():
                dot = (x[:, None] * history).sum(-1, keepdim=True)
                denom = x[:, None].norm(dim=-1, keepdim=True).clamp(min=1e-8)
                denom = denom * history.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                gain = 0.75 + 0.25 * (dot / denom).clamp(-1, 1)
            history = gain * history
        current = weights.diagonal(dim1=1, dim2=2).float()[..., None] * x
        states.append(readout(torch.cat((current + history[:, 0], history[:, 1]), -1)))
    return torch.stack(states)


@pytest.mark.parametrize("mode", ["equal", "fixed", "agreement"])
@pytest.mark.parametrize("multiparty", [False, True])
def test_four_depths_detached_gradients_and_prefix_causality(mode, multiparty):
    row = [0, 0, 3, 0, 5, 2, 3, 5] if multiparty else [0, 0, 3, 0, 3, 3, 3, 0]
    ids = torch.tensor([row, [7, 7, 7, 7, 7, -1, -1, -1], [2] + [-1] * 7])
    mask = ids.ge(0)
    features = torch.randn(*mask.shape, 7, generator=torch.Generator().manual_seed(311))
    x = (features * mask[..., None]).requires_grad_()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(52)
        graph = (MultipartyReadout if multiparty else DyadicReadout)(TrackCore(7), mode)
    if multiparty:
        states = graph(x, ids, mask)
    else:
        adjacency = (mask[:, :, None] & mask[:, None, :]).tril(-1)
        states = graph(x, adjacency, SpeakerRelationBuilder.build(ids, mask), mask)
    actual = torch.stack(states)
    expected = _oracle(graph, x, ids, mode)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert not actual[:, ~mask].count_nonzero()
    prefix_grad, = torch.autograd.grad(actual[:, :, :5].sum(), x, retain_graph=True)
    assert not prefix_grad[:, 5:].count_nonzero()
    params = (x, *graph.parameters())
    got = torch.autograd.grad(actual.square().sum(), params)
    target = torch.autograd.grad(expected.square().sum(), params)
    for a, b in zip(got, target):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
        assert torch.isfinite(a).all() and a.count_nonzero()


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_checkpoint_identity_reload_and_diagnostic_decomposition(mode):
    values = _synthetic_inputs(42, "cpu")
    model = Candidate(42, mode).eval()
    state = model.state_dict()
    other = "fixed" if mode != "fixed" else "agreement"
    with pytest.raises(ValueError, match="identity"):
        Candidate(42, other).load_state_dict(state)
    with pytest.raises(ValueError, match="identity"):
        Candidate(100, mode).load_state_dict(state)
    restored = Candidate(42, mode).eval()
    restored.load_state_dict(state, strict=True)
    result = restored(**values, collect_mechanism=True)
    _exact(result.logits_ta, model.deployment()(**values).logits_ta)
    parts = result.readout_components
    for i, layer in enumerate(result.layer_states[1:], start=1):
        total = parts[f"track_p_depth_{i}"] + parts[f"track_q_depth_{i}"]
        torch.testing.assert_close(total, layer, atol=2e-5, rtol=2e-5)

    inputs = _synthetic(100, "cpu")
    meld = MeldModel(mode, seed=42).eval()
    restored = MeldModel(mode, seed=100).eval()
    restored.load_state_dict(meld.state_dict(), strict=True)
    _exact(restored(*inputs)["logits"], meld(*inputs)["logits"])


def test_probe_preserves_rng_and_reports_original_parameter_counts():
    rng = torch.get_rng_state()
    report = json.loads(json.dumps(probe(2026, "cpu")))
    assert torch.equal(torch.get_rng_state(), rng)
    assert report["status"] == "PASS" and report["synthetic_only"]
    assert MODES == MELD_MODES == ("speaker", "mass", "equal", "fixed", "agreement")
    for name, train, deploy in (("iemocap", 2326402, 2325238), ("meld", 2135985, 2134627)):
        assert report[name] == {"modes": list(MODES), "training_parameters": train,
                                "deployment_parameters": deploy}
