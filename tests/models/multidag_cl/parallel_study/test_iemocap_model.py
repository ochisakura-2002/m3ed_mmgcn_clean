"""Independent history algebra and training-only product masking tests."""

import json

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT, SQRT2
from models.multidag_cl.graph_core_variants.common import row_operator
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import (
    Candidate, MODES, _synthetic_inputs, probe, product_keep, recent_operator,
)


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.fixture(autouse=True, scope="module")
def local_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def graph_data():
    batch = _synthetic_inputs(2026, "cpu")
    mask = batch["attention_mask"]
    pairs = mask[:, :, None] & mask[:, None, :]
    adjacency = pairs.tril(-1)
    relations = SpeakerRelationBuilder.build(batch["speaker_ids_int"], mask)
    return mask, adjacency, relations


def test_recent_preserves_diagonal_mass_and_padding():
    mask, adjacency, relations = graph_data()
    before = row_operator(adjacency, mask, self_terms=True)
    after = recent_operator(before, None, adjacency, relations)
    exact(after.diagonal(dim1=1, dim2=2), before.diagonal(dim1=1, dim2=2))
    torch.testing.assert_close(after.sum(-1), mask.float())
    torch.testing.assert_close((after * adjacency).sum(-1), (before * adjacency).sum(-1))
    exact(after[~(adjacency | torch.diag_embed(mask))], torch.zeros_like(after[~(adjacency | torch.diag_embed(mask))]))
    torch.testing.assert_close(after[0, 3], torch.tensor([0.125, 0.25, 0.375, 0.25, 0.0]))
    torch.testing.assert_close(after[0, 4], torch.tensor([0.08, 0.16, 0.24, 0.32, 0.20]))
    adjacency[0, 3, 1] = False
    with pytest.raises(ValueError):
        recent_operator(before, None, adjacency, relations)


def test_recent_four_layer_oracle_and_gradients():
    graph = Candidate(2026, "recent").graph_core
    mask, adjacency, relations = graph_data()
    x = torch.randn((*mask.shape, 384), generator=torch.Generator().manual_seed(21)) * mask[..., None]
    x.requires_grad_()
    actual = graph(x, adjacency, relations, mask)
    first = relations.same_speaker[:, 0, :]
    initial = x[:, :, None] * torch.stack((first, mask & ~first), 2)[..., None]
    messages = initial
    expected = []
    for readout in graph.readouts:
        values = []
        for t in range(1, x.size(1) + 1):
            prior = sum(j * messages[:, j - 1] for j in range(1, t))
            past = ((t - 1) / t) * prior / max(1, sum(range(1, t)))
            current = messages[:, t - 1] / t + 0.1 * initial[:, t - 1]
            values.append((current + past) * mask[:, t - 1, None, None])
        messages = torch.stack(values, dim=1)
        ordered = torch.where(first[..., None, None], messages, messages.flip(2))
        expected.append(readout(ordered.flatten(2)))
    torch.testing.assert_close(actual, tuple(expected), atol=2e-6, rtol=2e-5)
    a = torch.autograd.grad(sum(y.square().sum() for y in actual), x)[0]
    b = torch.autograd.grad(sum(y.square().sum() for y in expected), x)[0]
    torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-5)


def test_local_masks_independent_and_padding_neutral():
    valid = torch.ones((80, 250), dtype=torch.bool)
    state = torch.get_rng_state()
    keep = product_keep(valid, 2026, 14)
    exact(state, torch.get_rng_state())
    exact(keep, product_keep(valid, 2026, 14))
    for seed, index in ((2026, 15), (100, 14)):
        assert not torch.equal(keep, product_keep(valid, seed, index))
    dropped = ~keep
    for i in range(2):
        assert abs(dropped[..., i].float().mean().item() - 0.2) < 0.012
    assert abs(dropped.all(-1).float().mean().item() - 0.04) < 0.007
    mask = _synthetic_inputs(2026, "cpu")["attention_mask"]
    padded = product_keep(mask, 2026, 14)
    exact(padded[mask], keep[0, :int(mask.sum())])
    assert not padded[~mask].any()
    for invalid in (-1, True, 2.5):
        with pytest.raises(ValueError):
            product_keep(mask, 2026, invalid)


def test_training_masks_whole_products_before_projection():
    inputs = _synthetic_inputs(2026, "cpu")
    base = SeededTrack(PRODUCT, seed=2026).train()
    trial = Candidate(2026, "product_dropout").train()
    plain = base(**inputs, collect_mechanism=True)
    out = trial(**inputs, collect_mechanism=True)
    keep = product_keep(out.mask, 2026, 0)
    assert (keep[..., 0] & ~keep[..., 1]).any() and (~keep[..., 0] & keep[..., 1]).any()
    for attr in ("factors", "encoded_modalities", "auxiliary", "availability", "adjacency"):
        exact(getattr(out, attr), getattr(plain, attr))
    for i, key in enumerate(("TA", "TV")):
        raw = plain.interactions[key]
        assert raw.size(-1) == 64
        exact(out.interactions[key], raw * keep[..., i, None] / 0.8)
    projected = trial.interaction(torch.cat([out.interactions[k] for k in ("TA", "TV")], -1)) / SQRT2
    exact(out.interactions["q"], projected)
    exact(out.layer_states[0][..., -64:], projected)
    exact(out.layer_states[0][..., :-64], plain.layer_states[0][..., :-64])
    grad = torch.autograd.grad(out.interactions["TA"].sum(), out.factors["A"])[0]
    exact(grad, out.factors["T"] * (keep[..., 0, None].float() / 0.8))


def test_missing_products_stay_absent():
    inputs = _synthetic_inputs(2026, "cpu")
    availability = inputs["attention_mask"][..., None].expand(-1, -1, 3).clone()
    availability[0, 1, 0] = False
    availability[0, 2, 1] = False
    availability[0, 3, 2] = False
    model = Candidate(2026, "product_dropout").train()
    out = model(**inputs, availability=availability)
    assert out.interactions["TA"][0, 1].count_nonzero() == 0
    assert out.interactions["TV"][0, 2].count_nonzero() == 0
    assert out.interactions["q"][0, 3].count_nonzero() == 0
    assert model(**inputs, active_modalities="T").interactions["q"].count_nonzero() == 0


@pytest.mark.parametrize("mode", MODES)
def test_classifier_rng_parameter_order_and_diagnostics(mode):
    inputs = _synthetic_inputs(2026, "cpu")
    before = torch.get_rng_state()
    base = SeededTrack(PRODUCT, seed=2026)
    trial = Candidate(2026, mode)
    exact(before, torch.get_rng_state())
    assert list(dict(base.named_parameters())) == list(dict(trial.named_parameters()))
    for a, b in zip(base.parameters(), trial.parameters()):
        exact(a, b)
    states = []
    for model in (base, trial):
        with torch.random.fork_rng(devices=[]):
            model.classifier[4].register_forward_pre_hook(lambda *_: states.append(torch.get_rng_state()))
            out = model.train()(**inputs, collect_mechanism=True)
            states.append(torch.get_rng_state())
            if model is base:
                plain = out
    assert len(states) == 4
    exact(states[0], states[2])
    exact(states[1], states[3])
    assert not torch.equal(states[0], states[1])
    for i, layer in enumerate(out.layer_states[1:], 1):
        components = out.readout_components
        summed = components[f"track_p_depth_{i}"] + components[f"track_q_depth_{i}"]
        torch.testing.assert_close(layer, summed, atol=2e-6, rtol=2e-5)
    if mode == "speaker":
        exact(out.logits_ta, plain.logits_ta)
    elif mode == "recent":
        exact(out.interactions, plain.interactions)
        assert not torch.equal(out.h_ta, plain.h_ta)
    loss = out.logits_ta.square().sum() + sum(x.square().sum() for x in out.auxiliary.values())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trial.parameters())


@pytest.mark.parametrize("mode", MODES)
def test_future_invariance_deployment_and_identity(mode):
    inputs = _synthetic_inputs(2026, "cpu")
    trial = Candidate(2026, mode).eval()
    out = trial(**inputs, collect_mechanism=True)
    deployed = trial.deployment()
    exact(deployed(**inputs).logits_ta, out.logits_ta)
    assert not hasattr(deployed, "auxiliary_heads")
    if mode == "product_dropout":
        plain = SeededTrack(PRODUCT, seed=2026).eval()(**inputs, collect_mechanism=True)
        exact(plain.logits_ta, out.logits_ta)
        exact(plain.interactions, out.interactions)
    changed = {k: v.clone() for k, v in inputs.items()}
    for key in ("text_features", "audio_features", "visual_features"):
        changed[key][0, 3:].neg_()
    changed["speaker_ids_int"][0, 3:] = 4
    perturbed = trial(**changed)
    exact(perturbed.logits_ta[:, :3], out.logits_ta[:, :3])
    exact(perturbed.logits_ta[1:], out.logits_ta[1:])
    with pytest.raises(ValueError):
        Candidate(2026, "recent" if mode == "speaker" else "speaker").load_state_dict(trial.state_dict())


def test_mask_replay_after_checkpoint_reload():
    inputs = _synthetic_inputs(2026, "cpu")
    trial = Candidate(2026, "product_dropout").train()
    trial.update_index = 158
    expected = trial(**inputs)
    restored = Candidate(2026, "product_dropout").train()
    restored.load_state_dict(trial.state_dict())
    restored.update_index = 158
    exact(restored(**inputs).interactions, expected.interactions)
    restored.update_index = 159
    assert not torch.equal(restored(**inputs).interactions["q"], expected.interactions["q"])


def test_probe_keeps_rng_and_exposes_parameter_counts():
    before = torch.get_rng_state()
    summary = json.loads(json.dumps(probe(2026, "cpu")))
    exact(before, torch.get_rng_state())
    assert summary["status"] == "PASS" and summary["modes"] == list(MODES)
    assert set(summary["training_parameters"].values()) == {2326402}
    assert set(summary["deployment_parameters"].values()) == {2325238}
