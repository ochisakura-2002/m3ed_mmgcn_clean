"""Synthetic R16 inputs only. No dataset, saved predictions or checkpoints."""

import pytest
import torch
from torch.nn import functional as F

from models.dialoguegcn.unified import CausalDialogueGCNBaseline, CausalDialogueGCNConfig
from models.multidag_cl.paper_reimplementation.dag_layer import MultiDAGLayer
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_paper_validation.baselines import BASELINES, _dag_state, model_for
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic


def _inputs(meld):
    if meld:
        keys = ("text", "audio", "visual", "speakers", "mask")
        return dict(zip(keys, _synthetic(26, "cpu")))
    return _synthetic_inputs(26, "cpu")


def _keys(meld):
    if meld:
        return "mask", "speakers", ("text", "audio", "visual")
    return "attention_mask", "speaker_ids_int", ("text_features", "audio_features", "visual_features")


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", BASELINES)
def test_r16_inputs_masked_ce_and_replay(mode, meld):
    args = _inputs(meld)
    valid, _, features = _keys(meld)
    mask = args[valid]
    for key in features:
        args[key].requires_grad_()
    rng = torch.get_rng_state()
    model = model_for(mode, meld=meld)
    replay = model_for(mode, meld=meld, seed=2026)
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in model.state_dict().items():
        assert torch.is_tensor(value) and torch.equal(value, replay.state_dict()[name])
    logits = model(**args)
    classes = 7 if meld else 6
    assert logits.shape == (*mask.shape, classes)
    assert torch.isfinite(logits).all() and not logits[~mask].count_nonzero()
    loss = F.cross_entropy(logits[mask], torch.arange(mask.sum()) % classes)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for key in features:
        grad = args[key].grad
        assert torch.isfinite(grad).all() and grad[mask].count_nonzero() > 0
        assert not grad[~mask].count_nonzero()
        if meld and key in ("audio", "visual"):
            missing = mask & args[key].eq(0).all(-1)
            assert missing.any() and not grad[missing].count_nonzero()


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", BASELINES)
@torch.no_grad()
def test_prefix_isolation_and_history(mode, meld):
    args = _inputs(meld)
    _, ids, features = _keys(meld)
    model = model_for(mode, meld=meld).eval()
    expected = model(**args)
    # Replay dialogue 0 alone, truncated, then change its future and another
    # dialogue. No valid prediction in the shared prefix should change.
    prefix = {k: x[:1, :3] for k, x in args.items() if k != "lengths"}
    if not meld:
        prefix["lengths"] = prefix["attention_mask"].sum(1)
    torch.testing.assert_close(model(**prefix), expected[:1, :3], rtol=1e-5, atol=2e-6)
    args[ids][0, 3:] = args[ids][0, 1]
    for key in features:
        args[key][0, 3:].neg_()
        args[key][1].neg_()
    torch.testing.assert_close(model(**args)[0, :3], expected[0, :3], rtol=0, atol=0)
    for key in features:
        args[key][0, 0].neg_()
    changed = model(**args)
    assert not torch.allclose(changed[0, 0], expected[0, 0])
    assert torch.equal(changed[0, 1:3], expected[0, 1:3]) == (mode == "utterance_mlp")


def test_dag_fast_path_matches_repository_values_and_derivatives():
    ids = torch.tensor([[0, 1, 0, 2, 2], [2, 2, 1, -1, -1], [1, -1, -1, -1, -1]])
    mask = ids.ge(0)
    relations = SpeakerRelationBuilder.build(ids, mask)
    adjacency = (mask[:, :, None] & mask[:, None, :]).tril(-1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(111)
        layer = MultiDAGLayer(8).double()
        x = (torch.randn(3, 5, 8, dtype=torch.double) * mask[..., None]).requires_grad_()
    expected = layer(x, adjacency, relations, mask).state
    fast = _dag_state(layer, x, relations.same_speaker, mask)
    torch.testing.assert_close(fast, expected, rtol=1e-10, atol=1e-12)
    inputs = (x, *layer.parameters())
    for got, ref in zip(torch.autograd.grad(fast.square().sum(), inputs),
                        torch.autograd.grad(expected.square().sum(), inputs)):
        torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_batched_dialoguegcn_matches_local_causal_model_on_complete_modalities(meld):
    classes, speakers = (7, 9) if meld else (6, 2)
    dims = (600, 300, 342) if meld else (1024, 1582, 342)
    model = model_for("dialoguegcn_matched", meld=meld).eval()
    ref = CausalDialogueGCNBaseline(CausalDialogueGCNConfig(
        *dims, 128, 128, 128, classes, dropout=0.1 if meld else 0.4,
        window_past=10, num_graph_layers=2, num_speakers=speakers,
    )).eval()
    ref.load_state_dict(model.core.state_dict(), strict=True)
    valid, ids, features = _keys(meld)
    lengths = torch.tensor([13, 4, 1])
    mask = torch.arange(13)[None] < lengths[:, None]
    roles = (torch.arange(13) % speakers).expand_as(mask).masked_fill(~mask, -1)
    rng = torch.Generator().manual_seed(67)
    values = [torch.randn(3, 13, width, generator=rng) * mask[..., None] for width in dims]
    args = {valid: mask, ids: roles, **dict(zip(features, values))}
    if not meld:
        args["lengths"] = lengths
    expected = ref(*values, mask, lengths, roles)
    torch.testing.assert_close(model(**args), expected, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("meld", [False, True])
def test_invalid_batch_contract(meld):
    model = model_for("uni_gru", meld=meld)
    valid, ids, features = _keys(meld)
    for key, where, value in [
        (valid, (0, 1), False), (ids, (0, 2), 23),
        (features[0], (1, -1, 0), 1.0), (features[1], (0, 0, 4), float("nan")),
    ]:
        args = _inputs(meld)
        args[key][where] = value
        with pytest.raises(ValueError):
            model(**args)
    args = _inputs(meld)
    args[features[2]] = args[features[2]][..., :-1]
    with pytest.raises(TypeError):
        model(**args)
    if not meld:
        args = _inputs(False)
        args["lengths"][0] -= 1
        with pytest.raises(ValueError, match="lengths"):
            model(**args)


def test_no_fallback_for_unknown_mode():
    with pytest.raises(ValueError, match="unknown baseline"):
        model_for("multiDAG+CL")
