"""Independent turn-run kernel, gradient, causality and checkpoint checks."""

from itertools import groupby, product
import json

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import ORIGINAL, PRODUCT, DeepIntegrated003
from models.multidag_cl.graph_core_variants.common import row_operator
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_turn_graph.model import (
    MODES, GraphModel, _synthetic_inputs, probe, turn_operator,
)


def _kernel(ids):
    valid = ids.ge(0)
    adjacency = torch.tril(valid[:, :, None] & valid[:, None, :], diagonal=-1)
    relations = SpeakerRelationBuilder.build(ids, valid)
    base = row_operator(adjacency, valid, self_terms=True)
    return turn_operator(base, None, adjacency, relations)


def _explicit(ids, mode="turn"):
    # Direct oracle groups only the actually available strict prefix.
    matrix = torch.zeros(*ids.shape, ids.size(1))
    for b, row in enumerate(ids.tolist()):
        for i, speaker in enumerate(row):
            if speaker < 0:
                break
            matrix[b, i, i] = 1 / (i + 1)
            if mode == "self_only":
                continue
            widths = [len(list(members)) for _, members in groupby(row[:i])]
            j = 0
            for width in widths:
                matrix[b, i, j:j + width] = i / ((i + 1) * len(widths) * width)
                j += width
    return matrix


def test_hand_worked_prefix_never_uses_current_or_future_to_complete_run():
    ids = torch.tensor([[7, 7, 4, 4, 4, 7, 7]])
    # At row four the second segment still contains just ONE past item.
    expected = torch.tensor([
        [1, 0, 0, 0, 0, 0, 0],
        [1/2, 1/2, 0, 0, 0, 0, 0],
        [1/3, 1/3, 1/3, 0, 0, 0, 0],
        [3/16, 3/16, 3/8, 1/4, 0, 0, 0],
        [1/5, 1/5, 1/5, 1/5, 1/5, 0, 0],
        [5/24, 5/24, 5/36, 5/36, 5/36, 1/6, 0],
        [1/7, 1/7, 2/21, 2/21, 2/21, 2/7, 1/7],
    ])
    torch.testing.assert_close(_kernel(ids)[0], expected)
    ids[0, 3:] = torch.tensor([7, 4, 7, 4])
    torch.testing.assert_close(_kernel(ids)[0, :4], expected[:4])


def test_turn_operator_for_all_short_dyadic_prefixes_and_padding():
    rows = [list(items) + [-1] * (8 - n) for n in range(1, 9) for items in product((4, 9), repeat=n)]
    ids = torch.tensor(rows)
    actual = _kernel(ids)
    torch.testing.assert_close(actual, _explicit(ids), atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(actual.sum(-1), ids.ge(0).float())
    assert not torch.count_nonzero(actual.triu(diagonal=1))
    assert not torch.count_nonzero(actual[ids.lt(0)])


def test_turn_rejects_partial_predecessor_sets():
    mask = torch.ones((1, 3), dtype=torch.bool)
    adj = torch.tril(torch.ones((1, 3, 3), dtype=torch.bool), diagonal=-1)
    adj[0, 2, 0] = False
    relations = SpeakerRelationBuilder.build(torch.tensor([[4, 4, 7]]), mask)
    with pytest.raises(ValueError, match="full strict prefix"):
        turn_operator(row_operator(adj, mask, self_terms=True), None, adj, relations)


@pytest.mark.parametrize("ids", [[3, 3, 3, 3, 3], [4, 9, 4, 9, 4]])
@torch.no_grad()
def test_one_speaker_and_alternation_are_uniform_at_every_depth(ids):
    batch = _synthetic_inputs(42, "cpu")
    batch["speaker_ids_int"][0] = torch.tensor(ids)
    speaker = GraphModel(42, "speaker").eval()(**batch)
    turn = GraphModel(42, "turn").eval()(**batch)
    torch.testing.assert_close(turn.h_ta, speaker.h_ta, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["turn", "self_only"])
def test_four_depth_role_routing_and_full_backward_against_dense_oracle(mode):
    net = GraphModel(42, mode).eval()
    data = _synthetic_inputs(42, "cpu")
    data["speaker_ids_int"][0, 4] = 7
    out = net(**data, collect_mechanism=True)
    x = out.layer_states[0]
    ids = data["speaker_ids_int"]
    same = ids[:, :, None].eq(ids[:, None, :])
    kernel = _explicit(ids, mode)
    identity = torch.diag_embed(data["attention_mask"].float())
    effective = identity
    states = []
    for depth, readout in enumerate(net.graph_core.readouts, start=1):
        effective = kernel @ effective + 0.1 * identity
        own = (effective * same) @ x
        others = (effective * ~same) @ x
        if mode == "self_only":
            assert not torch.count_nonzero(others)
        states.append(readout(torch.cat((own, others), dim=-1)))
        parts = out.readout_components
        summed = parts[f"track_p_depth_{depth}"] + parts[f"track_q_depth_{depth}"]
        torch.testing.assert_close(summed, states[-1], atol=2e-5, rtol=2e-5)
    actual = torch.cat(out.layer_states[1:], dim=-1)
    expected = torch.cat(states, dim=-1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    params = (x, *net.graph_core.parameters())
    got = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    wanted = torch.autograd.grad(expected.square().sum(), params)
    for a, b in zip(got, wanted):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        assert torch.isfinite(a).all() and torch.count_nonzero(a)
    if mode == "self_only":
        for weight_grad in got[1:]:
            assert not torch.count_nonzero(weight_grad[:, net.graph_width:])


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_dialogues_padding_speaker_identity_and_prefix_invariance(mode):
    data = _synthetic_inputs(2026, "cpu")
    model = GraphModel(2026, mode).eval()
    out = model(**data)
    ids = data["speaker_ids_int"]
    renamed = torch.where(data["attention_mask"], 27 - ids, -1)
    torch.testing.assert_close(model(**{**data, "speaker_ids_int": renamed}).h_ta, out.h_ta, rtol=0, atol=0)
    for b, length in enumerate(data["lengths"].tolist()):
        for t in sorted({1, min(4, length), length}):
            short = {k: v[b:b+1, :t] for k, v in data.items() if v.ndim > 1}
            short["lengths"] = torch.tensor([t])
            torch.testing.assert_close(model(**short).logits_ta, out.logits_ta[b:b+1, :t], rtol=2e-5, atol=2e-5)
    if mode == "self_only":
        data["text_features"][0, :-1].neg_()
        data["speaker_ids_int"][0] = 7
        torch.testing.assert_close(model(**data).h_ta[0, -1], out.h_ta[0, -1], rtol=0, atol=0)
    data["speaker_ids_int"][0, :3] = torch.tensor([4, 9, 1])
    with pytest.raises(ValueError, match="two speaker"):
        model(**data)


@pytest.mark.parametrize("mode,arm", [("original", ORIGINAL), ("speaker", PRODUCT)])
@torch.no_grad()
def test_seed100_reproduces_existing_graph_and_all_shared_tensors(mode, arm):
    reference = DeepIntegrated003(arm).eval()
    actual = GraphModel(100, mode).eval()
    assert actual.arm == arm
    for (name, p), (other_name, q) in zip(actual.named_parameters(), reference.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    data = _synthetic_inputs(100, "cpu")
    torch.testing.assert_close(actual(**data).logits_ta, reference(**data).logits_ta, atol=0, rtol=0)


@pytest.mark.parametrize("mode", MODES)
def test_checkpoint_mode_seed_and_deployment_are_bound(mode):
    model = GraphModel(2026, mode)
    state = model.state_dict()
    assert state["_extra_state"]["mode"] == mode
    GraphModel(2026, mode).load_state_dict(state, strict=True)
    for other in MODES:
        if other != mode:
            with pytest.raises(ValueError, match="identity"):
                GraphModel(2026, other).load_state_dict(state, strict=False)
    with pytest.raises(ValueError, match="identity"):
        GraphModel(42, mode).load_state_dict(state)
    with pytest.raises(ValueError, match="identity"):
        model.deployment().load_state_dict(state)
    with pytest.raises(ValueError, match="identity"):
        SeededTrack(PRODUCT, seed=2026).load_state_dict(state)


def test_bad_construction_arguments_are_rejected():
    for args in [(2026, "unknown"), (2010, "speaker"), (2026, "turn", 1)]:
        with pytest.raises(ValueError):
            GraphModel(*args)


def test_probe_keeps_training_random_stream_and_counts_every_arm():
    before = torch.get_rng_state()
    result = json.loads(json.dumps(probe(2026, "cpu")))
    assert torch.equal(torch.get_rng_state(), before)
    assert result["status"] == "PASS" and result["synthetic_only"] is True
    assert result["modes"] == list(MODES)
    for mode in MODES:
        assert result["training_parameters"][mode] == (9425798 if mode == "original" else 2326402)
        assert result["deployment_parameters"][mode] == (9424634 if mode == "original" else 2325238)
