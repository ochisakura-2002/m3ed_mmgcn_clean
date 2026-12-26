"""Synthetic-only P3 controls, paired trajectories and recovery."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from models.multidag_cl.deep_integrated_003.model import FACTOR
from models.multidag_cl.graph_core_variants.common import row_operator
from scripts.runtime.multidag_cl_paper_validation import engine, training as validation
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_seed_study import evidence, models, training as r19
from scripts.runtime.multidag_cl_source_mass.model import _allocate
from scripts.runtime.multidag_cl_supplement import controls, graph, training

CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def isolate():
    rng = engine.rng(CPU)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        engine.restore(rng, CPU)
        torch.set_num_threads(threads)


def _inputs(meld):
    if meld:
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(42, CPU)))
    return _synthetic_inputs(42, CPU)


def test_joint_differences_mask_sources_and_keep_first_turn_accessible():
    speakers = torch.tensor([[0, 1, 0, 1, 1, -1]])
    mask = speakers >= 0
    visible = mask[..., None].expand(-1, -1, 3).clone()
    visible[0, 0, 1] = False  # same reference unavailable on V for turn 2
    visible[0, 1, 0] = False  # adjacent reference unavailable on A for turn 2
    values = torch.tensor([1., 3., 7., 13., 15., 0.]).view(1, -1, 1)
    factors = dict.fromkeys("AVT", values)
    for adjacent in (True, False):
        x = controls.joint_differences(factors, speakers, visible, mask, adjacent=adjacent)
        assert not x[0, [0, 1, 5]].any()
        assert x[0, 2].tolist() == [4. if adjacent else 6., 0., 0., 0., 0.]
        d = 6. if adjacent else 10.
        assert x[0, 3].tolist() == [d, 0., d, 0., d*13]
        assert x[0, 4].tolist() == [2., 2., 2., 30., 30.]


def test_last_hop_agrees_with_incoming_edge_expansion():
    # Read both channels before the linear readouts. At depth two an earlier
    # source can arrive through a sender of the opposite speaker group.
    base = nn.Module()
    base.hidden_dim = 1
    base.initial_residual = 0.1
    base.readouts = nn.ModuleList(nn.Identity() for _ in range(4))
    graph = controls.LastHop(base)
    x = torch.tensor([[[1.], [7.], [13.], [17.], [0.]]])
    speakers = torch.tensor([[0, 1, 0, 2, -1]])
    mask = speakers >= 0
    adjacency = (mask[:, :, None] & mask[:, None, :]).tril(-1)
    k = row_operator(adjacency, mask, self_terms=True)
    weights = torch.diag_embed(mask.float())
    for actual in graph(x, speakers, mask):
        by_edge = k[..., None] * weights[:, None, :, :]
        residual = 0.1 * torch.diag_embed(mask.float())
        same = (speakers[:, :, None] == speakers[:, None, :])[..., None]
        own = (by_edge * same).sum(2) + residual
        other = (by_edge * ~same).sum(2)
        weights = by_edge.sum(2) + residual
        masses = torch.stack([(p * adjacency).sum(-1) for p in (own, other)], -1)
        current = weights.diagonal(dim1=1, dim2=2)[..., None] * x
        expected = _allocate(own @ x, other @ x, current, masses)
        torch.testing.assert_close(actual, expected)
        assert not actual[0, -1].any()


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", controls.MODES)
def test_initialization_deployment_and_causality(mode, meld):
    x = _inputs(meld)
    baseline = models.build("shared", meld, 42)
    model = controls.build(mode, meld, 42)
    assert model.state_dict().keys() == baseline.state_dict().keys()
    for k, p in model.named_parameters():
        assert torch.equal(p, dict(baseline.named_parameters())[k])
    with torch.no_grad():
        model.change.weight[:, :FACTOR].copy_(0.3 * torch.eye(FACTOR))
        model.eval()
        pred = validation.logits(model(**x))
        changed = {k: v.clone() for k, v in x.items()}
        changed["audio" if meld else "audio_features"][0, 3:].neg_()
        changed["text" if meld else "text_features"][1].neg_()
        altered = validation.logits(model(**changed))
        assert torch.equal(pred[0, :3], altered[0, :3])
        assert torch.equal(pred[2], altered[2])
        assert torch.equal(validation.logits(model.deployment()(**x)), pred)
        mask = x["mask" if meld else "attention_mask"]
        assert not pred[~mask].any()
        if mode == "last_hop":
            baseline.eval().load_state_dict(model.state_dict(), strict=True)
            assert not torch.allclose(validation.logits(baseline(**x)), pred)


@pytest.mark.parametrize("mode,reference", [("joint_same", "shared"), ("joint_adjacent", "adjacent_matched")])
@pytest.mark.parametrize("meld", [False, True])
def test_all_visible_matches_r19_loss_gradients_and_logits(mode, reference, meld):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    if meld:
        for key in ("audio", "visual"):
            data[key][..., 0] = mask.float()
    y = torch.zeros_like(mask, dtype=torch.long).masked_fill(~mask, -1)
    prev = models.build(reference, meld, 100)
    model = controls.build(mode, meld, 100)
    with torch.no_grad():
        prev.change.weight.copy_(torch.randn_like(prev.change.weight) * 0.001)
    model.load_state_dict(prev.state_dict(), strict=True)
    with torch.random.fork_rng(devices=[]):
        expected = models.objective(prev, reference, data, y, meld, 0)
        expected.backward()
    actual = validation.objective(model, "shared", data, y, meld, 0)
    actual.backward()
    assert torch.equal(expected, actual)
    for p, q in zip(prev.parameters(), model.parameters()):
        assert (p.grad is q.grad is None) or torch.equal(p.grad, q.grad)
    assert torch.equal(validation.logits(prev.eval()(**data)), validation.logits(model.eval()(**data)))


@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    raw, data, opts, _, _ = evidence.inputs_for(True, tmp_path_factory.mktemp("receipt"), False, seeds=(42,))
    rec = training.bind(raw)
    assert raw["binding_sha256"] == rec["supplement"]["parent_binding"]
    assert "supplement" not in raw
    assert rec["supplement"]["new_fits"] == 8
    assert rec["supplement"]["new_updates"] == 32
    return rec, data, r19.initial_stream(data, opts, 42)


@pytest.mark.parametrize("ds", ["iemocap", "meld"])
def test_training_probe(registered, ds):
    rec, data, _ = registered
    probe = training.probe(ds, data[ds], rec, CPU)
    assert probe["updates"] == 0 and probe["backward"] == 4
    changed = deepcopy(rec)
    changed[ds]["epochs"] += 1
    with pytest.raises(ValueError, match="receipt changed"):
        training.probe(ds, data[ds], changed, CPU)


@pytest.mark.parametrize("ds,mode", [("iemocap", "joint_same"), ("meld", "last_hop"),
                                      ("iemocap", "mmgcn_prefix")])
def test_epoch_resume_and_strict_selection(registered, tmp_path, ds, mode):
    rec, data, stream = registered
    args = ds, mode, data[ds], rec, CPU, stream, 42
    folder = tmp_path / "resumed"
    assert training.fit(folder, *args, pause=1) is None
    resumed = training.fit(folder, *args)
    assert training.read_result(folder, rec, ds, mode, 42) == resumed
    direct = training.fit(tmp_path / "direct", *args)
    assert resumed["best"] == direct["best"] and resumed["last"] == direct["last"]
    for a, b in zip(resumed["history"], direct["history"]):
        assert a["steps"] == b["steps"]

    def rank(row):
        return row["dev"]["weighted_f1"], -row["dev"]["loss"], -row["epoch"]

    assert resumed["selected"] == max(direct["history"], key=rank)["epoch"]
    with pytest.raises(ValueError, match="invalid supplemental job"):
        training.fit(folder, ds, "shared", data[ds], rec, CPU, stream, 42)


@pytest.mark.parametrize("meld", [False, True])
def test_mmgcn_initialization_rng_loss_and_causality(meld):
    x = _inputs(meld)
    mask = x["mask" if meld else "attention_mask"]
    y = torch.zeros_like(mask, dtype=torch.long).masked_fill(~mask, -1)
    before = torch.get_rng_state()
    a = graph.build("mmgcn_prefix", meld, 42)
    b = graph.build("mmgcn_prefix", meld, 42)
    assert torch.equal(before, torch.get_rng_state())
    with torch.random.fork_rng(devices=[]):
        expected = nn.functional.cross_entropy(a(**x)[mask], y[mask])
    actual = validation.objective(b, training._loss_mode("mmgcn_prefix"), x, y, meld, 0)
    assert torch.equal(expected, actual)
    with torch.no_grad():
        pred = a.eval()(**x)
        assert not pred[~mask].any()
        changed = {k: v.clone() for k, v in x.items()}
        changed["audio" if meld else "audio_features"][0, 3:].neg_()
        changed["text" if meld else "text_features"][1].neg_()
        pred2 = a(**changed)
        assert torch.equal(pred[0, :3], pred2[0, :3])
        assert torch.equal(pred[2], pred2[2])
