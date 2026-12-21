"""Independent strict-history coefficient, gradient and paired model checks."""

import json
import math

import pytest
import torch

from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import Candidate as OriginalCandidate
from scripts.runtime.multidag_cl_parallel_study.meld_model import MeldModel as OriginalMeld
from scripts.runtime.multidag_cl_role_history.model import RoleModel
from scripts.runtime.multidag_cl_source_mass.model import (
    MELD_MODES, MODES, Candidate, DyadicMassTrack, MeldModel, MultipartyReadout,
    _allocate, _synthetic, _synthetic_inputs, probe,
)


def _exact(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def _graph_args(ids):
    mask = ids.ge(0)
    adjacency = (mask[:, :, None] & mask[:, None, :]).tril(diagonal=-1)
    return adjacency, SpeakerRelationBuilder.build(ids, mask), mask


def _oracle(graph, x, ids, mode):
    """Explicit per-source expansion, using double precision for the coefficients."""
    batches = []
    for features, row in zip(x, ids.tolist()):
        n = len(row)
        identity = torch.diag(torch.tensor([s >= 0 for s in row], dtype=torch.float64))
        kernel = identity.tril().cumsum(0) / torch.arange(1, n+1)[:, None]
        kernel *= identity.diag()[:, None]
        weights = identity
        states = []
        for layer in graph.readouts:
            weights = kernel @ weights + 0.1 * identity
            pairs = torch.zeros((2, n, n), dtype=torch.float64)
            for i, speaker in enumerate(row):
                if speaker < 0:
                    break
                pairs[0, i, i] = weights[i, i]
                if mode == "balanced":
                    pairs[:, i, :i] = 0.5 * weights[i, :i]
                    continue
                groups = [[j for j in range(i) if (row[j] != speaker) == is_other]
                          for is_other in (False, True)]
                masses = [float(weights[i, group].sum()) for group in groups]
                for k, group in enumerate(groups):
                    if not group:
                        continue
                    share = math.sqrt(masses[k]) / sum(map(math.sqrt, masses))
                    pairs[k, i, group] = weights[i, group] * (sum(masses) * share / masses[k])
            torch.testing.assert_close(pairs.sum((0, 2)), weights.sum(1))
            own, other = pairs.to(x.dtype) @ features
            states.append(layer(torch.cat((own, other), dim=-1)))
        batches.append(torch.stack(states))
    return torch.stack(batches, dim=1)


@pytest.mark.parametrize("case", ["dyadic", "multiparty", "balanced"])
def test_all_depths_and_gradients_against_explicit_source_coefficients(case):
    row = ([0, 0, 0, 5, 0, 5, 5, 5, 0, 0, 0, 5, 0] if case == "dyadic" else
           [0, 0, 0, 1, 1, 2, 4, 2, 3, 5, 6, 7, 8])
    ids = torch.tensor([row, [6, 4, 4, 6, 6, 6, 4] + [-1]*6, [2]*5 + [-1]*8, [1] + [-1]*12])
    mask = ids.ge(0)
    features = torch.randn(*ids.shape, 7, generator=torch.Generator().manual_seed(30))
    x = (features * mask[..., None]).requires_grad_()
    base = TrackCore(7)
    mode = "balanced" if case == "balanced" else "mass"
    if case == "dyadic":
        graph = DyadicMassTrack(base)
        states = graph(x, *_graph_args(ids))
    else:
        graph = MultipartyReadout(base, mode)
        states = graph(x, ids, mask)
    actual = torch.stack(states)
    expected = _oracle(graph, x, ids, mode)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert not torch.count_nonzero(actual[:, ~mask])
    params = (x, *graph.parameters())
    got = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    wanted = torch.autograd.grad(expected.square().sum(), params)
    for a, b in zip(got, wanted):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        assert torch.isfinite(a).all() and torch.count_nonzero(a)


def test_readout_preserves_self_and_total_and_scales_only_present_roles():
    masses = torch.tensor([[[0., 0.], [0.2, 0.], [0., 0.3], [0.4, 0.4], [0.6, 0.2]]])
    current = torch.tensor([[[0.3, 0.]]]).expand(1, 5, 2)
    own = current + torch.stack((torch.zeros_like(masses[..., 0]), masses[..., 0]), dim=-1)
    other = torch.stack((masses[..., 1], torch.zeros_like(masses[..., 1])), dim=-1)
    out = _allocate(own, other, current, masses)
    _exact(out[:, :4], torch.cat((own, other), dim=-1)[:, :4])
    _exact(out[..., 0], current[..., 0])
    torch.testing.assert_close(out[..., 1] + out[..., 2], masses.sum(-1))
    torch.testing.assert_close(out[0, 4, 1] / out[0, 4, 2], torch.tensor(math.sqrt(3.0)))


@pytest.mark.parametrize("length", [1, 2, 89, 213])
def test_dyadic_and_multiparty_mass_agree_on_lopsided_histories(length):
    ids = torch.zeros(2, length, dtype=torch.long)
    if length > 1:
        ids[0, 1] = 7
    if length >= 3:
        ids[0, -1] = 7
    x = torch.randn(2, length, 3, generator=torch.Generator().manual_seed(551))
    base = TrackCore(3)
    original = base(x, *_graph_args(ids))
    dyadic = DyadicMassTrack(base)(x, *_graph_args(ids))
    multi = MultipartyReadout(base, "mass")(x, ids, ids.ge(0))
    for a, b, c in zip(dyadic, multi, original):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        _exact(a[1], c[1])
        _exact(a[:, :2], c[:, :2])


def test_dyadic_rejects_other_speakers_and_nonuniform_graph_contracts():
    graph = DyadicMassTrack(TrackCore(4))
    x = torch.ones(1, 3, 4)
    with pytest.raises(ValueError, match="two speaker"):
        graph(x, *_graph_args(torch.tensor([[0, 3, 1]])))
    adjacency, relations, mask = _graph_args(torch.tensor([[0, 0, 1]]))
    adjacency[0, 2, 0] = False
    with pytest.raises(ValueError, match="full strict"):
        graph(x, adjacency, relations, mask)


@torch.no_grad()
def test_balanced_agrees_with_old_identity_ablation_and_ignores_all_speaker_ids():
    ids = torch.tensor([[1, 0, 1, 1, 0], [5, 5, 5, -1, -1]])
    x = torch.randn(2, 5, 384) * ids.ge(0)[..., None]
    old = RoleModel(2026, "balanced").graph_core
    current = MeldModel("balanced").graph_core
    expected = old(x, *_graph_args(ids))
    actual = current(x, ids, ids.ge(0))
    alternative = current(x, torch.arange(5).expand_as(ids), ids.ge(0))
    for a, b, c in zip(expected, actual, alternative):
        _exact(a, b)
        _exact(b, c)


@pytest.mark.parametrize("mode", MODES)
def test_iemocap_checkpoint_mode_seed_and_deployment(mode):
    model = Candidate(2026, mode)
    state = model.state_dict()
    assert state["_extra_state"]["mode"] == mode
    Candidate(2026, mode).load_state_dict(state)
    for other in MODES:
        if other != mode:
            with pytest.raises(ValueError, match="identity"):
                Candidate(2026, other).load_state_dict(state)
    with pytest.raises(ValueError, match="identity"):
        Candidate(42, mode).load_state_dict(state)
    with pytest.raises(ValueError, match="identity"):
        model.deployment().load_state_dict(state)
    data = _synthetic_inputs(2026, "cpu")
    out = model.eval()(**data, collect_mechanism=True)
    for i, layer in enumerate(out.layer_states[1:], start=1):
        parts = out.readout_components
        restored = parts[f"track_p_depth_{i}"] + parts[f"track_q_depth_{i}"]
        torch.testing.assert_close(restored, layer, atol=2e-5, rtol=2e-5)
    _exact(model.deployment()(**data).logits_ta, out.logits_ta)


@pytest.mark.parametrize("dataset,modes", [("iemocap", MODES), ("meld", MELD_MODES)])
def test_training_initialization_and_dropout_with_the_original_models(dataset, modes):
    with torch.random.fork_rng(devices=[]):
        rng = torch.get_rng_state()
        for mode in (None, *modes):
            torch.set_rng_state(rng)
            if dataset == "iemocap":
                net = Candidate(2026, mode) if mode else OriginalCandidate(2026, "speaker")
                logits = net(**_synthetic_inputs(101, "cpu")).logits_ta
            else:
                net = MeldModel(mode) if mode else OriginalMeld("speaker")
                logits = net(*_synthetic(101, "cpu"))["logits"]
            if mode is None:
                expected = dict(net.named_parameters())
                baseline, after = logits, torch.get_rng_state()
                continue
            assert net.mode == mode
            actual = dict(net.named_parameters())
            assert list(expected) == list(actual)
            for key, p in expected.items():
                _exact(actual[key], p)
            assert torch.equal(after, torch.get_rng_state())
            if mode in ("speaker", "prior"):
                _exact(logits, baseline)


def test_probe_keeps_rng_and_reports_both_counts():
    rng = torch.get_rng_state()
    report = json.loads(json.dumps(probe(2026, "cpu")))
    assert torch.equal(torch.get_rng_state(), rng)
    assert report["status"] == "PASS" and report["synthetic_only"]
    for key, modes, train, deploy in (("iemocap", MODES, 2326402, 2325238),
                                      ("meld", MELD_MODES, 2135985, 2134627)):
        assert report[key] == {"modes": list(modes), "training_parameters": train,
                               "deployment_parameters": deploy}
