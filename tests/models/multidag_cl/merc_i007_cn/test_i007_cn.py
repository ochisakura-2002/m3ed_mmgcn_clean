"""SYNTHETIC_ONLY checks for C-N's strict memories and paired sphere head."""

from copy import deepcopy
from math import log, sqrt

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.experimental.merc_i007_cn.model import AUXILIARY, Model, prior_gru, sphere, strict_tracks
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_merc_a006.binding import verify_parameter_binding
from scripts.runtime.multidag_cl_merc_i007.recipe import objective
from scripts.runtime.multidag_cl_merc_i007_cn.runtime import verify_cn_parameter_binding


CPU = torch.device("cpu")
GRU_NAMES = ("gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0")


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _packed_gru():
    backing = torch.arange(10, dtype=torch.float32)
    named = [(name, nn.Parameter(backing[2 * index:2 * index + 2])) for index, name in enumerate(GRU_NAMES)]
    return backing, named


def _groups(named):
    return [{"params": [parameter for _, parameter in named]}]


def test_binding_accepts_only_complete_disjoint_gru_pack():
    _, named = _packed_gru()
    optimizer = torch.optim.AdamW(parameter for _, parameter in named)
    with pytest.raises(ValueError, match="missing, repeated, borrowed or invalid optimizer parameter"):
        verify_parameter_binding(named[:2], _groups(named[:2]), device=CPU)
    verify_cn_parameter_binding(named, optimizer.param_groups, device=CPU, native=(nn.Parameter(torch.ones(1)),))
    with pytest.raises(ValueError, match="unexpected shared"):
        verify_cn_parameter_binding(named[:2], _groups(named[:2]), device=CPU)
    outside_gru = [*named[:3], ("local.bias", named[3][1])]
    with pytest.raises(ValueError, match="unexpected shared"):
        verify_cn_parameter_binding(outside_gru, _groups(outside_gru), device=CPU)


def test_binding_rejects_overlap_even_with_different_first_addresses_or_storage_wrappers():
    backing, named = _packed_gru()
    overlapping = [(GRU_NAMES[0], nn.Parameter(backing[:3])), *named[1:]]
    with pytest.raises(ValueError, match="byte intervals overlap"):
        verify_cn_parameter_binding(overlapping, _groups(overlapping), device=CPU)

    buffer = bytearray(32)
    wrappers = [torch.frombuffer(buffer, dtype=torch.float32, count=4, offset=offset) for offset in (0, 4)]
    assert wrappers[0].untyped_storage().data_ptr() != wrappers[1].untyped_storage().data_ptr()
    overlapping = [(name, nn.Parameter(view)) for name, view in zip(GRU_NAMES, wrappers)]
    with pytest.raises(ValueError, match="byte intervals overlap"):
        verify_cn_parameter_binding(overlapping, _groups(overlapping), device=CPU)
    disjoint = [(GRU_NAMES[0], nn.Parameter(wrappers[0][:1])), overlapping[1]]
    with pytest.raises(ValueError, match="unexpected shared"):
        verify_cn_parameter_binding(disjoint, _groups(disjoint), device=CPU)


def test_binding_rejects_native_allocation_alias_even_for_disjoint_parameter_views():
    backing, named = _packed_gru()
    for native in (named[0][1], nn.Parameter(backing[8:])):
        with pytest.raises(ValueError, match="overlaps the native model"):
            verify_cn_parameter_binding(named, _groups(named), device=CPU, native=(native,))

    buffer = bytearray(32)
    candidate = torch.frombuffer(buffer, dtype=torch.float32, count=6)[:2]
    native = torch.frombuffer(buffer, dtype=torch.float32, count=2, offset=8)
    named = [(GRU_NAMES[0], nn.Parameter(candidate))]
    with pytest.raises(ValueError, match="overlaps the native model"):
        verify_cn_parameter_binding(named, _groups(named), device=CPU, native=(nn.Parameter(native),))


def test_binding_rejects_bad_registration_and_duplicate_named_parameters():
    first, second = (nn.Parameter(torch.ones(1)) for _ in range(2))
    named = [(GRU_NAMES[0], first), (GRU_NAMES[1], second)]
    for groups in ([{"params": [first]}], [{"params": [second, first]}], [{"params": [first, first]}],
                   [{"params": [first, nn.Parameter(second.detach().clone())]}],
                   [{"params": [first]}, {"params": [second]}]):
        with pytest.raises(ValueError, match="optimizer registration"):
            verify_cn_parameter_binding(named, groups, device=CPU)
    for duplicate in ([(GRU_NAMES[0], first), (GRU_NAMES[1], first)], [(GRU_NAMES[0], first), (GRU_NAMES[0], second)]):
        with pytest.raises(ValueError, match="optimizer registration"):
            verify_cn_parameter_binding(duplicate, _groups(duplicate), device=CPU)


@pytest.mark.parametrize("case", ("noncontiguous", "dtype", "device", "frozen", "tensor", "empty", "truncated"))
def test_binding_rejects_invalid_parameter_metadata_and_bounds(case):
    device = CPU
    parameter = nn.Parameter(torch.ones(2))
    if case == "noncontiguous":
        parameter = nn.Parameter(torch.ones(2, 4)[:, ::2])
    elif case == "dtype":
        parameter = nn.Parameter(parameter.detach().double())
    elif case == "device":
        device = torch.device("cuda:0")
    elif case == "frozen":
        parameter.requires_grad_(False)
    elif case == "tensor":
        parameter = torch.ones(2, requires_grad=True)
    elif case == "empty":
        parameter = nn.Parameter(torch.empty(0))
    elif case == "truncated":
        parameter.untyped_storage().resize_(parameter.element_size())
    named = [(GRU_NAMES[0], parameter)]
    reason = "invalid storage bounds" if case in ("empty", "truncated") else "not contiguous trainable FP32"
    with pytest.raises(ValueError, match=reason):
        verify_cn_parameter_binding(named, _groups(named), device=device)


def _batch():
    speakers = torch.tensor([[3, 9, 3, 9, 9, 3], [81, 81, 81, 81, -1, -1]])
    mask = speakers >= 0
    generator = torch.Generator().manual_seed(100)
    features = {f"{name}_features": torch.randn(2, 6, width, generator=generator) * mask[..., None]
                for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    return dict(features, speaker_ids_int=speakers, attention_mask=mask, lengths=mask.sum(1))


def _gru_reference(gru, writes, dialogue_ids):
    rows = []
    for batch, speakers in enumerate(dialogue_ids.tolist()):
        slots = {}
        old_states = []
        for index, identity in enumerate(speakers):
            zero = writes.new_zeros(gru.hidden_size)
            if identity < 0:
                old_states.append(zero)
                continue
            previous = slots.get(identity, zero)
            old_states.append(previous)
            i_r, i_z, i_n = F.linear(writes[batch, index], gru.weight_ih_l0, gru.bias_ih_l0).chunk(3)
            j_r, j_z, j_n = F.linear(previous, gru.weight_hh_l0, gru.bias_hh_l0).chunk(3)
            reset = (i_r + j_r).sigmoid()
            keep = (i_z + j_z).sigmoid()
            slots[identity] = (1 - keep) * (i_n + reset * j_n).tanh() + keep * previous
        rows.append(torch.stack(old_states))
    return torch.stack(rows)


def test_parameter_bill_and_draw_order_puts_prototypes_after_auxiliary_heads():
    before = torch.random.get_rng_state()
    model = Model()
    assert torch.equal(before, torch.random.get_rng_state())
    ordered = [f"encoders.{m}.{key}" for m in "AVT" for key in ("input", "factor")]
    ordered += ["interaction", *[f"graph_core.readouts.{i}" for i in range(4)], "gru",
                "local.0", "local.2", "context.0", "context.2", "auxiliary_heads.T", "auxiliary_heads.AV"]
    layers = dict(model.named_modules())
    assert ordered == [name for name, layer in layers.items() if isinstance(layer, (nn.Linear, nn.GRU))]
    generator = torch.Generator().manual_seed(1000703)
    for name in ordered:
        layer = layers[name]
        if isinstance(layer, nn.GRU):
            radius = 1 / sqrt(96)
            for value in (layer.weight_ih_l0, layer.weight_hh_l0):
                expected = torch.empty_like(value).uniform_(-radius, radius, generator=generator)
                torch.testing.assert_close(value, expected, atol=0, rtol=0)
            assert layer.bias_ih_l0.count_nonzero() == layer.bias_hh_l0.count_nonzero() == 0
        else:
            radius = 1 / sqrt(layer.in_features)
            expected = torch.empty_like(layer.weight).uniform_(-radius, radius, generator=generator)
            torch.testing.assert_close(layer.weight, expected, atol=0, rtol=0)
            if layer.bias is not None:
                assert layer.bias.count_nonzero() == 0
    for prototype in (model.local_prototypes, model.past_prototypes):
        expected = torch.empty(6, 2, 128).normal_(0, 1 / sqrt(128), generator=generator)
        torch.testing.assert_close(prototype, expected, atol=0, rtol=0)
    named = list(model.named_parameters(remove_duplicate=False))
    assert len({p.untyped_storage().data_ptr() for _, p in named}) == len(named)
    assert sum(p.numel() for _, p in named) == 1876812
    assert sum(p.numel() for p in model.deployment().parameters()) == 1875936
    assert set(model.state_dict()) - set(model.deploy_state_dict()) == set(AUXILIARY)
    bad = deepcopy(model.state_dict())
    bad["past_prototypes"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="past_prototypes"):
        model.load_state_dict(bad)


def test_sphere_exact_boundary_and_zero_jacobian_contract():
    vectors = torch.tensor([[0., 0.], [.5e-6, 0.], [1e-6, 0.], [2e-6, 0.]],
                           dtype=torch.float64, requires_grad=True)
    normalized = sphere(vectors)
    torch.testing.assert_close(normalized, torch.tensor([[0., 0.], [.5, 0.], [1., 0.], [1., 0.]],
                                                        dtype=vectors.dtype), atol=0, rtol=0)
    radial, = torch.autograd.grad(normalized[:, 0].sum(), vectors, retain_graph=True)
    tangential, = torch.autograd.grad(normalized[:, 1].sum(), vectors)
    torch.testing.assert_close(radial[:, 0], torch.tensor([1e6, 1e6, 0, 0], dtype=vectors.dtype), atol=0, rtol=0)
    torch.testing.assert_close(tangential[:, 1], torch.tensor([1e6, 1e6, 1e6, .5e6], dtype=vectors.dtype),
                               atol=0, rtol=0)
    assert radial[:, 1].count_nonzero() == tangential[:, 0].count_nonzero() == 0


def test_packed_gru_matches_strict_old_state_and_differentiable_recurrence():
    model = Model()
    batch = _batch()
    speakers, mask = batch["speaker_ids_int"], batch["attention_mask"]
    first = (speakers == speakers[:, :1]) & mask
    slots = torch.stack((first, ~first & mask), dim=1)
    generator = torch.Generator().manual_seed(100)
    writes = (torch.randn(2, 6, 336, generator=generator) * mask[..., None]).requires_grad_()
    packed = prior_gru(model.gru, writes, slots)
    online = _gru_reference(model.gru, writes, speakers)
    torch.testing.assert_close(packed, online, atol=1e-6, rtol=1e-5)
    assert packed[:, 0].count_nonzero() == packed[0, 1].count_nonzero() == 0
    assert packed[0, 2].count_nonzero() > 0 and packed[~mask].count_nonzero() == 0
    parameters = (writes, *model.gru.parameters())
    actual_gradient = torch.autograd.grad(packed.square().sum(), parameters)
    reference_gradient = torch.autograd.grad(online.square().sum(), parameters)
    for actual, expected in zip(actual_gradient, reference_gradient):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert actual_gradient[0][0, -1].count_nonzero() == 0


def test_strict_track_pre_projection_equals_original_readout_minus_diagonal():
    model = Model()
    batch = _batch()
    mask, speakers = batch["attention_mask"], batch["speaker_ids_int"]
    generator = torch.Generator().manual_seed(100)
    x = (torch.randn(2, 6, 336, generator=generator) * mask[..., None]).requires_grad_()
    adjacency = build_causal_utterance_adjacency(mask, batch["lengths"], window_past=None, self_loop=False)
    relations = SpeakerRelationBuilder.build(speakers, mask)
    strict, sources, _slots = strict_tracks(model.graph_core, x, adjacency, relations, mask, capture=True)
    native = model.graph_core(x, adjacency, relations, mask)
    coefficient = 1.
    times = torch.arange(1, 7)[None, :, None]
    history = adjacency.any(-1)[..., None]
    reference = []
    for full, readout in zip(native, model.graph_core.readouts):
        coefficient = coefficient / times + .1
        own_input = torch.cat((coefficient * x, torch.zeros_like(x)), dim=-1)
        reference.append((full - readout(own_input)).masked_fill(~history, 0))
    for actual, expected in zip(strict, reference):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert all(a[0, 1].count_nonzero() == 0 for a, _ in sources)
    assert all(b[1].count_nonzero() == 0 for _, b in sources)
    parameters = (x, *model.graph_core.parameters())
    actual_gradient = torch.autograd.grad(sum(layer.square().sum() for layer in strict), parameters)
    expected_gradient = torch.autograd.grad(sum(layer.square().sum() for layer in reference), parameters)
    for actual, expected in zip(actual_gradient, expected_gradient):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_paired_logits_swap_and_ablate_with_identical_weights():
    model = Model().eval()
    batch = _batch()
    out = model(**batch, collect_mechanism=True)
    views = model.views(out)
    mask = out.mask
    assert out.h_ta.shape == (2, 6, 256)
    assert all(layer.shape == (2, 6, 336) for layer in out.layer_states)
    assert out.h_ta[~mask].count_nonzero() == 0
    assert torch.all(views["context_norm"][:, 0] == 0)
    a, b = views["a"], views["b"]
    torch.testing.assert_close(out.logits_ta[mask], (a + b).logsumexp(-1)[mask] - log(2), atol=0, rtol=0)
    a_difference = (a[..., 0] - a[..., 1]) / 2
    b_difference = (b[..., 0] - b[..., 1]) / 2
    expected = torch.log1p(a_difference.tanh() * b_difference.tanh())
    torch.testing.assert_close((out.logits_ta - views["z_ind"])[mask], expected[mask], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(views["rho"], (a + b).softmax(-1), atol=0, rtol=0)
    assert torch.all((out.logits_ta - views["z00"])[mask].abs() <= 3.000001)
    for name in ("z00", "z01", "z10", "memory00", "memory01", "memory10"):
        torch.testing.assert_close(views[name][:, 0], out.logits_ta[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(model.deployment()(**batch).logits_ta, out.logits_ta, atol=0, rtol=0)
    model.local_prototypes.copy_(model.local_prototypes.flip(1))
    model.past_prototypes.copy_(model.past_prototypes.flip(1))
    torch.testing.assert_close(model(**batch).logits_ta, out.logits_ta, atol=1e-6, rtol=1e-6)
    model.past_prototypes[:, 1].copy_(model.past_prototypes[:, 0])
    collapsed = model(**batch, collect_mechanism=True)
    torch.testing.assert_close(collapsed.logits_ta[mask], model.views(collapsed)["z_ind"][mask], atol=1e-6, rtol=1e-6)


def test_causal_full_graph_dropout_and_gradient_group_reachability():
    model = Model().eval()
    batch = _batch()
    batch["audio_features"].requires_grad_()
    out = model(**batch)
    gradient, = torch.autograd.grad(out.logits_ta[0, 2].square().sum(), batch["audio_features"])
    assert gradient[0, 3:].count_nonzero() == gradient[1].count_nonzero() == 0
    model.train()
    calls = []
    handle = model.dropout.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    try:
        out = model(**batch)
    finally:
        handle.remove()
    assert calls == [(2, 6, 256)] and model.dropout.p == .2 and model.gru.dropout == 0.
    labels = torch.full_like(out.mask, -100, dtype=torch.int64)
    labels[out.mask] = torch.arange(int(out.mask.sum())) % 6
    hard = F.cross_entropy(out.logits_ta[out.mask], labels[out.mask])
    losses, _, stats = objective("C-N", 71, model, out, labels, hard)
    assert stats["backward_scale"] == int(out.mask.sum()) / 690
    losses["backward_objective"].backward()
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        group = model.gradient_group(name)
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        groups[group] = groups.get(group, 0.) + parameter.grad.norm().item()
    expected = {"context", "gru", "interaction", "local", "local_prototypes", "past_prototypes",
                "auxiliary_heads.T", "auxiliary_heads.AV", *{f"encoders.{modality}" for modality in "AVT"},
                *{f"graph_core.readouts.{depth}" for depth in range(4)}}
    assert set(groups) == expected and min(groups.values()) > 0
