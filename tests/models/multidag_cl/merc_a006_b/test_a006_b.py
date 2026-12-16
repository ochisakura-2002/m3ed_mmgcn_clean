"""CPU-only mathematical checks for A006-B, using fresh synthetic inputs."""

from copy import deepcopy
from inspect import signature
from math import sqrt

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.experimental.merc_a006_b.model import ARM, PARAMETERS, make_model
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from models.multidag_cl.graph_core_variants.track import TrackCore


@pytest.fixture(autouse=True, scope="module")
def cpu_scope():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(100)
            yield
    finally:
        torch.set_num_threads(original)


def inputs():
    speakers = torch.tensor([[4, 8, 8, 4, 8, 4], [9, 9, 9, -1, -1, -1], [0, -1, -1, -1, -1, -1]])
    mask = speakers.ge(0)
    rng = torch.Generator().manual_seed(100)
    batch = {"speaker_ids_int": speakers, "attention_mask": mask, "lengths": mask.sum(1)}
    for name, width in (("audio", 1582), ("visual", 342), ("text", 1024)):
        batch[name + "_features"] = torch.randn(*mask.shape, width, generator=rng) * mask[..., None]
    return batch


def check_prefix(states, readouts, speakers):
    # Independent O(L^2) oracle using the actual source ID as a persistent key.
    for b, row in enumerate(speakers):
        length = int((row >= 0).sum())
        row = row[:length]
        x = states[0][b, :length]
        sources = {int(v): x * (row == v)[:, None] for v in row.unique()}
        previous = sources
        for depth, layer in enumerate(readouts, 1):
            current = {key: torch.stack([prev[:i + 1].mean(0) for i in range(length)]) + .1 * sources[key]
                       for key, prev in previous.items()}
            same = torch.stack([current[int(s)][i] for i, s in enumerate(row)])
            other = sum(current.values()) - same
            torch.testing.assert_close(same[0], (1 + .1 * depth) * x[0])
            assert not other[0].count_nonzero()
            expected = F.linear(torch.cat((same, other), -1), layer.weight)
            torch.testing.assert_close(states[depth][b, :length], expected)
            previous = current


@torch.no_grad()
def test_native_off_schema_count_storage_roundtrip_and_deploy():
    rng = torch.get_rng_state()
    cuda = torch.cuda.is_initialized()
    data = inputs()
    off = make_model(enabled=False).eval()
    native = DeepIntegrated003(PRODUCT).eval()
    assert type(off) is DeepIntegrated003
    assert off.state_dict().keys() == native.state_dict().keys()
    for key, value in off.state_dict().items():
        if key == "_extra_state":
            assert value == native.get_extra_state()
        else:
            assert torch.equal(value, native.state_dict()[key])
    torch.testing.assert_close(off(**data).logits_ta, native(**data).logits_ta, rtol=0, atol=0)
    model = make_model(enabled=True, native=native)
    assert model.arm == ARM and type(model.graph_core) is TrackCore
    assert "labels" not in signature(model.forward).parameters
    pointers = [p.data_ptr() for _, p in model.named_parameters(remove_duplicate=False)]
    assert len(set(pointers)) == len(pointers)
    assert set(pointers).isdisjoint({p.data_ptr() for p in native.parameters()})
    assert all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters())
    deploy = model.deployment()
    assert tuple(sum(p.numel() for p in m.parameters()) for m in (model, deploy)) == PARAMETERS == (2270152, 2268988)
    assert model.state_dict().keys() - deploy.state_dict().keys() == {
        f"auxiliary_heads.{head}.{key}" for head in ("T", "AV") for key in ("weight", "bias")}
    for source in (model, deploy):
        clone = make_model(enabled=True, deploy=source.deploy).eval()
        clone.load_state_dict(source.state_dict(), strict=True)
        torch.testing.assert_close(model(**data).logits_ta, clone(**data).logits_ta, rtol=0, atol=0)
        assert source.get_extra_state()["arm"] == ARM
        assert not clone(**data).auxiliary
        with pytest.raises(ValueError):
            clone.load_state_dict((model if source.deploy else deploy).state_dict())
        bad = source.state_dict()
        bad["_extra_state"]["arm"] = PRODUCT
        with pytest.raises(ValueError):
            clone.load_state_dict(bad)
        bad = source.state_dict()
        bad["interaction.weight"] = bad["interaction.weight"].double()
        with pytest.raises(ValueError):
            clone.load_state_dict(bad)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.cuda.is_initialized() == cuda


@torch.no_grad()
def test_four_track_depths_causality_padding_and_isolation():
    model = make_model(enabled=True).eval()
    data = inputs()
    out = model(**data)
    assert not torch.triu(out.adjacency).any()
    assert not out.logits_ta[~out.mask].count_nonzero()
    assert torch.equal(out.mask, data["attention_mask"])
    for states in out.branch_states:
        assert len(states) == 5
        assert all(not h[~out.mask].count_nonzero() for h in states)
        check_prefix(states, model.graph_core.readouts, data["speaker_ids_int"])
    changed = deepcopy(data)
    for name, value in changed.items():
        if name.endswith("_features"):
            value[0, 3:] += 7
    changed["speaker_ids_int"][0, 3:] = torch.tensor([8, 4, 8])
    torch.testing.assert_close(model(**changed).logits_ta[:, :3], out.logits_ta[:, :3], atol=0, rtol=0)
    renamed = torch.where(out.mask, 40 - data["speaker_ids_int"], -1)
    result = model(**dict(data, speaker_ids_int=renamed, attention_mask=out.mask.long()))
    torch.testing.assert_close(result.logits_ta, out.logits_ta, atol=0, rtol=0)
    reordered = {k: v.flip(0) for k, v in data.items()}
    torch.testing.assert_close(model(**reordered).logits_ta, out.logits_ta.flip(0))
    for b, length in ((0, 3), (1, 3), (2, 1)):
        trimmed = {k: v[b:b + 1, :length] for k, v in data.items() if k != "lengths"}
        trimmed["lengths"] = torch.tensor([length])
        torch.testing.assert_close(model(**trimmed).logits_ta[0], out.logits_ta[b, :length])


@torch.no_grad()
def test_availability_and_invisible_values():
    model = make_model(enabled=True).eval()
    data = inputs()
    for selector in ("A", "V", "T", "AV", "TA", "TV", "TAV", None):
        availability = torch.tensor([name in (selector or "") for name in "AVT"]).expand(3, 6, 3)
        out = model(**data, availability=availability)
        changed = deepcopy(data)
        for i, name in enumerate(("audio", "visual", "text")):
            changed[name + "_features"][out.mask & ~availability[..., i]] = 123
        result = model(**changed, availability=availability)
        torch.testing.assert_close(result.logits_ta, out.logits_ta, rtol=0, atol=0)
        if selector:
            torch.testing.assert_close(model(**data, active_modalities=selector).logits_ta, out.logits_ta)
        if selector not in ("TA", "TV", "TAV"):
            assert not out.interactions["q"].count_nonzero()


@torch.no_grad()
def test_invalid_inputs_rejected():
    model = make_model(enabled=True).eval()
    data = inputs()
    invalid = (("speaker_ids_int", (0, 2), 15), ("speaker_ids_int", (1, 4), 3),
               ("speaker_ids_int", (0, 0), -1), ("attention_mask", (0, 2), False),
               ("lengths", 0, 7), ("lengths", 1, 0), ("audio_features", (1, 5, 0), 1.0),
               ("text_features", (1, 1, 0), float("nan")), ("visual_features", (0, 0, 0), float("inf")))
    for name, index, value in invalid:
        batch = deepcopy(data)
        batch[name][index] = value
        with pytest.raises((ValueError, TypeError)):
            model(**batch)
    for name in data:
        with pytest.raises((ValueError, TypeError)):
            model(**dict(data, **{name: data[name].double()}))
    for bad in ({"labels": torch.zeros(3, 6)}, {"active_modalities": "AT"},
                {"availability": torch.ones(3, 6, 3)}, {"attention_mask": data["attention_mask"].long() * 2}):
        with pytest.raises((ValueError, TypeError)):
            model(**dict(data, **bad))


def objective(output):
    labels = torch.arange(int(output.mask.sum())) % 6
    assert set(output.auxiliary) == {"T", "AV"}
    return (F.cross_entropy(output.logits_ta[output.mask], labels)
            + sum(.1 * F.cross_entropy(value[output.mask], labels) for value in output.auxiliary.values()))


def test_single_dropout_main_classifier_and_rng():
    model = make_model(enabled=True)
    assert type(model.classifier[4]) is nn.Dropout and model.classifier[4].p == .4
    data = inputs()
    for training in (True, False):
        rng = torch.get_rng_state()
        calls = []
        handles = [layer.register_forward_hook(
            lambda module, args, result: calls.append((type(module), module.training, args[0].shape)))
                   for layer in (model.classifier[4], model.classifier[5])]
        try:
            out = model.train(training)(**data)
        finally:
            for handle in handles:
                handle.remove()
        assert calls == [(nn.Dropout, training, (3, 6, 300)), (nn.Linear, training, (3, 6, 300))]
        assert torch.equal(rng, torch.get_rng_state()) is (not training)
        assert out.logits_ta.shape == (3, 6, 6)
        assert bool(out.auxiliary) is training
        assert all(not v[~out.mask].count_nonzero() for v in out.auxiliary.values())


@torch.no_grad()
def test_first_rows_and_scaled_second_diagonal():
    native = DeepIntegrated003(PRODUCT)
    model = make_model(enabled=True, native=native)
    assert len(model.graph_core.readouts) == 4
    torch.testing.assert_close(model.graph_core.state_dict(), native.graph_core.state_dict(), rtol=0, atol=0)
    for idx, (offset, size) in enumerate(((0, 75), (75, 75), (150, 150))):
        group = slice(offset, offset + size)
        first = model.classifier[0].blocks[idx]
        second = model.classifier[2].blocks[idx]
        assert torch.equal(first.weight, native.classifier[0].weight[group])
        assert torch.equal(first.bias, native.classifier[0].bias[group])
        scale = sqrt(300 / size)
        assert torch.equal(second.weight, native.classifier[2].weight[group, group] * scale)
        assert torch.equal(second.bias, native.classifier[2].bias[group] * scale)
    assert sum(p.numel() for p in model.classifier[2].parameters()) == 2 * 75**2 + 150**2 + 300


@torch.no_grad()
def test_same_core_independent_messages_and_branch_sum():
    model = make_model(enabled=True).eval()
    model.export_mechanism = True
    calls, messages = [], []
    handles = [model.graph_core.register_forward_hook(
        lambda core, args, result: calls.append((core, tuple(core.parameters()), args, result)))]
    for layer in model.graph_core.readouts:
        handles.append(layer.register_forward_pre_hook(lambda readout, args: messages.append(args[0])))
    try:
        out = model(**inputs())
    finally:
        for handle in handles:
            handle.remove()
    assert len(calls) == 3 and len(messages) == 12
    assert len({v.data_ptr() for v in messages}) == 12
    assert len({v.data_ptr() for states in out.branch_states for v in states}) == 15
    for core, parameters, args, states in calls:
        assert core is model.graph_core and parameters == tuple(model.graph_core.parameters())
        assert all(args[i] is calls[0][2][i] for i in (1, 2, 3))
        assert len(states) == 4
    text, av, joint = (args[0] for _, _, args, _ in calls)
    assert torch.equal(joint, torch.cat((*out.encoded_modalities.values(), out.interactions["q"]), -1))
    assert torch.equal(text[..., 160:320], joint[..., 160:320])
    assert torch.equal(av[..., :160], joint[..., :160])
    assert not text[..., :160].count_nonzero() and not text[..., 320:].count_nonzero()
    assert not av[..., 160:].count_nonzero()
    assert torch.equal(out.h_ta, torch.cat(out.branch_states[2], -1))
    c = out.readout_components
    assert c["contributions"].shape == (3, 6, 3, 6)
    torch.testing.assert_close(c["contributions"].sum(2) + c["bias"], out.logits_ta, rtol=2e-5, atol=2e-5)
    assert torch.equal(c["bias"][out.mask], model.classifier[5].bias.expand(10, 6))
    for i, (h, weight) in enumerate(zip(out.hidden.split((75, 75, 150), -1),
                                        model.classifier[5].weight.split((75, 75, 150), 1))):
        torch.testing.assert_close(F.linear(h, weight)[out.mask], c["contributions"][:, :, i][out.mask])


@torch.no_grad()
def test_no_cross_block_edges_or_hidden_projection_leakage():
    model = make_model(enabled=True).eval()
    data = inputs()
    original = model(**data)
    for name, unaffected in (("audio", 0), ("visual", 0), ("text", 1)):
        changed = deepcopy(data)
        changed[name + "_features"][original.mask] += 3
        result = model(**changed)
        torch.testing.assert_close(result.branch_states[unaffected], original.branch_states[unaffected],
                                   rtol=0, atol=0)
        assert torch.equal(result.hidden.split((75, 75, 150), -1)[unaffected],
                           original.hidden.split((75, 75, 150), -1)[unaffected])
        assert not torch.equal(result.branch_states[2][0], original.branch_states[2][0])
    model.interaction.weight.zero_()
    no_q = model(**data)
    assert torch.equal(no_q.hidden[..., :150], original.hidden[..., :150])
    assert not torch.equal(no_q.hidden[..., 150:], original.hidden[..., 150:])
    # Perturb every branch including J, then check the other two nonlinear outputs.
    for index in range(3):
        variant = deepcopy(model)
        variant.classifier[0].blocks[index].bias.add_(10)
        changed = variant(**data).hidden
        for i, (before, after) in enumerate(zip(no_q.hidden.split((75, 75, 150), -1),
                                                changed.split((75, 75, 150), -1))):
            assert torch.equal(before, after) is (i != index)


def test_main_loss_shared_gradient_is_sum_of_three_independent_graph_copies():
    model = make_model(enabled=True).eval()
    data = inputs()
    result = model(**data, collect_mechanism=True)
    objective(result).backward()
    expected = [p.grad.clone() for p in model.graph_core.parameters()]
    independent = [deepcopy(model.graph_core) for _ in range(3)]
    relations = model.relation_builder.build(data["speaker_ids_int"], result.mask)
    representations = []
    for core, states in zip(independent, result.branch_states):
        core.zero_grad(set_to_none=True)
        x = states[0].detach()
        layers = core(x, result.adjacency, relations, result.mask)
        representations.append(torch.cat((x, *layers), -1))
    labels = torch.arange(int(result.mask.sum())) % 6
    logits = model.classifier(tuple(representations))
    torch.testing.assert_close(logits[result.mask], result.logits_ta[result.mask])
    F.cross_entropy(logits[result.mask], labels).backward()
    for joint, per_branch in zip(expected, zip(*(core.parameters() for core in independent))):
        assert all(p.grad.norm() > 0 for p in per_branch)
        torch.testing.assert_close(sum(p.grad for p in per_branch), joint, rtol=1e-5, atol=1e-7)
