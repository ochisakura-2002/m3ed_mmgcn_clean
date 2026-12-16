"""CPU-only mathematical checks for A006-A, using fresh synthetic inputs."""

from copy import deepcopy
from inspect import signature

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.experimental.merc_a006_a.model import ARM, PARAMETERS, make_model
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
    assert tuple(sum(p.numel() for p in m.parameters()) for m in (model, deploy)) == PARAMETERS == (2848386, 2847222)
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
    for states in (out.layer_states,):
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


def test_signed_source_columns_seed_embedding_and_v1_gradient():
    native = DeepIntegrated003(PRODUCT)
    model = make_model(enabled=True, native=native)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10000601)
        for old, new in zip(native.graph_core.readouts, model.graph_core.readouts):
            block = new.weight.view(448, 2, 448)
            assert torch.equal(old.weight.view(384, 2, 384), block[:384, :, :384])
            assert not block[:384, :, 384:].count_nonzero()
            assert not block[384:, :, :384].count_nonzero()
            assert torch.equal(block[384:, :, 384:], nn.Linear(128, 64, bias=False).weight.view(64, 2, 64))
    first = model.classifier[0].weight.view(300, 5, 448)
    assert torch.equal(first[..., :384], native.classifier[0].weight.view(300, 5, 384))
    assert not first[..., 384:].count_nonzero()
    data = inputs()
    with torch.random.fork_rng(devices=[]):
        baseline = native(**data)
        objective(baseline).backward()
    result = model(**data)
    objective(result).backward()
    torch.testing.assert_close(result.logits_ta, baseline.logits_ta)
    torch.testing.assert_close(objective(result), objective(baseline))
    q = result.interactions["q"]
    assert q.min() < 0 < q.max()
    assert torch.equal(result.layer_states[0][..., 320:384], q)
    assert torch.equal(result.layer_states[0][..., 384:], q.abs())
    for wide, old in zip(result.layer_states, baseline.layer_states):
        torch.testing.assert_close(wide[..., :384], old)
    for name, p in model.named_parameters():
        grad = p.grad
        if name.startswith("graph_core."):
            block = grad.view(448, 2, 448)
            assert all(block[:384, side, 384:].norm() > 0 for side in (0, 1))
            assert not block[384:].count_nonzero()
            grad = block[:384, :, :384].reshape(384, 768)
        elif name == "classifier.0.weight":
            block = grad.view(300, 5, 448)
            assert all(block[:, i, 384:].norm() > 0 for i in range(5))
            grad = block[:, :, :384].reshape(300, 1920)
        torch.testing.assert_close(grad, dict(native.named_parameters())[name].grad, atol=1e-6, rtol=1e-4)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.classifier[0].weight.view(300, 5, 448)[:, :, 384:].fill_(.005)
    objective(model(**data)).backward()
    assert all(layer.weight.grad[384:].norm() > 0 for layer in model.graph_core.readouts)


def test_zero_subgradient_at_q_origin():
    model = make_model(enabled=True)
    output = model(**inputs(), active_modalities="AV")
    q = output.interactions["q"]
    assert not q.count_nonzero()
    q.retain_grad()
    output.layer_states[0][..., 384:].sum().backward()
    assert not q.grad.count_nonzero()


@pytest.mark.parametrize("switch", [True, False])
@torch.no_grad()
def test_cancelling_signed_prefix_retains_absolute_load_through_logits(switch):
    model = make_model(enabled=True).eval()
    # Build a real input projection with opposite first two factors and zero current factor.
    # Only the first depth can reach the final class. No hook alters any model input.
    for p in model.parameters():
        p.zero_()
    audio, text = model.encoders["A"], model.encoders["T"]
    audio.input.weight[0, 0] = 1
    audio.input.weight[1, 0] = -1
    audio.input_norm.weight.fill_(1)
    audio.output_norm.weight.fill_(1)
    audio.factor.weight[0, 0] = 1
    text.output_norm.bias[0] = 1
    text.factor.weight[0, 0] = 1
    model.interaction.weight[0, 0] = 1
    col = 384 + 448 * int(switch)
    model.graph_core.readouts[0].weight[384, col] = 1
    model.classifier[0].weight[0, 448 + 384] = 1
    model.classifier[2].weight[0, 0] = 1
    model.classifier[5].weight[0, 0] = 1
    data = inputs()
    data["speaker_ids_int"][0, :3] = torch.tensor([4, 4, 8 if switch else 4])
    data["audio_features"][0, :3, 0] = torch.tensor([1., -1., 0.])
    model.export_mechanism = True
    calls = []
    handle = model.graph_core.register_forward_hook(lambda *args: calls.append(1))
    try:
        with model.endpoint_cache():
            out = model(**data)
    finally:
        handle.remove()
    assert len(calls) == 1 and model._contractions is None
    assert not any(layer._forward_pre_hooks for layer in model.graph_core.readouts)
    q = out.interactions["q"][0, :3, 0]
    assert q[0] == -q[1] and q[0] > 0 and q[2] == 0
    components = out.readout_components
    # FP32 accumulation of x/3 and -x/3 can leave a fused multiply-add residual.
    assert components["signed_history_l1"][0, 2, 0, int(switch)] < 1e-6
    expected = 2 * q[0] / 3
    for actual in (out.logits_ta[0, 2, 0], components["abs_history"][0, 2, 0],
                   components["abs_history_l1"][0, 2, 0, int(switch)]):
        torch.testing.assert_close(actual, expected)
    assert components["abs_current"][0, 2, 0] == 0
    assert components["logits_without_abs"][0, 2, 0].abs() < 1e-6
    assert components["logits_without_abs_history"][0, 2, 0].abs() < 1e-6


@torch.no_grad()
def test_absolute_current_and_history_reconstruction_all_depths():
    model = make_model(enabled=True).eval()
    for layer in model.graph_core.readouts:
        layer.weight.normal_(0, .02)
    model.classifier[0].weight.normal_(0, .02)
    data = inputs()
    model.export_mechanism = True
    out = model(**data)
    model.export_mechanism = False
    parts = out.readout_components
    # Counterfactual algebra checked against exact synthetic projections, never deployed.
    no_abs = deepcopy(model)
    # All 448 R output rows can carry non-absolute signals once weights have changed.
    no_abs.classifier[0].weight[:, 384:448] = 0
    for layer in no_abs.graph_core.readouts:
        layer.weight.view(448, 2, 448)[:, :, 384:] = 0
    expected = no_abs(**data)
    torch.testing.assert_close(parts["logits_without_abs"], expected.logits_ta)
    first = no_abs.classifier[0](expected.h_ta)
    recovered = parts["a"] - (parts["abs_current"] + parts["abs_history"])
    torch.testing.assert_close(recovered[out.mask], first[out.mask])
    assert not parts["abs_history"][:, 0].count_nonzero()
    assert parts["abs_history"][:, 1:].norm() > 0
