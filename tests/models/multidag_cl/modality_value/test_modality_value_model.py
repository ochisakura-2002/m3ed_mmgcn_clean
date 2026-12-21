"""Synthetic checks of source gating, deletion references and gradient isolation."""

import json

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import BLOCKS, SQRT2
from scripts.runtime.multidag_cl_modality_value import model as value
from scripts.runtime.multidag_cl_modality_value.spec import ARMS, EXTRA, VALUE_ARMS
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source


def _model(mode, meld):
    return value.meld_model(mode) if meld else value.candidate(2026, mode)


def _inputs(meld):
    if meld:
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(142, "cpu")))
    data = _synthetic_inputs(142, "cpu")
    visible = data["attention_mask"][..., None].expand(-1, -1, 3).clone()
    visible[0, 1, 0] = visible[0, 2, 1] = visible[1, 0, 2] = False
    return dict(data, availability=visible)


def _forward(model, data):
    if "mask" in data:
        out = model(**data, return_current=True)
        return out["logits"], out, (out["text_logits"], out["av_logits"])
    out = model(**data, collect_mechanism=not model.training)
    details = {"current": out.layer_states[0], **out.interactions}
    return out.logits_ta, details, tuple(out.auxiliary.values())


def _predict(model, data):
    out = model(**data)
    return out["logits"] if "mask" in data else out.logits_ta


@torch.no_grad()
def _open(model):
    generator = torch.Generator().manual_seed(881)
    for net in model.value.values():
        net[-1].weight.normal_(std=0.2, generator=generator)
        net[-1].bias.normal_(std=0.1, generator=generator)


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_probe_counts_initialization_controls_and_rng():
    state = torch.get_rng_state()
    assert value.MODES == tuple(ARMS) == ("speaker", "prototype", "margin", "gate", "utility", "full")
    assert value.SUPERVISED == VALUE_ARMS
    for name, original in (("speaker", "speaker"), ("prototype", "mass")):
        iemo, meld = _model(name, False), _model(name, True)
        assert type(iemo) is source.Candidate and type(meld) is source.MeldModel
        assert iemo.mode == meld.mode == original
    report = json.loads(json.dumps(value.probe(2026, "cpu")))
    assert report["status"] == "PASS" and report["synthetic_only"]
    for dataset, train, deploy in (("iemocap", 2326402, 2325238), ("meld", 2135985, 2134627)):
        assert report[dataset] == {
            "modes": list(ARMS),
            "training_parameters": {mode: train + EXTRA[mode] for mode in ARMS},
            "deployment_parameters": {mode: deploy + EXTRA[mode] for mode in ARMS},
        }
    nets = _model("gate", False).value
    _exact(nets.state_dict(), _model("full", True).value.state_dict())
    assert sum(p.numel() for p in nets.parameters()) == 12418
    assert not torch.equal(nets["A"][0].weight, nets["V"][0].weight)
    for net in nets.values():
        assert net[0].weight.shape == (32, 192) and net[-1].weight.shape == (1, 32)
        assert isinstance(net[1], torch.nn.GELU)
        assert not net[-1].weight.count_nonzero() and not net[-1].bias.count_nonzero()
    _exact(torch.get_rng_state(), state)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_initial_training_is_paired_including_dropout_auxiliary_and_graph_calls(meld):
    data = _inputs(meld)
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        logits, baseline, aux = _forward(_model("prototype", meld), data)
        after = torch.get_rng_state()
        for mode in value.STRUCTURES:
            torch.set_rng_state(state)
            model = _model(mode, meld)
            dropped, calls = [], []
            model.classifier[4].register_forward_hook(lambda m, args, out: dropped.append(out))
            model.graph_core.register_forward_pre_hook(lambda m, args: calls.append(args[0]))
            actual, details, auxiliary = _forward(model, data)
            _exact(torch.get_rng_state(), after)
            _exact(actual, logits)
            _exact(auxiliary, aux)
            _exact(details["current"], baseline["current"])
            assert len(dropped) == 1
            assert len(calls) == 1 + int(mode in value.SUPERVISED)
            assert ("reference" in details) == (mode in value.SUPERVISED)
            assert ("scores" in details) == (mode in value.GATED)
            if mode in value.GATED:
                assert not details["scores"].count_nonzero()


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", ["utility", "full"])
def test_reference_matches_actual_single_utterance_deletions_without_dropout(meld, mode):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    baseline, model = _model("prototype", meld).eval(), _model(mode, meld).train()
    _open(model)
    with torch.no_grad():
        # The reference must track the live model, including its classifier.
        model.classifier[5].bias.add_(0.23)
        model.graph_core.readouts[-1].weight.mul_(1.3)
        for key, p in baseline.named_parameters():
            p.copy_(model.get_parameter(key))
    logits, details, _ = _forward(model, data)
    reference = details["reference"]
    assert reference.shape == (*mask.shape, 3, 7 if meld else 6)
    assert not reference.requires_grad and reference.count_nonzero()
    assert not reference[~mask].count_nonzero() and torch.isfinite(reference).all()
    assert not torch.allclose(logits, reference[..., 0, :])
    with torch.no_grad():
        _exact(reference, _forward(model, data)[1]["reference"])
        torch.testing.assert_close(reference[..., 0, :], _predict(baseline, data), rtol=2e-5, atol=2e-6)
        # Explicit oracle only in the test. Every other row, including history, is unchanged.
        for i, field in enumerate(("audio", "visual")):
            for t in range(mask.size(1)):
                removed = {k: x.clone() for k, x in data.items()}
                if meld:
                    removed[field][:, t].zero_()
                else:
                    removed["availability"][:, t, i] = False
                expected = _predict(baseline, removed)[:, t]
                torch.testing.assert_close(reference[:, t, i + 1], expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_nonzero_gains_on_private_and_product_blocks_before_graph(meld):
    data = _inputs(meld)
    model = _model("full", meld).eval()
    _open(model)
    mask = data["mask" if meld else "attention_mask"]
    visible = (torch.stack((data["audio"].ne(0).any(-1), data["visual"].ne(0).any(-1), mask), -1)
               if meld else data["availability"])
    support = visible[..., :2] & visible[..., 2:]
    nodes = []
    model.graph_core.register_forward_pre_hook(lambda m, args: nodes.append(args))
    logits, details, aux = _forward(model, data)
    baseline_logits, baseline, baseline_aux = _forward(_model("prototype", meld).eval(), data)
    _exact(details["current"], baseline["current"])
    _exact(aux, baseline_aux)
    assert not torch.allclose(logits, baseline_logits)
    _exact(details["support"], support)
    assert not details["scores"][~support].count_nonzero()
    parts, factors = {}, {}
    for i, (m, name) in enumerate(zip(BLOCKS, ("audio", "visual", "text"))):
        key = name if meld else name + "_features"
        parts[m], factors[m] = model.encoders[m](data[key], visible[..., i])
    scaled = []
    for i, m in enumerate(("A", "V")):
        product = factors["T"] * factors[m]
        x = torch.cat((factors["T"], factors[m], product), dim=-1)
        score = model.value[m](x).tanh() * support[..., i:i + 1]
        _exact(score.squeeze(-1), details["scores"][..., i])
        gain = 1 + 0.5 * score
        parts[m] *= gain
        scaled.append(product * gain)
    q = model.interaction(torch.cat(scaled, dim=-1)) / SQRT2
    expected = torch.cat((parts["A"], parts["V"], parts["T"], q), dim=-1)
    _exact(nodes[0][0], details["current"])
    _exact(nodes[1][0], expected)
    layers = model.graph_core(expected, *nodes[1][1:])
    _exact(logits, model.classifier(torch.cat((expected, *layers), dim=-1)) * mask[..., None])
    if not meld:
        output = model(**data, collect_mechanism=True)
        _exact(output.encoded_modalities, parts)
        for index, layer in enumerate(layers, 1):
            components = output.readout_components
            torch.testing.assert_close(components[f"track_p_depth_{index}"] + components[f"track_q_depth_{index}"],
                                       layer, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", ["gate", "utility", "full"])
def test_gradient_paths_and_invalid_scores(meld, mode):
    model = _model(mode, meld).train()
    _open(model)
    logits, details, aux = _forward(model, _inputs(meld))
    new = tuple(model.value.parameters())
    backbone = tuple(p for name, p in model.named_parameters() if not name.startswith("value."))
    independent = sum(x.square().sum() for x in (details["current"], *aux))
    gradients = torch.autograd.grad(independent, new, retain_graph=True, allow_unused=True)
    assert all(g is None for g in gradients)
    grads = torch.autograd.grad(logits.square().sum(), new, retain_graph=True, allow_unused=True)
    if mode == "gate":
        assert all(torch.isfinite(g).all() and g.count_nonzero() for g in grads)
    else:
        assert all(g is None for g in grads)
    invalid = details["scores"][~details["support"]]
    assert len(invalid) and not invalid.count_nonzero()
    assert all(not g.count_nonzero() for g in torch.autograd.grad(invalid.sum(), new, retain_graph=True))
    explicit = details["scores"][details["support"]].square().sum()
    grads = torch.autograd.grad(explicit, (*new, *backbone), allow_unused=True)
    assert all(torch.isfinite(g).all() and g.count_nonzero() for g in grads[:len(new)])
    if mode in value.SUPERVISED:
        assert all(g is None for g in grads[len(new):])
    else:
        assert any(g is not None and g.count_nonzero() for g in grads[len(new):])


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_causality_label_free_inference_and_deployment(meld):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    model = _model("full", meld).eval()
    _open(model)
    logits, details, _ = _forward(model, data)
    altered = {k: v.clone() for k, v in data.items()}
    for name in ("text", "audio", "visual"):
        altered[name if meld else name + "_features"][0, 3:].neg_()
    altered["speakers" if meld else "speaker_ids_int"][0, 3:] = 4
    changed, changed_details, _ = _forward(model, altered)
    for x, y in [(logits, changed)] + [(details[k], changed_details[k])
                                       for k in ("current", "support", "scores", "reference")]:
        _exact(x[:, :3], y[:, :3])
        _exact(x[1:], y[1:])
    for network in (model, model.deployment()):
        calls = []
        network.graph_core.register_forward_pre_hook(lambda m, args: calls.append(args[0]))
        _exact(logits, _predict(network, data))
        assert len(calls) == 1
        with pytest.raises(TypeError, match="labels"):
            network(**data, labels=mask.long())
        result = network(**data)
        if meld:
            assert set(result) == ({"logits"} if network.deploy else {"logits", "text_logits", "av_logits"})
        else:
            assert "reference" not in result.interactions and not result.auxiliary
        if network.deploy:
            assert not hasattr(network, "auxiliary_heads")
            assert sum(p.numel() for p in network.value.parameters()) == 12418


@torch.no_grad()
def test_absent_modalities_checkpoint_identity_and_validation():
    model = _model("full", False).eval()
    _open(model)
    data = _inputs(False)
    altered = {k: v.clone() for k, v in data.items()}
    for i, field in enumerate(("audio_features", "visual_features", "text_features")):
        missing = ~data["availability"][..., i] & data["attention_mask"]
        altered[field][missing] = 300
    _exact(_predict(model, data), _predict(model, altered))
    for active in ("T", "A", "V", "AV"):
        out = model(**data, active_modalities=active)
        assert not out.interactions["support"].any() and not out.interactions["scores"].count_nonzero()
        _exact(out.layer_states[0], out.interactions["current"])
    for wrong in (_model("utility", False), model.deployment(), value.candidate(42, "full")):
        with pytest.raises(ValueError, match="identity"):
            wrong.load_state_dict(model.state_dict())
    data["speaker_ids_int"][0, 1] = 99
    with pytest.raises(ValueError, match="two speaker"):
        model(**data)
    meld = _model("full", True).eval()
    data = _inputs(True)
    data["audio"].zero_()
    data["visual"].zero_()
    logits, details, _ = _forward(meld, data)
    assert torch.isfinite(logits).all() and not details["support"].any()
    assert not details["scores"].count_nonzero()
    data["audio"][-1, -1, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        meld(**data)
    for is_meld in (False, True):
        with pytest.raises(ValueError, match="mode"):
            _model("other", is_meld)
