"""Synthetic checks of paired backbones and causal, nonrecursive role corrections."""

import json

import pytest
import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_role_decoder import model as role
from scripts.runtime.multidag_cl_role_decoder.spec import ARMS, DECODERS, parameter_counts
from scripts.runtime.multidag_cl_source_mass import model as source


def _model(mode, meld):
    return role.meld_model(mode) if meld else role.candidate(2026, mode)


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
    return out.logits_ta, {"current": out.layer_states[0], **out.interactions}, tuple(out.auxiliary.values())


def _predict(model, data):
    out = model(**data)
    return out["logits"] if "mask" in data else out.logits_ta


@torch.no_grad()
def _activate(model):
    model.decoder.weight.normal_(std=0.55, generator=torch.Generator().manual_seed(143))


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_probe_and_controls_are_paired_and_rng_neutral():
    state = torch.get_rng_state()
    assert role.MODES == tuple(ARMS) == ("speaker", "prototype", "overlap", "static", "inertia", "relational", "full")
    assert role.DECODERS == DECODERS == tuple(ARMS[3:])
    for name, original in (("speaker", "speaker"), ("prototype", "mass")):
        iemo, meld = _model(name, False), _model(name, True)
        assert type(iemo) is source.Candidate and type(meld) is source.MeldModel
        assert iemo.mode == meld.mode == original
    report = json.loads(json.dumps(role.probe(2026, "cpu")))
    assert report["status"] == "PASS" and report["synthetic_only"]
    for dataset in ("iemocap", "meld"):
        counts = {mode: parameter_counts(mode, dataset == "meld") for mode in ARMS}
        assert report[dataset] == {
            "modes": list(ARMS),
            "training_parameters": {mode: pair[0] for mode, pair in counts.items()},
            "deployment_parameters": {mode: pair[1] for mode, pair in counts.items()},
        }
    _exact(torch.get_rng_state(), state)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_initial_train_matches_original_with_one_graph_and_dropout(meld):
    data = _inputs(meld)
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        logits, baseline, aux = _forward(_model("prototype", meld), data)
        after = torch.get_rng_state()
        for mode in role.STRUCTURES:
            torch.set_rng_state(state)
            model = _model(mode, meld)
            dropped, nodes = [], []
            model.classifier[4].register_forward_hook(lambda m, args, out: dropped.append(out))
            model.graph_core.register_forward_pre_hook(lambda m, args: nodes.append(args[0]))
            actual, details, auxiliary = _forward(model, data)
            _exact(torch.get_rng_state(), after)
            _exact(actual, logits)
            _exact(auxiliary, aux)
            assert len(dropped) == len(nodes) == 1
            _exact(nodes[0], baseline["current"])
            _exact(details["current"], baseline["current"])
            assert ("role_terms" in details) == (mode in DECODERS)
            if mode in DECODERS:
                _exact(details["base_logits"], logits)
                assert not details["role_terms"].count_nonzero() and not details["correction"].count_nonzero()


def _manual(mode, current, clean, speakers, mask, weight):
    # Independent scalar loop, always looking up the original clean probabilities.
    batch, time, k = clean.shape
    terms = clean.new_zeros(batch, time, 2, k)
    blocks = current.split((96, 64, 160, 64), dim=-1)
    for b in range(batch):
        for t in range(int(mask[b].sum())):
            for r in range(1 if mode == "inertia" else 2):
                for j in range(t - 1, -1, -1):
                    if int(speakers[b, t] != speakers[b, j]) == r:
                        break
                else:
                    continue
                q = clean[b, j].softmax(0) - 1 / k
                terms[b, t, r] = q @ weight[r, 0]
                if mode != "static":
                    for a, block in enumerate(blocks, 1):
                        x, y = block[b, t], block[b, j]
                        if x.norm() and y.norm():
                            terms[b, t, r] += (x @ y) / (x.norm() * y.norm()) * (q @ weight[r, a])
    return terms


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", DECODERS)
@torch.no_grad()
def test_hand_calculation_uses_live_clean_logits_without_recursion(meld, mode):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    speakers = data["speakers" if meld else "speaker_ids_int"]
    model = _model(mode, meld).train()
    _activate(model)
    model.classifier[5].bias[1].add_(0.32)
    model.graph_core.readouts[-1].weight.mul_(1.3)
    reference = _model("prototype", meld).eval()
    for name, p in reference.named_parameters():
        p.copy_(model.get_parameter(name))
    clean, baseline, aux = _forward(reference, data)
    logits, details, auxiliary = _forward(model, data)
    _exact(aux, auxiliary)
    _exact(details["current"], baseline["current"])
    expected = _manual(mode, baseline["current"], clean, speakers, mask, model.decoder.weight)
    assert expected.count_nonzero() and not expected[:, 0].count_nonzero()
    torch.testing.assert_close(details["role_terms"], expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(details["correction"], (4 * expected.sum(2)).tanh(), rtol=1e-5, atol=1e-6)
    _exact(logits, details["base_logits"] + details["correction"])
    assert not torch.equal(details["base_logits"], clean)
    for v in (logits, details["role_terms"], details["correction"], details["base_logits"]):
        assert torch.isfinite(v).all() and not v[~mask].count_nonzero()
    _, again, _ = _forward(model, data)
    _exact(details["role_terms"], again["role_terms"])
    assert not torch.equal(details["base_logits"], again["base_logits"])


@torch.no_grad()
def test_signed_cosines_zero_block_and_uniform_posterior():
    decoder = role.RoleDecoder("full", 2)
    decoder.weight[0, :, 0, 0] = torch.tensor([1, 2, 4, 8, 16])
    decoder.weight[0, :, 1, 1] = torch.tensor([3, 5, 7, 11, 13])
    decoder.weight[1, 0, 0, 1] = -3
    current = torch.zeros(1, 3, 384)
    current[0, 0, [0, 96, 160, 320]] = torch.tensor([2., 0., 3., -1.])
    current[0, 2, [0, 96, 160, 320]] = torch.tensor([-3., 4., 7., 2.])
    speakers = torch.tensor([[2, 7, 2]])
    clean = torch.tensor([[[3., 1.], [1., 1.], [1., 3.]]]).log()
    terms = decoder(current, clean, speakers, speakers >= 0)
    # At t=2, self features [1,-1,0,1,-1] multiply [.25,-.25].
    # The most recent other at t=1 has a uniform posterior and contributes zero.
    expected = torch.zeros_like(terms)
    expected[0, 1, 1, 1] = -0.75
    expected[0, 2, 0] = torch.tensor([-2.25, 1.])
    torch.testing.assert_close(terms, expected)


@pytest.mark.parametrize("mode", DECODERS)
def test_gradient_paths_disabled_features_empty_history_and_causal_direction(mode):
    model = _model(mode, True)
    _activate(model)
    rng = torch.Generator().manual_seed(301)
    current = torch.randn(1, 5, 384, generator=rng, requires_grad=True)
    clean = torch.randn(1, 5, 7, generator=rng, requires_grad=True)
    speakers = torch.tensor([[1, 2, 3, 1, -1]])
    terms = model.decoder(current, clean, speakers, speakers >= 0)
    w = model.decoder.weight
    assert not terms[0, [0, 4]].count_nonzero() and not terms[0, :3, 0].count_nonzero()
    empty = terms[0, [0, 4]].sum() + terms[0, :3, 0].sum()
    assert not torch.autograd.grad(empty, w, retain_graph=True)[0].count_nonzero()
    dg, dx, dw = torch.autograd.grad(terms[0, 3].square().sum(), (clean, current, w), allow_unused=True)
    assert dg is None and torch.isfinite(dw).all()
    active = torch.ones(2, 5, dtype=torch.bool)
    if mode == "static":
        active[:, 1:] = False
        assert dx is None
    else:
        # At t=3 the nearest self is 0, nearest other is 2. Speaker 2 at 1 is superseded.
        assert torch.isfinite(dx).all()
        for block in dx.split((96, 64, 160, 64), dim=-1):
            assert block[0].ne(0).any(-1).tolist() == [True, False, mode != "inertia", True, False]
    if mode == "inertia":
        active[1] = False
        assert not terms[:, :, 1].count_nonzero()
    _exact(dw.ne(0).any(-1).any(-1), active)


@pytest.mark.parametrize("meld", [False, True])
def test_training_updates_zero_decoder_without_classifier_gradient_from_correction(meld):
    model = _model("full", meld).train()
    data = _inputs(meld)
    logits, details, _ = _forward(model, data)
    parameters = [*model.classifier.parameters(), *model.graph_core.parameters()]
    gradients = torch.autograd.grad(details["correction"].sum(), parameters, allow_unused=True, retain_graph=True)
    assert all(g is None for g in gradients)
    mask = data["mask" if meld else "attention_mask"]
    loss = F.cross_entropy(logits[mask], torch.arange(int(mask.sum())) % logits.size(-1))
    loss.backward()
    grad = model.decoder.weight.grad
    assert torch.isfinite(grad).all() and grad.count_nonzero()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        model.decoder.weight.add_(grad, alpha=-0.1)
    restored = _model("full", meld).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    _exact(_predict(restored, data), _predict(model.eval().deployment(), data))


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_future_dialogue_isolation_truncation_and_label_free_deployment(meld):
    data = _inputs(meld)
    ids = "speakers" if meld else "speaker_ids_int"
    model = _model("full", meld).eval()
    _activate(model)
    logits, details, _ = _forward(model, data)
    altered = {k: v.clone() for k, v in data.items()}
    for name in ("text", "audio", "visual"):
        altered[name if meld else name + "_features"][0, 3:].neg_()
    altered[ids][0, 3:] = 4
    changed, changed_details, _ = _forward(model, altered)
    for k in ("current", "base_logits", "correction", "role_terms"):
        _exact(details[k][:, :3], changed_details[k][:, :3])
        _exact(details[k][1:], changed_details[k][1:])
    _exact(logits[:, :3], changed[:, :3])
    _exact(logits[1:], changed[1:])
    short = {k: v[:, :3] if k != "lengths" else v.clamp_max(3) for k, v in data.items()}
    torch.testing.assert_close(_predict(model, short), logits[:, :3], rtol=2e-5, atol=2e-6)
    deployed = model.deployment()
    assert not hasattr(deployed, "auxiliary_heads")
    _exact(_predict(deployed, data), logits)
    with pytest.raises(TypeError, match="labels"):
        deployed(**data, labels=data[ids])
    if meld:
        assert set(deployed(**data)) == {"logits"}
        _exact(deployed(**data, return_current=True)["role_terms"], details["role_terms"])
    else:
        out = model(**data, collect_mechanism=True)
        assert all(x.is_floating_point() for x in out.interactions.values())
        _exact(out.interactions["current"], out.layer_states[0])
        _exact(deployed(**data).interactions, out.interactions)


@torch.no_grad()
def test_missing_modalities_checkpoint_identity_and_input_validation():
    model = _model("full", False).eval()
    _activate(model)
    data = _inputs(False)
    altered = {k: v.clone() for k, v in data.items()}
    for i, field in enumerate(("audio_features", "visual_features", "text_features")):
        missing = ~data["availability"][..., i] & data["attention_mask"]
        altered[field][missing] = 300
    _exact(_predict(model, data), _predict(model, altered))
    for active in ("T", "A", "V", "AV"):
        out = model(**data, active_modalities=active)
        assert torch.isfinite(out.logits_ta).all() and not out.interactions["q"].count_nonzero()
    for wrong in (_model("relational", False), model.deployment(), role.candidate(42, "full")):
        with pytest.raises(ValueError, match="identity"):
            wrong.load_state_dict(model.state_dict())
    data["speaker_ids_int"][0, 1] = 99
    with pytest.raises(ValueError, match="two speaker"):
        model(**data)
    meld = _model("full", True).eval()
    data = _inputs(True)
    data["audio"].zero_()
    data["visual"].zero_()
    meld.decoder.weight[:, [1, 2, 4], 0, 0] = 1.0
    assert not meld(**data, return_current=True)["correction"].count_nonzero()
    data["audio"][-1, -1, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        meld(**data)
    for is_meld in (False, True):
        with pytest.raises(ValueError, match="mode"):
            _model("unknown", is_meld)
