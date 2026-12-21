"""CPU-only checks for same-speaker changes, decoding and evaluation weights."""

from io import BytesIO

import pytest
import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_role_decoder import model as role
from scripts.runtime.multidag_cl_source_mass import model as source
from scripts.runtime.multidag_cl_speaker_change import model as change
from scripts.runtime.multidag_cl_speaker_change.spec import parameter_counts


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_batches():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(142)
            yield
    finally:
        torch.set_num_threads(threads)


def _model(mode, meld, module=change):
    return module.meld_model(mode, seed=2026) if meld else module.candidate(2026, mode)


def _inputs(meld):
    if meld:
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(142, "cpu")))
    data = _synthetic_inputs(142, "cpu")
    visible = data["attention_mask"][..., None].expand(-1, -1, 3).clone()
    visible[0, 1, 0] = visible[0, 2, 1] = visible[1, 0, 2] = False
    return dict(data, availability=visible)


def _forward(model, data, **kwargs):
    if "mask" in data:
        out = model(**data, return_current=True, **kwargs)
        return out["logits"], out, tuple(out[k] for k in ("text_logits", "av_logits") if k in out)
    out = model(**data, **kwargs)
    return out.logits_ta, {"current": out.layer_states[0], **out.interactions}, tuple(out.auxiliary.values())


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_signed_deltas_require_both_endpoints_and_never_skip_a_missing_turn():
    module = change.SpeakerChange()
    ids = torch.tensor([[2, 7, 2, 2, 7, 2, 2, -1, -1]])
    visible = torch.ones(1, 9, 3, dtype=torch.bool)
    visible[0, 3, 0] = visible[0, 1, 1] = visible[0, 5, 2] = False
    # Keep nonzero values even where unavailable so masking is tested independently.
    values = {"T": [1, -2, -1, 2, 3, 10, -2, 1, 2],
              "A": [2, 4, 1, 8, -1, -3, 1, 1, 2],
              "V": [-2, 10, 1, -1, 5, -4, -3, 1, 2]}
    factors = {}
    for name, row in values.items():
        x = torch.zeros(1, 9, 64)
        x[0, :, 0] = torch.tensor(row)
        factors[name] = x.requires_grad_()
    with torch.no_grad():
        module.weight[:5, ::64] = torch.eye(5) / 8
    shift = module(factors, ids, visible, ids >= 0)
    expected = torch.zeros_like(shift)
    # [delta T, delta A, delta V, current T * delta A, current T * delta V]
    expected[0, 2:7, :5] = torch.tensor([
        [-2, -1, 3, 1, -3],
        [3, 0, -2, 0, -4],
        [5, -5, 0, -15, 0],
        [0, 0, -3, 0, 0],
        [0, 4, 1, -8, -2],
    ])
    _exact(shift, (expected / 8).tanh())
    shift[0, 5].sum().backward()
    assert not factors["A"].grad.count_nonzero() and not factors["T"].grad.count_nonzero()
    dv = factors["V"].grad
    assert dv.nonzero().tolist() == [[0, 3, 0], [0, 5, 0]]
    assert dv[0, 5, 0] == -dv[0, 3, 0] > 0


def test_probe_reports_paired_modes_and_deployment_costs():
    state = torch.get_rng_state()
    assert change.MODES == ("speaker", "prototype", "inertia", "plain", "change", "average", "stable", "joint", "full")
    assert change.DECODERS == ("inertia", "plain", "stable", "joint", "full")
    assert change.CHANGES == ("change", "joint", "full")
    assert change.AVERAGES == ("average", "stable", "full")
    report = change.probe(2026, "cpu")
    assert report["status"] == "PASS" and report["synthetic_only"]
    for dataset in ("iemocap", "meld"):
        counts = {mode: parameter_counts(mode, dataset == "meld") for mode in change.MODES}
        assert report[dataset] == {
            "modes": list(change.MODES),
            "training_parameters": {mode: pair[0] for mode, pair in counts.items()},
            "deployment_parameters": {mode: pair[1] for mode, pair in counts.items()},
        }
    _exact(torch.get_rng_state(), state)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_zero_initialization_matches_mass_with_one_graph_and_one_dropout(meld):
    data = _inputs(meld)
    state = torch.get_rng_state()
    original = source.MeldModel("mass", seed=2026) if meld else source.Candidate(2026, "mass")
    logits, baseline, auxiliary = _forward(original.train(), data)
    after = torch.get_rng_state()
    for mode in change.STRUCTURES:
        torch.set_rng_state(state)
        model = _model(mode, meld).train()
        assert model.averaging == (mode in change.AVERAGES)
        if mode in change.CHANGES:
            assert tuple(model.change.weight.shape) == (64, 320)
            assert model.change.weight.requires_grad and not model.change.weight.count_nonzero()
        dropped, nodes = [], []
        model.classifier[4].register_forward_hook(lambda m, args, out: dropped.append(out))
        model.graph_core.register_forward_pre_hook(lambda m, args: nodes.append(args[0]))
        actual, details, aux = _forward(model, data)
        _exact(torch.get_rng_state(), after)
        assert len(nodes) == len(dropped) == 1
        _exact(nodes[0], baseline["current"])
        _exact(details["current"], nodes[0])
        _exact(aux, auxiliary)
        _exact(actual, logits)
        assert ("role_terms" in details) == (mode in change.DECODERS)


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_active_inertia_matches_role_decoder_and_change_only_updates_interaction(meld):
    data = _inputs(meld)
    reference = _model("inertia", meld, role).eval()
    reference.decoder.weight.normal_(std=.3)
    expected, baseline, _ = _forward(reference, data)
    assert baseline["correction"].count_nonzero()
    for mode in change.DECODERS:
        model = _model(mode, meld).eval()
        model.decoder.weight.copy_(reference.decoder.weight)
        if model.change is not None:
            model.change.weight.normal_(std=.02)
        logits, details, _ = _forward(model, data, without_change=True)
        _exact(logits, expected)
        _exact(details["role_terms"], baseline["role_terms"])
        assert not details["role_terms"][:, :, 1].count_nonzero()
        if model.change is None:
            continue
        shifts, nodes = [], []
        model.change.register_forward_hook(lambda m, args, out: shifts.append(out))
        model.graph_core.register_forward_pre_hook(lambda m, args: nodes.append(args[0]))
        active, details, _ = _forward(model, data)
        assert len(shifts) == len(nodes) == 1 and shifts[0].count_nonzero()
        assert not torch.equal(active, expected)
        _exact(nodes[0], details["current"])
        _exact(nodes[0][..., :-64], baseline["current"][..., :-64])
        _exact(nodes[0][..., -64:], baseline["current"][..., -64:] + shifts[0])
        assert not details["role_terms"][:, :, 1].count_nonzero()
        # At t the last same-speaker turn j can be separated by other participants.
        t, j = (4, 2) if meld else (3, 2)
        q = details["base_logits"][0, j].softmax(0) - 1 / active.size(-1)
        w = model.decoder.weight[0]
        term = q @ w[0]
        for i, block in enumerate(nodes[0][0].split((96, 64, 160, 64), -1), 1):
            term += F.cosine_similarity(block[t], block[j], dim=0) * (q @ w[i])
        torch.testing.assert_close(details["role_terms"][0, t, 0], term)
        torch.testing.assert_close(active[0, t], details["base_logits"][0, t] + (4 * term).tanh())


@pytest.mark.parametrize("meld", [False, True])
def test_zero_weights_receive_training_gradients_from_primary_loss(meld):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    model = _model("full", meld).train()
    logits, details, _ = _forward(model, data)
    grads = torch.autograd.grad(details["correction"].sum(), tuple(model.classifier.parameters()),
                                allow_unused=True, retain_graph=True)
    assert all(g is None for g in grads)
    F.cross_entropy(logits[mask], torch.arange(int(mask.sum())) % logits.size(-1)).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(g.count_nonzero() for g in model.change.weight.grad.split(64, dim=1))
    same, other = model.decoder.weight.grad
    assert same.count_nonzero() and not other.count_nonzero()
    assert not model.average_steps.item()
    assert all(not v.requires_grad and v.grad is None for v in model.buffers())


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_changed_future_other_dialogues_and_truncated_context(meld):
    data = _inputs(meld)
    ids = "speakers" if meld else "speaker_ids_int"
    mask = data["mask" if meld else "attention_mask"]
    model = _model("full", meld).eval()
    model.change.weight.normal_(std=.02)
    model.decoder.weight.normal_(std=.3)
    model.update_average(0, 4)
    logits, details, _ = _forward(model, data)
    altered = {k: v.clone() for k, v in data.items()}
    for name in ("text", "audio", "visual"):
        altered[name if meld else name + "_features"][0, 3:].neg_()
    altered[ids][0, 3:] = 4
    changed, changed_details, _ = _forward(model, altered)
    _exact(logits[:, :3], changed[:, :3])
    _exact(logits[1:], changed[1:])
    for key in ("current", "base_logits", "correction", "role_terms"):
        _exact(details[key][:, :3], changed_details[key][:, :3])
        _exact(details[key][1:], changed_details[key][1:])
        assert not details[key][~mask].count_nonzero()
    short = {k: v[:, :3] if k != "lengths" else v.clamp_max(3) for k, v in data.items()}
    torch.testing.assert_close(_forward(model, short)[0], logits[:, :3], rtol=2e-5, atol=2e-6)
    # Cutting off the earlier turns must also remove both kinds of same-speaker history.
    tail = {k: v[:1, -2:] if k != "lengths" else v[:1].clamp_max(2) for k, v in data.items()}
    tail_logits, tail_details, _ = _forward(model, tail)
    assert not tail_details["correction"].count_nonzero()
    _exact(tail_logits, _forward(model, tail, without_change=True)[0])
    if not meld:
        altered = {k: v.clone() for k, v in data.items()}
        for i, key in enumerate(("audio_features", "visual_features", "text_features")):
            altered[key][mask & ~data["availability"][..., i]] = 1000
        _exact(logits, _forward(model, altered)[0])


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_ema_closed_form_resume_online_isolation_and_export(meld):
    data = _inputs(meld)
    model = _model("full", meld)
    rng = torch.Generator().manual_seed(311)

    def perturb():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=rng), alpha=.002)
        return {name: p.clone() for name, p in model.named_parameters()}

    first = perturb()
    # Before the first completed update evaluation must ignore construction-time buffers.
    _exact(_forward(model.eval(), data)[0], _forward(model.deployment(), data)[0])
    with pytest.raises(ValueError, match="schedule"):
        model.update_average(0, 0)
    model.update_average(0, 4)
    _exact(model._weights(), first)
    second = perturb()
    model.update_average(1, 4)
    stream = BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    model = _model("full", meld)
    model.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    assert model.average_steps.item() == 2
    _exact(dict(model.named_parameters()), second)
    with pytest.raises(ValueError, match="schedule"):
        model.update_average(1, 4)
    third = perturb()
    model.update_average(2, 4)
    # Four steps/epoch and a half-epoch half-life imply two-step retention of 1/2.
    a = 0.5 ** 0.5
    expected = {k: .5 * first[k] + (a - .5) * second[k] + (1 - a) * third[k] for k in first}
    torch.testing.assert_close(model._weights(), expected, rtol=1e-6, atol=1e-7)
    online = dict(model.named_parameters())
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    reference = _model("joint", meld)
    for name, p in reference.named_parameters():
        p.copy_(expected[name])
    averaged = _forward(model.eval(), data)
    torch.testing.assert_close(averaged[0], _forward(reference.eval(), data)[0], rtol=2e-5, atol=2e-6)
    for name, p in reference.named_parameters():
        p.copy_(third[name])
    assert not torch.equal(averaged[0], _forward(reference, data)[0])
    state = torch.get_rng_state()
    train = _forward(model.train(), data)
    torch.set_rng_state(state)
    paired = _forward(reference.train(), data)
    _exact(train[0], paired[0])
    _exact(train[2], paired[2])
    _exact(_forward(model.eval(), data)[0], averaged[0])
    assert all(model.get_parameter(k) is v for k, v in online.items())
    _exact(dict(model.named_parameters()), third)
    _exact(dict(model.named_buffers()), buffers)
    deployed = model.deployment()
    assert not deployed.training and not deployed.averaging and not hasattr(deployed, "auxiliary_heads")
    assert not any(k.startswith(("average_", "auxiliary_heads.")) for k in deployed.state_dict())
    for name, p in deployed.named_parameters():
        torch.testing.assert_close(p, expected[name], rtol=1e-6, atol=1e-7)
    result, details, aux = _forward(deployed, data)
    _exact(result, averaged[0])
    _exact(details["role_terms"], averaged[1]["role_terms"])
    assert not aux
    with pytest.raises(TypeError, match="labels"):
        deployed(**data, labels=data["speakers" if meld else "speaker_ids_int"])
