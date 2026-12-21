"""Synthetic CPU checks of the speaker bands, controls and paired classification heads."""

import pytest
import torch

from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_speaker_bands import model as bands
from scripts.runtime.multidag_cl_speaker_bands.spec import ARMS, COOLED, parameter_counts


@pytest.fixture(scope="module", autouse=True)
def _small_batches():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(151)
            yield
    finally:
        torch.set_num_threads(threads)


def _model(mode, meld):
    return bands.meld_model(mode, 2026) if meld else bands.candidate(2026, mode)


def _inputs(meld):
    if meld:
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(151, "cpu")))
    data = _synthetic_inputs(151, "cpu")
    visible = data["attention_mask"][..., None].expand(-1, -1, 3).clone()
    visible[0, 1, 0] = visible[0, 2, 1] = visible[1, 0, 2] = False
    return dict(data, availability=visible)


def _forward(model, data, **kwargs):
    if "mask" in data:
        out = model(**data, return_current=True, **kwargs)
        return out["logits"], out, tuple(out[k] for k in ("text_logits", "av_logits") if k in out)
    out = model(**data, **kwargs)
    return out.logits_ta, {"current": out.layer_states[0], **out.interactions}, tuple(out.auxiliary.values())


def _exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_probe_all_modes_and_deployments():
    state = torch.get_rng_state()
    report = bands.probe(2026, "cpu")
    assert report["status"] == "PASS" and report["synthetic_only"]
    for dataset in ("iemocap", "meld"):
        counts = {mode: parameter_counts(mode, dataset == "meld") for mode in ARMS}
        assert report[dataset] == {
            "modes": ARMS,
            "training_parameters": {mode: pair[0] for mode, pair in counts.items()},
            "deployment_parameters": {mode: pair[1] for mode, pair in counts.items()},
        }
    _exact(torch.get_rng_state(), state)


@pytest.mark.parametrize("pooled", [False, True])
def test_strict_history_matches_scalar_reference_and_gradients(pooled):
    ids = torch.tensor([[0, 1, 3, 1, 5, 2, 3, 1, 0, 3, 1, 3, 2, 3],
                        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, -1, -1, -1]])
    mask = ids >= 0
    masks = bands._band_masks(ids, mask, pooled=pooled)
    expected = torch.zeros_like(masks)
    for b, row in enumerate(ids.tolist()):
        for t, receiver in enumerate(row):
            if receiver < 0:
                continue
            for role in (0, 1):
                indices = [j for j in range(t) if (row[j] != receiver) == role]
                n = len(indices)
                k = min(2, n)
                selected = ([indices[int((r + .5) * n / k)] for r in range(k)]
                            if pooled else indices[-2:])
                for j in indices:
                    expected[b, t, 2 * role + int(j not in selected), j] = True
    _exact(masks, expected)
    _exact(masks.sum(-1), bands._band_masks(ids, mask, pooled=not pooled).sum(-1))
    # A one-hot node per source exposes the exact weight of every utterance.
    values = torch.eye(ids.size(1)).repeat(2, 1, 1).requires_grad_()
    actual = torch.stack(bands.SpeakerBands(pooled=pooled)(values, ids, mask), 2)
    reference = expected.float() / expected.sum(-1, keepdim=True).clamp_min(1)
    _exact(actual, reference)
    actual[0, 11, 2, 1].backward()
    _exact(values.grad[0, :, 1], reference[0, 11, 2])
    assert not values.grad[1].count_nonzero()


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_cooling_keeps_architecture_dropout_and_active_corrections(meld):
    data = _inputs(meld)
    for cooled, control in COOLED.items():
        left, right = _model(cooled, meld), _model(control, meld)
        _exact(dict(left.named_parameters()), dict(right.named_parameters()))
        if control in ("change", "inertia"):
            layer = "change" if control == "change" else "decoder"
            getattr(left, layer).weight.normal_(std=.1)
            getattr(right, layer).weight.copy_(getattr(left, layer).weight)
        state = torch.get_rng_state()
        logits, details, aux = _forward(left.train(), data)
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        target, fields, paired = _forward(right.train(), data)
        _exact(torch.get_rng_state(), after)
        _exact(logits, target)
        _exact(details["current"], fields["current"])
        _exact(aux, paired)


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", ["dual", "full"])
def test_dual_heads_replay_one_dropout_and_backpropagate(meld, mode):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    state = torch.get_rng_state()
    model = _model(mode, meld).train()
    calls = []
    model.band_classifier[4].register_forward_hook(lambda *args: calls.append("band"))
    model.classifier[4].register_forward_hook(lambda *args: calls.append("dense"))
    logits, fields, aux = _forward(model, data)
    assert calls == ["band", "dense"]
    after = torch.get_rng_state()
    for branch, target in (("dense", "prototype"), ("band", "bands")):
        torch.set_rng_state(state)
        expected, original, auxiliary = _forward(_model(target, meld).train(), data)
        _exact(torch.get_rng_state(), after)
        _exact(fields[branch + "_logits"], expected)
        _exact(fields["current"], original["current"])
        _exact(aux, auxiliary)
        assert not expected[~mask].count_nonzero()
    p, q = fields["dense_logits"], fields["band_logits"]
    torch.testing.assert_close(logits.softmax(-1), .5 * (p.softmax(-1) + q.softmax(-1)))
    assert not logits[~mask].count_nonzero()
    # Each branch reaches shared encoders and its own head only.
    for output, own, other in ((p, model.classifier, model.band_classifier),
                               (q, model.band_classifier, model.classifier)):
        grads = torch.autograd.grad(output[mask].sum(),
                                    (model.interaction.weight, own[0].weight, other[0].weight),
                                    allow_unused=True, retain_graph=True)
        assert grads[0].count_nonzero() and grads[1].count_nonzero() and grads[2] is None
    (-logits[mask][:, 0].mean()).backward()
    for module in (model.graph_core, model.classifier, model.band_classifier, model.encoders):
        assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() for p in module.parameters())


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_independent_head_readout_and_export_after_perturbation(meld):
    data = _inputs(meld)
    model = _model("full", meld).eval()
    before = _forward(model, data)[1]
    model.band_classifier[5].bias[1].add_(2.)
    mixed, fields, _ = _forward(model, data)
    assert not torch.equal(before["band_logits"], fields["band_logits"])
    _exact(before["dense_logits"], fields["dense_logits"])
    deployed = model.deployment()
    assert not deployed.training and not hasattr(deployed, "auxiliary_heads")
    _exact(_forward(deployed, data)[0], mixed)
    for branch in ("band", "dense"):
        calls = []
        h1 = deployed.band_classifier.register_forward_hook(lambda *args: calls.append("band"))
        h2 = deployed.classifier.register_forward_hook(lambda *args: calls.append("dense"))
        actual, _, aux = _forward(deployed, data, branch=branch)
        h1.remove()
        h2.remove()
        assert calls == [branch] and not aux
        _exact(actual, fields[branch + "_logits"])
    with pytest.raises(ValueError, match="branch"):
        _forward(deployed, data, branch="unknown")


def test_log_probability_mixture_remains_finite_with_extreme_disagreement():
    logits = torch.tensor([[[1000., -1000., -2000.], [1., 2., 3.]]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    out = bands._mixture(logits, logits.flip(-1), mask)
    assert torch.isfinite(out).all() and not out[~mask].count_nonzero()
    torch.testing.assert_close(out[0, 0].exp(), torch.tensor([.5, 0., .5]))
    out.sum().backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[~mask].count_nonzero()
