"""Only synthetic CPU tensors. No dataset, checkpoint or launch dependencies."""

import pytest
import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_paper_validation import training
from scripts.runtime.multidag_cl_paper_validation.spec import ARMS, MODES as R18_MODES
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import initial_hash
from scripts.runtime.multidag_cl_seed_study import models


@pytest.fixture(params=[False, True], ids=["iemocap", "meld"])
def batch(request):
    meld = request.param
    if meld:
        inputs = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(26, "cpu")))
    else:
        inputs = _synthetic_inputs(26, "cpu")
    mask = inputs["mask" if meld else "attention_mask"]
    labels = torch.arange(mask.numel()).reshape(mask.shape) % (7 if meld else 6)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        yield meld, inputs, mask, labels.masked_fill(~mask, -1)


def _exact(x, y):
    torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_seeds_and_pairing(batch):
    meld = batch[0]
    assert models.PAIRED == ARMS | {"adjacent_matched"} and len(models.PAIRED) == 14
    assert tuple(models.SEEDS) == (42, 100, 2024, 2026, 3407)
    state = torch.get_rng_state()
    hashes = {mode: set() for mode in models.MODES}
    for seed in models.SEEDS:
        current = {m: initial_hash(models.build(m, meld, seed)) for m in models.MODES}
        assert len({current[m] for m in models.PAIRED}) == 1
        for mode in current:
            hashes[mode].add(current[mode])
    assert len(hashes) == 21 and all(len(s) == 5 for s in hashes.values())
    _exact(state, torch.get_rng_state())
    with pytest.raises(ValueError):
        models.build("shared", meld, 123)


@pytest.mark.parametrize("mode", R18_MODES)
def test_2026_compatible(batch, mode):
    meld, inputs, _, labels = batch
    old, new = training.build(mode, meld), models.build(mode, meld, 2026)
    assert initial_hash(old) == initial_hash(new)
    new.load_state_dict(old.state_dict(), strict=True)
    with torch.random.fork_rng(devices=[]):
        expected = training.objective(old, mode, inputs, labels, meld, 1)
        rng = torch.get_rng_state()
    actual = models.objective(new, mode, inputs, labels, meld, 1)
    _exact(expected, actual)
    _exact(rng, torch.get_rng_state())
    with torch.no_grad():
        _exact(training.logits(new.eval()(**inputs)), training.logits(old.eval()(**inputs)))


def _node(model, inputs, meld):
    if meld:
        return model(**inputs, return_current=True)["current"]
    return model(**inputs, collect_mechanism=True).interactions["current"]


def test_target_gate_and_view_replay(batch):
    meld, inputs, mask, labels = batch
    arm = "adjacent_matched"
    model = models.build(arm, meld, 42)
    adj = models.build("adjacent", meld, 42)
    plain = models.build("no_change", meld, 42)
    # Distinct rows include a previous speaker's first turn as a valid reference.
    speakers = inputs["speakers" if meld else "speaker_ids_int"]
    speakers[0, :5] = torch.tensor([0, 1, 0, 1, 1])
    with torch.no_grad():
        model.change.weight.normal_(std=0.1)
        adj.load_state_dict(model.state_dict(), strict=True)
        plain.load_state_dict(model.state_dict(), strict=True)
        y = _node(model.eval(), inputs, meld)
        a = _node(adj.eval(), inputs, meld)
        p = _node(plain.eval(), inputs, meld)
        assert not torch.equal(p[0, 1], a[0, 1])
        assert not torch.equal(p[0, 2], a[0, 2])
        for b, t in mask.nonzero().tolist():
            prior = speakers[b, t] in speakers[b, :t]
            _exact(y[b, t], a[b, t] if prior else p[b, t])
        alt = model.train().alternate(**inputs, **({"return_current": True} if meld else {}))
        full = alt["current"] if meld else alt.interactions["current"]
        torch.testing.assert_close(y, 0.5 * (p + full))
    with torch.random.fork_rng(devices=[]):
        models.objective(adj.train(), "adjacent", inputs, labels, meld, 0)
        rng = torch.get_rng_state()
    loss = models.objective(model.train(), arm, inputs, labels, meld, 0)
    _exact(rng, torch.get_rng_state())
    loss.backward()
    grad = model.change.weight.grad
    assert torch.isfinite(grad).all() and grad.count_nonzero()


@pytest.mark.parametrize("mode", ["adjacent_matched", "multidag_aux", "gru_aux"])
@torch.no_grad()
def test_causality_deploy_and_padding(batch, mode):
    meld, inputs, mask, _ = batch
    model = models.build(mode, meld, 3407).eval()
    if mode == "adjacent_matched":
        model.change.weight.normal_(std=0.1)
    z = training.logits(model(**inputs))
    assert not z[~mask].count_nonzero()
    deploy = model.deployment()
    assert not hasattr(deploy, "auxiliary_heads")
    _exact(z, training.logits(deploy(**inputs)))
    other = {k: v.clone() for k, v in inputs.items()}
    for x in other.values():
        if x.is_floating_point():
            x[0, 3:].neg_()
    other["speakers" if meld else "speaker_ids_int"][0, 3:] = 1 if meld else 4
    changed = training.logits(deploy(**other))
    _exact(z[0, :3], changed[0, :3])
    _exact(z[1:], changed[1:])


@pytest.mark.parametrize("mode", ["multidag_aux", "gru_aux"])
def test_aux_gradients_and_original_forward(batch, mode):
    meld, inputs, mask, labels = batch
    if meld:
        inputs["audio"][0, 0].zero_()
        inputs["visual"][0, 0].zero_()
    for x in inputs.values():
        if x.is_floating_point():
            x.requires_grad_()
    model = models.build(mode, meld, 2024)
    base = models.build(models.AUX_BASE[mode], meld, 2024)
    _exact(model.core.state_dict(), base.core.state_dict())
    with torch.random.fork_rng(devices=[]):
        z = base(**inputs)
        rng = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        out = model(**inputs)
        _exact(rng, torch.get_rng_state())
        _exact(z, training.logits(out))
        av = mask.clone()
        if meld:
            av[0, 0] = False
        _exact(out["av_mask"], av)
        assert not out["av_logits"][~av].count_nonzero()
        assert not out["text_logits"][~mask].count_nonzero()
        main = F.cross_entropy(z[mask], labels[mask])
        aux = (F.cross_entropy(out["text_logits"][mask], labels[mask])
               + F.cross_entropy(out["av_logits"][av], labels[av]))
        projections = (model.core.modality_projections if mode == "gru_aux" else
                       {k: getattr(model.core, k) for k in ("audio", "visual", "text")})
        gradients = torch.autograd.grad(aux, [p.weight for p in projections.values()])
        assert all(g.count_nonzero() and torch.isfinite(g).all() for g in gradients)
    loss = models.objective(model, mode, inputs, labels, meld, 0)
    _exact(loss, main + 0.1 * aux)
    loss.backward()
    for p in model.auxiliary_heads.parameters():
        assert p.grad.count_nonzero() and torch.isfinite(p.grad).all()
    if meld:
        for key in ("audio", "visual"):
            x = inputs[key]
            assert not x.grad[x.eq(0).all(-1)].count_nonzero()
        empty = dict(inputs, audio=torch.zeros_like(inputs["audio"]), visual=torch.zeros_like(inputs["visual"]))
        model.zero_grad(set_to_none=True)
        dropped = models.objective(model, mode, empty, labels, meld, 0)
        assert torch.isfinite(dropped)
        dropped.backward()
        assert not model.auxiliary_heads["AV"].weight.grad.count_nonzero()
    with torch.no_grad():
        next(model.core.parameters()).add_(0.1)
        deployed = model.deployment()
        base.load_state_dict(deployed.state_dict(), strict=True)
        _exact(model.eval()(**inputs), base.eval()(**inputs))
