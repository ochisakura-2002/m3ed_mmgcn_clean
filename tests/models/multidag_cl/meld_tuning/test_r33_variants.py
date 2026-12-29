"""Synthetic checks for the R33 training-only loss and causal visibility switch."""

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import FACTOR
from scripts.runtime.multidag_cl_meld_tuning import r33_variants as r33, variants
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS
from scripts.runtime.multidag_cl_speaker_bridge import training as bridge


W30 = dict(beta=.30, mix=0., v_none=1., v_single=1., v_both=1., neutral_aux=0., balance=0)
GATED = dict(W30, v_none=.25, v_single=.50, v_both=1.25)
COUNTS = [501, 33, 8, 71, 89, 6, 69]


@pytest.fixture
def batch():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(212)
            speakers = torch.tensor([[0, 1, 0, 0, 1, 0, 0], [0, 0, 1, 2, -1, -1, -1]])
            mask = speakers >= 0
            args = dict(speakers=speakers, mask=mask)
            for field, key in (("text", "T"), ("audio", "A"), ("visual", "V")):
                args[field] = torch.randn(*mask.shape, DIMS[key]) * mask[..., None]
            args["visual"][0, [1, 2, 4, 6]] = 0
            args["visual"][1, 0] = 0
            args["audio"][0, 4] = 0
            labels = torch.tensor([[0, 0, 1, 2, 3, 0, 0], [4, 5, 6, 0, -1, -1, -1]])
            yield args, labels
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def _enable_change(model):
    model.change.weight[:, :FACTOR].copy_(.6 * torch.eye(FACTOR))


def test_off_is_exact_w30(batch):
    args, labels = batch
    ref = variants.build(42, 0.)
    model = r33.build(42, W30)
    assert type(ref) is type(model)
    assert mr.initial_hash(model) == mr.initial_hash(ref)
    for m in (model, ref):
        _enable_change(m)
    before = torch.get_rng_state()
    expected = variants.objective(ref, args, labels, 7, .30, COUNTS)
    expected.backward()
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = r33.objective(model, args, labels, 7, W30, COUNTS)
    actual.backward()
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(expected, actual)
    assert all(torch.equal(x.grad, y.grad) for x, y in zip(ref.parameters(), model.parameters()))


@torch.no_grad()
def test_visibility_endpoints_strict_history_and_deployment(batch):
    args, _ = batch
    model = r33.build(2026, GATED)
    ref = variants.build(2026, 0.)
    assert mr.initial_hash(model) == mr.initial_hash(ref)
    assert model.deployment_parameter_count() == ref.deployment_parameter_count()
    _enable_change(model)
    ref.load_state_dict(model.state_dict(), strict=True)
    inputs = dict(args, return_current=True)
    base = model(**inputs)["current"]
    assert torch.equal(base, ref(**inputs)["current"])
    changed = model.alternate(**inputs)["current"]
    full = ref.alternate(**inputs)["current"]
    # First row: the predecessors are -, -, 0, 2, 1, 3, 5. The missing
    # visual observation at t=2 must not be skipped when processing t=3.
    scale = torch.tensor([[0., 0., .5, .5, .25, 1.25, .5], [0., .5, 0., 0., 0., 0., 0.]])
    assert ((full - base).abs().sum(-1) > 0).equal(scale > 0)
    torch.testing.assert_close(changed, base + (full - base) * scale[..., None])
    assert torch.equal(changed[..., :-FACTOR], base[..., :-FACTOR])
    out = model.eval()(**inputs)
    torch.testing.assert_close(out["current"], base + .5 * (changed - base))
    deploy = model.deployment()
    logits = deploy(**args)["logits"]
    assert torch.equal(logits, out["logits"])
    assert not logits[~args["mask"]].count_nonzero()
    args["visual"][0, 4:].fill_(1.)
    args["speakers"][0, 4:] = 1
    args["text"][0, 4:].neg_()
    perturbed = deploy(**args)["logits"]
    assert torch.equal(logits[0, :4], perturbed[0, :4])
    assert torch.equal(logits[1], perturbed[1])


@pytest.mark.parametrize("balance,hp", [(0, W30), (1, W30), (0, GATED), (1, GATED)])
def test_group_probability_and_gradients_in_both_views(batch, balance, hp):
    args, labels = batch
    hp = dict(hp, neutral_aux=.2, balance=balance)
    model = r33.build(100, hp)
    _enable_change(model)
    mask = args["mask"]
    neutral = labels[mask] == 0
    before = torch.get_rng_state()
    expected = variants.objective(model, args, labels, 11, .30, COUNTS)
    torch.set_rng_state(before)
    inputs = dict(args, return_current=True)
    second = bridge._alternate(model, "shared", inputs)
    first = model(**inputs)
    assert not torch.equal(first["logits"], second["logits"])
    for view in (first, second):
        probabilities = view["logits"][mask].double().softmax(-1)
        correct = torch.where(neutral, probabilities[:, 0], probabilities[:, 1:].sum(-1))
        weight = torch.ones_like(correct)
        if balance:
            weight[neutral] /= COUNTS[0]
            weight[~neutral] /= sum(COUNTS[1:])
        expected = expected - .1 * (weight * correct.log()).sum() / weight.sum()
    expected.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = r33.objective(model, args, labels, 11, hp, COUNTS)
    actual.backward()
    assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-6)
    for p, grad in zip(model.parameters(), grads):
        assert p.grad.isfinite().all()
        torch.testing.assert_close(p.grad, grad, rtol=1e-4, atol=1e-6)


def test_bad_switches_and_mismatched_model_fail(batch):
    args, labels = batch
    for bad in (dict(v_both=-1.), dict(v_none=True), dict(v_single=float("nan")),
                dict(neutral_aux=-.1), dict(balance=1), dict(beta=.35), dict(mix=.25)):
        with pytest.raises(ValueError):
            r33.build(42, dict(W30, **bad))
    with pytest.raises(ValueError):
        r33.build(314, GATED)
    with pytest.raises(ValueError, match="disagree"):
        r33.objective(r33.build(42, GATED), args, labels, 0, W30, COUNTS)
