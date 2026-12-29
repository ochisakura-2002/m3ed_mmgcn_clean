"""CPU checks for the R34 head and regularization controls. All examples are synthetic."""
from math import log, sqrt

import pytest
import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import FACTOR
from scripts.runtime.multidag_cl_meld_tuning import r34_variants as r34, variants
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_speaker_bridge import training as bridge


W30 = dict(head=0, smooth=0., confidence=0., beta=.30, mix=0.)
COUNTS = [485, 187, 35, 114, 132, 12, 88]


@pytest.fixture
def batch():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(34)
            args = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(34, "cpu")))
            labels = torch.tensor([[0, 1, 2, 3, 4, 0], [0, 5, 6, -1, -1, -1], [3, -1, -1, -1, -1, -1]])
            yield args, labels
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def _different_views(model):
    model.change.weight[:, :FACTOR].copy_(.45 * torch.eye(FACTOR))


def test_off_matches_w30_exactly(batch):
    args, labels = batch
    base = variants.build(42, 0)
    model = r34.build(42, W30)
    assert type(base) is type(model) and mr.initial_hash(model) == mr.initial_hash(base)
    for m in (base, model):
        _different_views(m)
    before = torch.get_rng_state()
    expected = variants.objective(base, args, labels, 5, .30, COUNTS)
    expected.backward()
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = r34.objective(model, args, labels, 5, W30, COUNTS)
    actual.backward()
    assert torch.equal(after, torch.get_rng_state()) and torch.equal(actual, expected)
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(model.parameters(), base.parameters()))


@pytest.mark.parametrize("head", [1, 2, 3, 4])
def test_head_formula_initialization_and_replay(batch, head):
    args, labels = batch
    hp = dict(W30, head=head)
    ref = variants.build(2024, 0)
    initial = torch.get_rng_state()
    model = r34.build(2024, hp)
    assert torch.equal(initial, torch.get_rng_state())
    assert tuple(model.state_dict()) == tuple(ref.state_dict())
    assert mr.initial_hash(model) == mr.initial_hash(ref)
    assert model.deployment_parameter_count() == ref.deployment_parameter_count()
    assert isinstance(model.classifier[4], torch.nn.Dropout) and model.classifier[4].p == .4
    _different_views(model)
    ref.load_state_dict(model.state_dict(), strict=True)
    variants.objective(ref, args, labels, 4, .30, COUNTS)
    after = torch.get_rng_state()
    torch.set_rng_state(initial)
    loss = r34.objective(model, args, labels, 4, hp, COUNTS)
    loss.backward()
    assert torch.equal(after, torch.get_rng_state())
    assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in model.parameters())

    with torch.no_grad():
        inputs = []
        hook = model.classifier.register_forward_pre_hook(lambda _, xs: inputs.append(xs[0]))
        try:
            logits = model.eval()(**args)["logits"]
        finally:
            hook.remove()
        c = ref.eval().classifier
        activation = {1: F.gelu, 2: F.silu}.get(head, F.relu)
        h = activation(c[0](inputs[0]))
        pre = c[2](h)
        if head == 3:
            pre = (pre + h) / sqrt(2.)
        if head == 4:
            pre = F.layer_norm(pre, (pre.shape[-1],))
        expected = c[5](activation(pre)) * args["mask"][..., None]
        torch.testing.assert_close(logits, expected)
        assert not torch.equal(logits, ref(**args)["logits"])
        assert not logits[~args["mask"]].count_nonzero()
        restored = r34.build(2024, hp)
        restored.load_state_dict(model.state_dict(), strict=True)
        deploy = restored.eval().deployment()
        assert torch.equal(logits, deploy(**args)["logits"])
        args["text"][0, 4:].neg_()
        args["visual"][0, 4:].zero_()
        args["speakers"][0, 4:] = 3
        changed = deploy(**args)["logits"]
        assert torch.equal(logits[0, :4], changed[0, :4]) and torch.equal(logits[1:], changed[1:])


@pytest.mark.parametrize("head,smooth,confidence", [(0, .03, 0.), (0, 0., .05), (3, .08, .03), (4, .12, .10)])
def test_regularization_values_and_gradients(batch, head, smooth, confidence):
    args, labels = batch
    hp = dict(W30, head=head, smooth=smooth, confidence=confidence)
    model = r34.build(2026, hp)
    _different_views(model)
    if head == 4:
        args["audio"].zero_()
        args["visual"].zero_()
    mask = args["mask"]
    before = torch.get_rng_state()
    expected = variants.objective(model, args, labels, 23, .30, COUNTS).double()
    torch.set_rng_state(before)
    inputs = dict(args, return_current=True)
    second = bridge._alternate(model, "shared", inputs)
    first = model(**inputs)
    assert not torch.equal(first["logits"], second["logits"])
    # Re-compute both changes to W30 using explicit distributions in double precision.
    y = labels[mask]
    weight = torch.tensor(COUNTS, dtype=torch.float64)[y] ** (-.30)
    hard = F.one_hot(y, 7).double()
    soft = (1 - smooth) * hard + smooth / 7
    for view in (first, second):
        p = view["logits"][mask].double().softmax(-1)
        change = ((hard - soft) * p.log()).sum(-1)
        penalty = log(7) + (p * p.log()).sum(-1).mean()
        expected = expected + .5 * ((weight * change).sum() / weight.sum() + confidence * penalty)
    expected.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    after = torch.get_rng_state()
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(before)
    actual = r34.objective(model, args, labels, 23, hp, COUNTS)
    actual.backward()
    assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-6)
    for p, ref in zip(model.parameters(), gradients):
        assert p.grad.isfinite().all()
        torch.testing.assert_close(p.grad, ref, rtol=1e-4, atol=1e-6)


def test_invalid_settings_and_mismatched_head(batch):
    args, labels = batch
    for bad in (dict(head=True), dict(head=5), dict(smooth=.3), dict(confidence=float("nan")),
                dict(smooth=-.03), dict(beta=0), dict(mix=.5)):
        with pytest.raises(ValueError):
            r34.build(42, dict(W30, **bad))
    with pytest.raises(ValueError):
        r34.build(17, W30)
    with pytest.raises(ValueError, match="disagree"):
        r34.objective(r34.build(42, dict(W30, head=2)), args, labels, 1, W30, COUNTS)
