"""CPU-only synthetic checks for both R31 interventions and the exact off path."""

import pytest
import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import FACTOR, SQRT2
from scripts.runtime.multidag_cl_meld_tuning import variants
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS
from scripts.runtime.multidag_cl_seed_study import models
from scripts.runtime.multidag_cl_speaker_bridge import training as bridge


COUNTS = [711, 93, 8, 151, 102, 6, 90]


@pytest.fixture
def batch():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(304)
            speakers = torch.tensor([[0, 1, 0, 0, 1, 2], [0, 1, 2, 1, -1, -1]])
            mask = speakers >= 0
            args = dict(speakers=speakers, mask=mask)
            for field, key in (("text", "T"), ("audio", "A"), ("visual", "V")):
                args[field] = torch.randn(*mask.shape, DIMS[key]) * mask[..., None]
            args["audio"][0, [1, 3]] = 0
            args["visual"][0, [2, 3]] = 0
            labels = torch.tensor([[0, 0, 0, 1, 2, 3], [4, 5, 6, 1, -1, -1]])
            yield args, labels
    finally:
        torch.set_num_threads(threads)


def _enable_change(model):
    # Make the two views distinct even before the initial optimizer step.
    with torch.no_grad():
        model.change.weight[:, :FACTOR].copy_(0.2 * torch.eye(FACTOR))


def test_disabled_matches_shared_exactly(batch):
    args, labels = batch
    original = models.build("shared", True, 42)
    off = variants.build(42, 0)
    assert type(off) is type(original)
    assert mr.initial_hash(off) == mr.initial_hash(original)
    before = torch.get_rng_state()
    expected = models.objective(original, "shared", args, labels, True, 1)
    expected.backward()
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = variants.objective(off, args, labels, 1, 0, None)
    actual.backward()
    assert torch.equal(actual, expected)
    assert torch.equal(after, torch.get_rng_state())
    for x, y in zip(off.parameters(), original.parameters()):
        assert torch.equal(x.grad, y.grad)


@pytest.mark.parametrize("beta,no_av", [(0.15, False), (0.3, False), (0.3, True)])
def test_weighting_changes_only_both_main_terms(batch, beta, no_av):
    args, labels = batch
    if no_av:
        args["audio"].zero_()
        args["visual"].zero_()
    model = variants.build(2026, 0)
    _enable_change(model)
    before = torch.get_rng_state()
    inputs = dict(args, return_current=True)
    second = bridge._alternate(model, "shared", inputs)
    first = model(**inputs)
    assert not torch.equal(first["logits"], second["logits"])
    mask = args["mask"]
    target = labels[mask]
    weights = torch.tensor(COUNTS, dtype=torch.float64)[target] ** (-beta)
    # Start from the unmodified R19 objective, replace only its two main means.
    expected = bridge._combine("shared", first, second, labels, mask, 17,
                               meld=True, args=args)[0]["objective"]
    for out in (first, second):
        per_row = F.cross_entropy(out["logits"][mask], target, reduction="none")
        expected = expected + 0.5 * ((weights * per_row).sum() / weights.sum() - per_row.mean())
    expected.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    after = torch.get_rng_state()
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(before)
    actual = variants.objective(model, args, labels, 17, beta, COUNTS)
    actual.backward()
    assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-6)
    for p, expected_grad in zip(model.parameters(), gradients):
        torch.testing.assert_close(p.grad, expected_grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("mix", [0.25, 0.5])
def test_mix_pair_mask_views_and_deployment(batch, mix):
    args, labels = batch
    baseline = models.build("shared", True, 2026)
    model = variants.build(2026, mix)
    assert mr.initial_hash(model) == mr.initial_hash(baseline)
    assert model.deployment_parameter_count() == baseline.deployment_parameter_count()
    _enable_change(model)
    mask = args["mask"]
    features = dict(A=args["audio"], V=args["visual"], T=args["text"])
    visible = torch.stack((features["A"].ne(0).any(-1), features["V"].ne(0).any(-1), mask), -1)
    with torch.no_grad():
        node, _, factors, pairs = model._additive_node(features, DIMS, visible, mask,
                                                       args["speakers"], True)
        for i, key in enumerate(("A", "V")):
            t, x = factors["T"], factors[key]
            value = ((1 - mix) * (t * x) + mix * ((t + x) / SQRT2)) * visible[..., i, None]
            assert torch.equal(pairs["T" + key], value)
        joint = torch.cat((pairs["TA"], pairs["TV"]), -1)
        assert torch.equal(node[..., -FACTOR:], model.interaction(joint) / SQRT2)
        assert not torch.count_nonzero(node[~mask])

    before = torch.get_rng_state()
    models.objective(baseline, "shared", args, labels, True, 1)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    seen = []
    handle = model.interaction.register_forward_pre_hook(lambda _, xs: seen.append(xs[0].detach()))
    try:
        loss = variants.objective(model, args, labels, 1, 0, COUNTS)
        loss.backward()
    finally:
        handle.remove()
    assert torch.equal(after, torch.get_rng_state())
    assert len(seen) == 2 and all(torch.equal(value, joint) for value in seen)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        logits = model.eval()(**args)["logits"]
        deploy = model.deployment()
        assert deploy.mix == mix and not hasattr(deploy, "auxiliary_heads")
        assert logits.shape == (*mask.shape, 7)
        assert torch.equal(logits, deploy(**args)["logits"])
        args["text"][0, -1].neg_()
        assert torch.equal(logits[:, :-1], deploy(**args)["logits"][:, :-1])


def test_invalid_or_combined_variants_rejected(batch):
    args, labels = batch
    with pytest.raises(ValueError):
        variants.build(2026, 0.75)
    with pytest.raises(ValueError):
        variants.build(123, 0.25)
    mixed = variants.build(42, 0.25)
    with pytest.raises(ValueError, match="combine"):
        variants.objective(mixed, args, labels, 0, 0.15, COUNTS)
    ordinary = variants.build(42, 0)
    for counts in ([], [0] * 7, [-1] + COUNTS[1:], [1.5] * 7):
        with pytest.raises(ValueError, match="counts"):
            variants.objective(ordinary, args, labels, 0, 0.30, counts)
