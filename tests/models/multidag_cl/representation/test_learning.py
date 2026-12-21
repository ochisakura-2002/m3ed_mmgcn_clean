"""Scalar oracle and gradient checks for the training-only separation loss."""

import pytest
import torch

from scripts.runtime.multidag_cl_representation.learning import separation

MODES = ("prototype", "joint", "contrast", "neutral")


def _unit(v):
    return v / v.norm()


def _reference(x, y, neutral, mode):
    # This fixture gives every class except 4 a positive and a negative elsewhere.
    samples = [(d, c, _unit(x[d, t])) for d, row in enumerate(y.tolist())
               for t, c in enumerate(row) if c >= 0]
    losses = []
    for d, label, anchor in samples:
        other = [(c, v) for row, c, v in samples if row != d]
        if label == 4:
            continue
        if mode in ("prototype", "joint"):
            other = [(c, _unit(torch.stack([v for k, v in other if k == c]).mean(0)).detach())
                     for c in sorted({k for k, _ in other})]
        weights = []
        positives = []
        for c, v in other:
            w = torch.exp(anchor.dot(v) / 0.2)
            if mode == "neutral" and label != neutral and c == neutral:
                w = w * 1.5
            weights.append(w)
            if c == label:
                positives.append(w)
        denominator = sum(weights)
        losses.append(sum(-torch.log(w / denominator) for w in positives) / len(positives))
    return sum(losses) / len(losses)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("classes,neutral", [(6, 2), (7, 0)])
def test_independent_loss_gradient_and_coverage(mode, classes, neutral):
    # Unequal norms, repeated labels within a dialogue, missing classes, singleton 4.
    labels = torch.tensor([[1, 1, neutral, 4], [1, 3, neutral, -1], [1, 1, neutral, 3]])
    valid = labels >= 0
    x = torch.zeros(3, 4, 384, dtype=torch.double)
    x[..., :3] = torch.tensor([[[2, 1, 0], [0, 1, 1], [1, 1, 0], [4, 0, 1]],
                               [[-1, 1, 3], [3, 2, 2], [1, -2, 1], [0, 0, 0]],
                               [[2, -1, 4], [3, 0, 0], [1, 1, 2], [1, 4, -2]]])
    x[~valid] = torch.nan
    x.requires_grad_()
    rng = torch.get_rng_state()
    loss, stats = separation(x, labels, valid, mode, classes)
    grad, = torch.autograd.grad(loss, x)
    assert torch.equal(torch.get_rng_state(), rng)

    counts = [0] * classes
    counts[neutral], counts[1], counts[3], counts[4] = 3, 5, 2, 1
    assert stats == {"valid": counts, "eligible": [0 if i == 4 else n for i, n in enumerate(counts)]}
    expected = _reference(x, labels, neutral, mode)
    expected_grad, = torch.autograd.grad(expected, x)
    torch.testing.assert_close(loss, expected, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-11, atol=1e-12)
    assert grad[~valid].count_nonzero() == 0
    assert bool(grad[labels == 4].count_nonzero()) == (mode in ("contrast", "neutral"))


@pytest.mark.parametrize("mode", MODES)
def test_only_anchors_with_both_positive_and_negative_count(mode):
    # Row zero sees only class 1. Its class 2 is a negative for row one.
    labels = torch.tensor([[1, 2], [1, 1]])
    x = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]]], requires_grad=True)
    loss, stats = separation(x, labels, labels >= 0, mode, 6)
    assert stats == {"valid": [0, 3, 1, 0, 0, 0], "eligible": [0, 2, 0, 0, 0, 0]}
    factor = 1.5 if mode == "neutral" else 1.
    expected = torch.log1p(factor * torch.exp(torch.tensor([-5., 5.]))).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rows", [
    [[-1, -1], [-1, -1]],  # all padding
    [[1, 1, 2]],           # only one dialogue
    [[1, 1], [1, 1]],      # no negatives
    [[1, 1], [2, 2]],      # no cross-dialogue positives
])
def test_no_supported_anchor_returns_connected_zero(mode, rows):
    labels = torch.tensor(rows)
    valid = labels >= 0
    x = torch.ones(*labels.shape, 384).masked_fill(~valid[..., None], torch.nan).requires_grad_()
    loss, stats = separation(x, labels, valid, mode, 6)
    assert stats == {"valid": [labels[valid].tolist().count(k) for k in range(6)], "eligible": [0] * 6}
    assert loss.shape == () and loss.item() == 0.
    loss.backward()
    assert x.grad.count_nonzero() == 0


def test_invalid_mode_and_active_labels_are_rejected_before_empty_support_fallback():
    x = torch.zeros(1, 2, 384)
    labels = torch.tensor([[-1, 6]])
    with pytest.raises(ValueError, match="mode"):
        separation(x, labels, labels == 1, "mass", 6)
    for label in (-1, 6):
        with pytest.raises(ValueError, match="label"):
            separation(x, labels, labels == label, "contrast", 6)
