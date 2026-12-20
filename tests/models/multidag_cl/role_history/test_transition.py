"""Independent scalar and gradient oracles for the training-only loss."""

import math

import pytest
import torch

from scripts.runtime.multidag_cl_role_history.transition import transition_penalty


def test_transition_value_and_gradient():
    # Repeated speaker identifiers across rows must never share memory.
    speakers = torch.tensor([[8, 3, 8, 3, 8, 8], [8, 8, 3, 3, -1, -1]])
    labels = torch.tensor([[1, 4, 2, 4, 2, 5], [0, 5, 1, 0, -100, -100]])
    mask = speakers >= 0
    scores = torch.zeros(2, 6, 6)
    scores[0, 2, 1] = 2
    scores[0, 5, 5] = 3
    scores[1, 1, 0] = 0.5
    scores[1, 3, :] = 1
    scores[~mask] = float("nan")
    scores.requires_grad_()
    state = torch.get_rng_state()
    penalty, stats = transition_penalty(scores, labels, speakers, mask)
    assert torch.equal(state, torch.get_rng_state())
    assert penalty.ndim == 0 and penalty.dtype == torch.float32
    # The last event is a tie, counted as a previous-class win.
    events = [(0, 2, 1, 2, 2.0), (0, 5, 2, 5, -3.0), (1, 1, 0, 5, 0.5), (1, 3, 1, 0, 0.0)]
    total = sum(math.log1p(math.exp(gap)) for *_, gap in events)
    assert stats == {"support": 4, "sum": pytest.approx(total), "previous_wins": 3}
    assert penalty.item() == pytest.approx(total / 10)
    penalty.backward()
    expected = torch.zeros_like(scores)
    for b, t, old, target, gap in events:
        slope = 1 / (1 + math.exp(-gap)) / 10
        expected[b, t, old], expected[b, t, target] = slope, -slope
    torch.testing.assert_close(scores.grad, expected, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("valid", [True, False])
def test_no_transitions_remains_connected(valid):
    scores = torch.ones(1, 3, 6, requires_grad=True)
    mask = torch.full((1, 3), valid)
    penalty, stats = transition_penalty(scores, torch.tensor([[1, 2, 1]]), torch.tensor([[3, 0, 3]]), mask)
    assert stats == {"support": 0, "sum": 0.0, "previous_wins": 0}
    assert penalty.item() == 0 and penalty.requires_grad
    penalty.backward()
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_prefix_and_internal_padding():
    speakers = torch.tensor([[7, 7, 7, 8, 7]])
    labels = torch.tensor([[2, -100, 4, 5, 4]])
    mask = labels >= 0
    scores = torch.zeros(1, 5, 6)
    scores[0, 2, 2] = 1000
    scores[0, 4, 4] = -1000
    # A gap in the mask does not reset the history. An unchanged suffix
    # affects the valid count only, never the previous transition's scores.
    for end, count in ((3, 2), (5, 4)):
        penalty, stats = transition_penalty(*(x[:, :end] for x in (scores, labels, speakers, mask)))
        assert stats == {"support": 1, "sum": 1000.0, "previous_wins": 1}
        assert penalty.item() == pytest.approx(1000.0 / count)


def test_no_future_dependency_in_earlier_gradients():
    speakers = torch.tensor([[1, 1, 2, 1, 1]])
    labels = torch.tensor([[3, 1, 0, 0, 3]])
    mask = speakers >= 0
    scores = torch.arange(30, dtype=torch.float32).view(1, 5, 6).requires_grad_()
    before = torch.autograd.grad(transition_penalty(scores, labels, speakers, mask)[0], scores)[0]
    changed = scores.detach().clone()
    changed[:, 2:] *= -5
    labels[:, 2:] = 1
    speakers[:, 2:] = 1
    changed.requires_grad_()
    after = torch.autograd.grad(transition_penalty(changed, labels, speakers, mask)[0], changed)[0]
    assert torch.equal(before[:, :2], after[:, :2])
    assert torch.count_nonzero(before[:, 1]) == 2
    assert not torch.equal(before[:, 2:], after[:, 2:])


def test_reject_bad_inputs():
    scores = torch.zeros(2, 4, 6)
    groups = torch.zeros(2, 4, dtype=torch.long)
    mask = groups >= 0
    with pytest.raises(ValueError):
        transition_penalty(scores, groups + 6, groups, mask)
    with pytest.raises(ValueError):
        transition_penalty(scores, groups, groups[:, :2], mask)
    with pytest.raises(TypeError):
        transition_penalty(scores, groups, groups, mask.long())
