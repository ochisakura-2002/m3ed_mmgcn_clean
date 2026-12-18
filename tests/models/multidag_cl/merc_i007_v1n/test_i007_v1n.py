"""SYNTHETIC_ONLY tests for V1-N's tied margin and fixed batch denominator."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from scripts.runtime.multidag_cl_merc_i007.recipe import objective


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_margin_tie_inclusive_max_and_strict_threshold_derivatives():
    logits = torch.tensor([[[10., 10., 4., 3., -2., 9.], [100., 20., 5., -1., 3., 2.]]],
                          requires_grad=True)
    text = torch.zeros_like(logits, requires_grad=True)
    audio_visual = torch.zeros_like(logits, requires_grad=True)
    targets = torch.tensor([[4, -100]])
    mask = targets >= 0
    output = SimpleNamespace(logits_ta=logits, mask=mask, auxiliary={"T": text, "AV": audio_visual})
    hard = F.cross_entropy(logits[mask], targets[mask])
    losses, denominators, stats = objective("V1-N", 36, DeepIntegrated003(PRODUCT), output, targets, hard)
    assert denominators == dict.fromkeys(("hard_ce", "text_ce", "extra_ce", "margin6"), 1)
    assert stats["overflow_rows"] == 1 and stats["overflow_coordinates"] == 2 and stats["overflow_true"] == 1
    assert stats["overflow_coordinates_ratio"] == 2 / 6
    assert stats["backward_scale"] == 1 / 690 and stats["aux_weight"] == .25 - .20 / 35
    expected = (hard + .04 * (1 + 6) / 6
                + stats["aux_weight"] * (F.cross_entropy(text[mask], targets[mask])
                                         + F.cross_entropy(audio_visual[mask], targets[mask]))) / 690
    torch.testing.assert_close(losses["backward_objective"], expected)
    grad, grad_t, grad_av = torch.autograd.grad(losses["backward_objective"], (logits, text, audio_visual))
    hard_grad = logits[mask].softmax(-1) - F.one_hot(targets[mask], 6)
    # Two strictly active coordinates. The exact six-offset class stays
    # inactive, and the two highest logits share the positive derivative.
    penalty = torch.tensor([[1., 1., 0., -1., -1., 0.]]) * .04 / 6
    torch.testing.assert_close(grad[mask], (hard_grad + penalty) / 690)
    aux_grad = stats["aux_weight"] * (torch.full((1, 6), 1 / 6) - F.one_hot(targets[mask], 6)) / 690
    for observed in (grad_t, grad_av):
        torch.testing.assert_close(observed[mask], aux_grad)
        assert observed[~mask].count_nonzero() == 0
    assert grad[~mask].count_nonzero() == 0


def test_n_reaches_every_native_product_parameter():
    model = DeepIntegrated003(PRODUCT)
    generator = torch.Generator().manual_seed(100)
    speakers = torch.tensor([[1, 2, 1, 2]])
    mask = torch.ones_like(speakers, dtype=torch.bool)
    inputs = {f"{name}_features": torch.randn(1, 4, width, generator=generator)
              for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    output = model(**inputs, lengths=mask.sum(-1), attention_mask=mask, speaker_ids_int=speakers)
    targets = torch.tensor([[0, 1, 2, 3]])
    hard = F.cross_entropy(output.logits_ta[mask], targets[mask])
    losses, _, stats = objective("V1-N", 70, model, output, targets, hard)
    assert "local_ce" not in losses and "center_sq" not in losses and "smooth_ce" not in losses
    assert stats["aux_weight"] == .05 and stats["backward_scale"] == 4 / 690
    losses["backward_objective"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
