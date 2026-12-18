"""SYNTHETIC_ONLY tests for V1-LS changing only the main target distribution."""

import pytest
import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from scripts.runtime.multidag_cl_merc_i007.recipe import objective, recipe


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_ls_native_model_only_smooths_main_target_and_keeps_hard_ce():
    model = DeepIntegrated003(PRODUCT)
    speaker = torch.tensor([[1, 2, 1, 2], [9, 9, -1, -1]])
    mask = speaker >= 0
    generator = torch.Generator().manual_seed(100)
    features = {f"{name}_features": torch.randn(2, 4, width, generator=generator) * mask[..., None]
                for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    output = model(**features, lengths=mask.sum(-1), attention_mask=mask, speaker_ids_int=speaker)
    labels = torch.tensor([[0, 1, 2, 3], [4, 5, -100, -100]])
    true = labels[mask]
    logits = output.logits_ta[mask]
    hard = F.cross_entropy(logits, true)
    rng = torch.random.get_rng_state()
    losses, denominators, stats = objective("V1-LS", 210, model, output, labels, hard)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert losses["hard_ce"] is hard
    assert set(denominators) == {"hard_ce", "smooth_ce", "text_ce", "extra_ce"}
    assert all(count == 6 for count in denominators.values())
    assert stats["lr"] == .0005 and stats["aux_weight"] == .1 and stats["backward_scale"] == 1.
    assert all(recipe("V1-LS", s, 6) == recipe("V1-LS", 1, 6) for s in range(1, 211))
    assert "weighted_hard_ce" not in losses and "local_ce" not in losses and "margin6" not in losses
    smoothed = torch.full_like(logits, 1 / 60).scatter(1, true[:, None], 11 / 12)
    expected_main = -(smoothed * logits.log_softmax(-1)).sum(-1).mean()
    expected_aux = sum(F.cross_entropy(aux[mask], true) for aux in output.auxiliary.values())
    torch.testing.assert_close(losses["smooth_ce"], expected_main)
    torch.testing.assert_close(losses["backward_objective"], expected_main + .1 * expected_aux)
    tensors = (output.logits_ta, output.auxiliary["T"], output.auxiliary["AV"])
    gradients = torch.autograd.grad(losses["backward_objective"], tensors, retain_graph=True)
    torch.testing.assert_close(gradients[0][mask], (logits.softmax(-1) - smoothed) / 6)
    for gradient, auxiliary in zip(gradients[1:], tensors[1:]):
        torch.testing.assert_close(gradient[mask], .1 * (auxiliary[mask].softmax(-1) - F.one_hot(true, 6)) / 6)
        assert gradient[~mask].count_nonzero() == 0
    losses["backward_objective"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
