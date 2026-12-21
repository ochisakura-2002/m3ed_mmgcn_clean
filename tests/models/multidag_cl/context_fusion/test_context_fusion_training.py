"""Check actual optimization terms, matched randomness and evidence reconstruction."""
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_context_fusion.model import meld_model
from scripts.runtime.multidag_cl_context_fusion import training as t


def _batch():
    inputs = _synthetic(t.SEED, torch.device("cpu"))
    args = dict(zip(("text", "audio", "visual", "speakers", "mask"), inputs))
    labels = torch.zeros_like(args["speakers"])
    labels[:, 1:3] = torch.tensor([1, 2])
    return args, labels


@pytest.mark.parametrize("mode", t.ARMS[2:])
def test_losses_and_training_ledger(mode):
    model = meld_model(mode).train()
    t.paired_backbone(meld_model("prototype"), model)
    assert t.additional_state(model, mode)["count"] == t.EXTRA[mode]
    args, labels = _batch()
    torch.manual_seed(18)
    loss, detail = t.meld_step(model, args, labels, mode, 11)
    after = torch.get_rng_state()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert ("local" in detail["context"]) == (mode != "single")
    assert ("kl" in detail["context"]) == (mode == "stable")
    assert detail["representation"]["penalty"] > 0
    torch.manual_seed(18)
    out = model(**args, return_current=True)
    assert torch.equal(torch.get_rng_state(), after)
    check = t.paired.objective(out, labels, args) + .1 * detail["representation"]["penalty"]
    mask = args["mask"]
    if mode != "single":
        check = check + .1 * F.cross_entropy(out["local_logits"][mask], labels[mask])
    if mode == "stable":
        c = detail["context"]
        assert c["kl"] > 0
        check = check + .5 * (c["second"] - c["first"]) + c["kl"]
    torch.testing.assert_close(check, loss)
    bad = deepcopy(detail)
    bad["representation"]["penalty"] *= 2
    with pytest.raises(ValueError):
        t.validate_context(bad, mode, 11, 7, float(loss.detach()))


def test_stability_kl_reproducible_symmetric_gradient_and_step_variation():
    args, labels = _batch()
    mask = args["mask"]
    model = meld_model("stable").train()
    out = model(**args, return_current=True)
    model.classifier[4].p = 0.0
    same = model.classifier[5](out["hidden"])
    fn = lambda ix: t.second_view(model, out["hidden"], same, labels, mask, ix)
    assert fn(4)[1].item() == 0
    model.classifier[4].p = 0.4
    state = torch.get_rng_state()
    a, b, c = fn(5), fn(5), fn(6)
    assert torch.equal(state, torch.get_rng_state()) and a[1] > 0
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert a[1] != c[1]
    a[1].backward()
    assert model.classifier[5].weight.grad.abs().sum() > 0
