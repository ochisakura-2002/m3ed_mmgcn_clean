"""Utility supervision, inactive branches and selected-model evidence."""
from copy import deepcopy
import math

import pytest
import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_modality_value import audit, training
from scripts.runtime.multidag_cl_modality_value.model import meld_model
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic


def test_signed_targets_mask_padding_and_difference_direction():
    labels = torch.tensor([[0, -100]])
    scores = torch.tensor([[[[0., 0.], [-2., 0.], [2., 0.]], [[0., 0.]] * 3]])
    got = training.signed_target(scores, labels, labels.ge(0))
    high = math.tanh(math.log((1 + math.exp(2)) / 2))
    low = math.tanh(math.log((1 + math.exp(-2)) / 2))
    torch.testing.assert_close(got, torch.tensor([[high, low]]))
    with pytest.raises(ValueError, match="detached"):
        training.signed_target(scores.requires_grad_(), labels, labels.ge(0))


@pytest.mark.parametrize("mode", ["margin", "gate", "utility", "full"])
def test_objective_recomputes_on_available_sources_only(mode):
    t, a, v, speakers, mask = _synthetic(2026, torch.device("cpu"))
    labels = torch.where(mask, speakers % 7, -100)
    args = dict(text=t, audio=a, visual=v*0, speakers=speakers, mask=mask)
    model = meld_model(mode).train()
    torch.manual_seed(83)
    result = model(**args, return_current=True)
    rng = torch.random.get_rng_state()
    torch.manual_seed(83)
    loss, terms = training.meld_step(model, args, labels, mode, 0)
    assert torch.equal(rng, torch.random.get_rng_state())
    cal = terms["calibration"]
    expected = terms["representation"]["base"] + .1 * terms["representation"]["penalty"]
    if mode != "utility":
        z = result["logits"][mask]
        excess = (z.max(-1).values[:, None] - z - 6).clamp_min(0)
        assert cal["above"] == int((excess > 0).sum())
        expected += .1 * float(excess.detach().mean())
    if mode in ("utility", "full"):
        target = training.signed_target(result["reference"], labels, mask)
        available = result["support"][mask]
        assert cal["pairs"][1] == 0
        expected += .1 * float((target[available] ** 2).mean())
    assert float(loss.detach()) == pytest.approx(expected, rel=1e-6)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    altered = deepcopy(terms)
    altered["calibration"]["unregistered"] = 0
    with pytest.raises(ValueError):
        training.validate_terms(altered, mode, 0, 7, expected)


def test_no_source_batch_has_a_differentiable_zero_term():
    t, a, v, speakers, mask = _synthetic(2026, "cpu")
    args = dict(text=t, audio=a*0, visual=v*0, speakers=speakers, mask=mask)
    model = meld_model("full")
    loss, terms = training.meld_step(model, args, speakers % 7, "full", 0)
    assert terms["calibration"]["pairs"] == [0, 0] and terms["calibration"]["mse"] == 0
    loss.backward()
    assert all(p.grad is not None and p.grad.count_nonzero() == 0 for p in model.value.parameters())


def test_margin_is_shift_invariant_and_only_penalizes_excess():
    labels = torch.tensor([[0], [1]])
    mask = labels.ge(0)
    for shift in (0., -27.):
        z = torch.tensor([[[9., 3., 1., 4., 4., 4.]], [[4.] * 6]]) + shift
        ce = F.cross_entropy(z[mask], labels[mask])
        parts = dict(current=torch.ones(2, 1, 384))
        loss, info = training.augmented("margin", parts, z, labels, mask, 0, ce, ce)
        assert info["calibration"]["above"] == 1
        assert info["calibration"]["excess"] == pytest.approx(2/12)
        assert loss.item() == pytest.approx(ce.item() + .1 * 2/12)


def test_selected_evidence_join_and_omission_contract():
    record = [41, 0, [True, False], [.1, 0.], [[0.] * 7, [-1.] + [0.] * 6, [0.] * 7]]
    run = {"endpoints": {"selected": {"predictions": [[41, 0, 1, 0, []]]}}, "value_dev": [record]}
    evidence = audit.summary("meld", run, "full")
    assert evidence["audio"]["mse"] < evidence["audio"]["zero_mse"]
    assert evidence["visual"] == {"available": 0}
    with pytest.raises(ValueError):
        audit.summary("meld", run, "gate")
    record[3][1] = .5
    with pytest.raises(ValueError, match="invalid source"):
        audit.summary("meld", run, "utility")
    run["value_dev"] = []
    with pytest.raises(ValueError, match="missing"):
        audit.summary("meld", run, "full")


def test_claimed_support_must_match_train_and_dev_sources():
    receipt = {"meld": {"counts": {"train": [1, 4], "dev": [1, 2]},
                       "zero_rows": {"train": {"visual": 1}, "dev": {"visual": 1}}}}
    run = {"value_dev": [[0, 0, [True, True], [], []], [0, 1, [True, False], [], []]],
           "epochs": [{"steps": [{"calibration": {"pairs": [4, 3]}}]}]}
    groups = {"meld": {"full": run, "utility": deepcopy(run)}}
    row = {"audio": {"available": 2}, "visual": {"available": 1}}
    summary = {"meld": {"full": row, "utility": deepcopy(row)}}
    audit.verify_support(receipt, groups, summary)
    row["visual"]["available"] = 0
    with pytest.raises(ValueError, match="Dev availability"):
        audit.verify_support(receipt, groups, summary)
    row["visual"]["available"] = 1
    run["epochs"][0]["steps"][0]["calibration"]["pairs"] = [4, 4]
    with pytest.raises(ValueError, match="Train availability"):
        audit.verify_support(receipt, groups, summary)
