"""Check padded soft counts, registered objectives, and paired logit diagnostics."""
import math

import pytest
import torch

from scripts.runtime.multidag_cl_speaker_bands import audit, training
from scripts.runtime.multidag_cl_speaker_bands.spec import ARMS, OVERLAP_ARMS


def test_soft_counts_exclude_padding_and_do_not_average_absent_classes():
    p = torch.tensor([[[.7, .2, .1], [.4, .5, .1], [.1, .7, .2], [.2, .1, .7]]])
    z = p.log().requires_grad_()
    y = torch.tensor([[0, 0, 1, -100]])
    loss, terms = training.support_overlap(z, y, y >= 0)
    assert terms["hits"] == pytest.approx([1.1, .7, 0])
    assert terms["predicted"] == pytest.approx([1.2, 1.4, .4])
    w = math.sqrt(2)
    assert float(loss.detach()) == pytest.approx(1 - (w * 2.2/3.2 + 1.4/2.4)/(w + 1))
    loss.backward()
    assert torch.isfinite(z.grad).all() and not z.grad[0, -1].any()
    assert z.grad[0, 0, 0] < 0 and z.grad[0, 2, 1] < 0
    assert z.grad[0, 0, 2] > 0


@pytest.mark.parametrize("mode", ARMS[2:])
@pytest.mark.parametrize("classes", [6, 7])
def test_no_cross_dialogue_anchors_still_use_all_valid_targets(mode, classes):
    labels = torch.tensor([[1, 1, 0, -100]])
    valid = labels >= 0
    z = torch.zeros(1, 4, classes, requires_grad=True)
    current = torch.ones(1, 4, 384, requires_grad=True)
    base = torch.nn.functional.cross_entropy(z[valid], labels[valid])
    loss, details = training.augmented(mode, {"current": current, "dense_logits": z, "band_logits": z}, z, labels, valid, 0, base, base)
    assert not any(details["representation"]["eligible"])
    assert details["representation"]["valid"] == [1, 2] + [0] * (classes - 2)
    if classes == 7:
        details["decoder"]["text_av_ce"] = 0.
    total = float(loss.detach())
    training.validate_terms(details, mode, 0, classes, total, 3)
    if classes == 7:
        first = details["decoder"]["first"]
        details["decoder"]["first"] = 0
        with pytest.raises(ValueError, match="auxiliary"):
            training.validate_terms(details, mode, 0, classes, total, 3)
        details["decoder"]["first"] = first
    assert ("soft_dice" in details["decoder"]) == (mode in OVERLAP_ARMS)
    if mode in OVERLAP_ARMS:
        dice = details["decoder"]["soft_dice"]
        assert total == pytest.approx(float(base.detach()) + .5 * dice["loss"])
        dice["hits"][2] += .1
        with pytest.raises(ValueError, match="soft confusion"):
            training.validate_terms(details, mode, 0, classes, total, 3)
        dice["hits"][2] = 0.
        dice["loss"] *= .8
        with pytest.raises(ValueError, match="soft overlap"):
            training.validate_terms(details, mode, 0, classes, total, 3)
    else:
        assert total == float(base.detach())
        with pytest.raises(ValueError, match="objective"):
            training.validate_terms(details, mode, 0, classes, total+.1, 3)


def _example():
    zero = [0.] * 7
    plus = [0., .25] + zero[2:]
    base = [.3] + zero[1:]
    corrected = [.3, math.tanh(1.)] + zero[2:]
    pred = [[0, 0, 0, 0, base], [0, 1, 0, 1, corrected], [0, 2, 0, 0, corrected]]
    return {"decoder_dev": [[0, 0, base, [zero, zero]], [0, 1, base, [plus, zero]],
                            [0, 2, base, [plus, zero]]],
            "endpoints": {"selected": {"predictions": pred}}}


def test_reconstruction_shared_checkpoint_and_same_source_only():
    assert audit.summary("meld", _example(), "steady") == dict(
        n=3, same=2, other=0, changed=2, fixed=1, broken=1, base_correct=2, final_correct=2)
    assert audit.summary("iemocap", {}, "change") is None
    for mode in ("bands", "change"):
        with pytest.raises(ValueError):
            audit.summary("meld", _example(), mode)


@pytest.mark.parametrize("field", ["identity", "extra", "nonfinite", "missing", "role", "changed"])
def test_damaged_logit_audit_rejected(field):
    run = _example()
    items = run["decoder_dev"]
    if field == "identity":
        items[1][1] = 0
    elif field == "extra":
        items.append(items[-1])
    elif field == "nonfinite":
        items[1][3][1][0] = float("inf")
    elif field == "missing":
        items.pop()
    elif field == "role":
        items[1][3].reverse()
    else:
        run["endpoints"]["selected"]["predictions"][1][4][1] = .01
    with pytest.raises(ValueError):
        audit.summary("meld", run, "steady")


def test_paired_views_require_matching_positions_and_first_turn():
    run = _example()
    base = run["decoder_dev"][0][2]
    records = [[0, t, list(base)] for t in range(3)]
    run["views_dev"] = {"without_change": records}
    stats = audit.views_summary("meld", run, "delta")
    assert stats["without_change"] == dict(
        n=3, fixed=1, broken=1, changed=2, view_correct=2, final_correct=2)
    with pytest.raises(ValueError, match="incomplete selected"):
        audit.views_summary("meld", run, "full")
    records[0][2][1] = .1
    with pytest.raises(ValueError, match="first turn"):
        audit.views_summary("meld", run, "delta")
    records[0][1] = 1
    with pytest.raises(ValueError, match="invalid paired"):
        audit.views_summary("meld", run, "delta")


def test_equal_probability_mix_and_corruption():
    run = _example()
    l = torch.tensor([1., 2., -2., 4., 2., -1., -4.])
    r = torch.flip(l, [0])
    mixture = (.5 * (l.softmax(-1) + r.softmax(-1))).log().tolist()
    for row in run["endpoints"]["selected"]["predictions"]:
        row[-1] = list(mixture)
    run["views_dev"] = {name: [[0, t, z.tolist()] for t in range(3)] for name, z in (("dense", l), ("band", r))}
    assert audit.views_summary("meld", run, "dual")["dense"]["n"] == 3
    run["views_dev"]["band"][0][2][0] += 3.
    with pytest.raises(ValueError, match="equal branches"):
        audit.views_summary("meld", run, "dual")


@pytest.mark.parametrize("n", [7, 33])
def test_schedule_resume_preserves_adamw_and_only_changes_after_eight(n):
    from copy import deepcopy
    def setup():
        x = torch.nn.Parameter(torch.ones(2))
        return x, torch.optim.AdamW([x], lr=.0005, foreach=False)
    x, opt = setup()
    for i in range(n * 8):
        x.grad = torch.tensor([1., -.1])
        training.optimizer_step(opt, "full", i, n, {})
    y, restored = setup()
    y.data.copy_(x.detach())
    restored.load_state_dict(deepcopy(opt.state_dict()))
    for i in [n * 8, n * 8 + 1]:
        for parameter, optimizer in [(x, opt), (y, restored)]:
            parameter.grad = torch.tensor([-.1, 1.])
            detail = {}
            training.optimizer_step(optimizer, "full", i, n, detail)
            assert detail == {"learning_rate": .00005}
            assert optimizer.param_groups[0]["lr"] == .0005
        assert torch.equal(x, y)
    assert training.rate("split", 8*n-1, n) == training.rate("bands", 17*n, n) == .0005
    for mode in ("full", "delta", "cool", "steady", "split"):
        assert training.rate(mode, 17*n, n) == .00005


def test_primary_loss_weights_and_two_gradients():
    y = torch.tensor([[0, 1]])
    mask = y >= 0
    a, b = [torch.randn(1, 2, 6, requires_grad=True) for _ in range(2)]
    z = (.5 * (a.softmax(-1) + b.softmax(-1))).log()
    ce = lambda x: torch.nn.functional.cross_entropy(x[mask], y[mask])
    loss, detail = training.augmented("dual", dict(current=torch.ones(1,2,384), dense_logits=a, band_logits=b),
                                      z, y, mask, 0, ce(z) + .3, ce(z))
    expected = .5 * ce(z) + .25 * (ce(a) + ce(b)) + .3
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    detail["decoder"]["heads"][0] += 1.
    with pytest.raises(ValueError, match="objective"):
        training.validate_terms(detail, "dual", 0, 6, float(loss.detach()), 2)
