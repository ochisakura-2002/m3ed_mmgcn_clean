"""Check padded soft counts, registered objectives, and paired logit diagnostics."""
import math

import pytest
import torch

from scripts.runtime.multidag_cl_speaker_change import audit, training
from scripts.runtime.multidag_cl_speaker_change.spec import ARMS, OVERLAP_ARMS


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
    loss, details = training.augmented(mode, {"current": current}, z, labels, valid, 0, base, base)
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
    assert audit.summary("meld", _example(), "full") == dict(
        n=3, same=2, other=0, changed=2, fixed=1, broken=1, base_correct=2, final_correct=2)
    assert audit.summary("iemocap", {}, "change") is None
    for mode in ("average", "change"):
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
        audit.summary("meld", run, "full")


def test_paired_views_require_matching_positions_and_first_turn():
    run = _example()
    base = run["decoder_dev"][0][2]
    records = [[0, t, list(base)] for t in range(3)]
    run["views_dev"] = {"without_change": records, "online": records}
    stats = audit.views_summary("meld", run, "full")
    assert stats["online"] == stats["without_change"] == dict(
        n=3, fixed=1, broken=1, changed=2, view_correct=2, final_correct=2)
    with pytest.raises(ValueError, match="incomplete selected"):
        audit.views_summary("meld", run, "stable")
    records[0][2][1] = .1
    with pytest.raises(ValueError, match="first turn"):
        audit.views_summary("meld", run, "full")
    records[0][1] = 1
    with pytest.raises(ValueError, match="invalid paired"):
        audit.views_summary("meld", run, "full")


def test_online_gradient_probe_restores_averaging_on_error(monkeypatch):
    from types import SimpleNamespace
    trial = object.__new__(training.IemoTrial)
    trial.model = SimpleNamespace(averaging=True)

    def broken(self):
        assert not self.model.averaging
        raise RuntimeError("probe failed")

    monkeypatch.setattr(training.previous.IemoTrial, "diagnose", broken)
    with pytest.raises(RuntimeError, match="probe failed"):
        trial.diagnose()
    assert trial.model.averaging


def test_step_hook_updates_one_shadow_per_optimizer_step():
    from types import SimpleNamespace
    history = []
    target = SimpleNamespace(averaging=True, update_average=lambda *x: history.append(x))
    training.post_step(target, 1, 33)
    training.post_step(SimpleNamespace(), 1, 33)
    assert history == [(1, 33)]
