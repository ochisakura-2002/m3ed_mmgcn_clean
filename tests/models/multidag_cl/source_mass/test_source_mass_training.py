"""Training-only log-prior adjustment on two independent synthetic datasets."""

import math
import random

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import collate
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_source_mass import training as rt
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues


IEMO_COUNTS = [8, 4, 3, 2, 2, 1]
MELD_COUNTS = [12, 6, 4, 3, 2, 2, 1]


@pytest.fixture(autouse=True)
def isolated_rng():
    # Constructing the real training runtime seeds Python, NumPy and Torch.
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def oracle(counts):
    return torch.tensor([0.5 * math.log(n / sum(counts)) for n in counts], dtype=torch.float32)


def assign_labels(rows, counts):
    values = [k for k, n in enumerate(counts) for _ in range(n)]
    i = 0
    for row in rows:
        end = i + row["labels"].numel()
        row["labels"] = torch.tensor(values[i:end], dtype=torch.long)
        i = end
    assert i == len(values)


@pytest.mark.parametrize("counts", [IEMO_COUNTS, MELD_COUNTS])
def test_prior_is_positive_half_log_frequency_not_inverse_weighting(counts):
    rows = [{"labels": torch.tensor([k] * n)} for k, n in enumerate(counts)]
    observed = rt.histogram(rows, len(counts))
    assert observed == counts
    offset = rt.prior_offset(observed, "cpu")
    torch.testing.assert_close(offset, oracle(counts))
    torch.testing.assert_close(rt.prior_offset([3 * n for n in counts], "cpu"), offset)
    assert not offset.requires_grad and offset[0] > offset[-1]
    # Equal raw logits are tilted toward the common class in the training loss.
    # The rare correct class therefore has the larger corrective gradient.
    logits = torch.zeros(2, len(counts), requires_grad=True)
    loss = F.cross_entropy(logits + offset, torch.tensor([0, len(counts) - 1]))
    grad, = torch.autograd.grad(loss, logits)
    assert grad[1, -1] < grad[0, 0] < 0


@pytest.mark.parametrize("bad", [
    torch.tensor([], dtype=torch.long), torch.tensor([0, 1, 2, 3, 4, -100]),
    torch.tensor([0, 1, 2, 3, 4, 6]), torch.tensor([0, 1, 2, 3, 4]),
    torch.tensor([[0, 1, 2, 3, 4, 5]]), torch.arange(6).float(),
])
def test_histogram_rejects_padding_missing_classes_and_bad_labels(bad):
    with pytest.raises(ValueError):
        rt.histogram([{"labels": bad}], 6)


def iemo(mode):
    datasets = {s: SyntheticDialogues(s) for s in ("train", "dev")}
    assign_labels(datasets["train"], IEMO_COUNTS)
    # Deliberately unrepresentative development labels must not enter the prior.
    for row in datasets["dev"]:
        row["labels"].fill_(5)
    trial = rt.IemoTrial(datasets, mode, data={"synthetic": True}, head="a" * 40,
                         binding="b" * 64, synthetic=True)
    return trial, {s: collate(list(ds)) for s, ds in datasets.items()}


@pytest.mark.parametrize("mode", ["speaker", "mass", "prior"])
def test_iemocap_only_prior_main_training_loss_is_shifted(mode):
    trial, batches = iemo(mode)
    batch = batches["train"]
    out, main = trial.forward_batch(batch, split="train")
    y, z = batch["labels"][out.mask], out.logits_ta[out.mask]
    assert not out.mask.all() and trial.model.training
    offset = oracle(IEMO_COUNTS)
    if mode == "prior":
        torch.testing.assert_close(trial.offset, offset)
        adjusted = z + offset
    else:
        assert trial.offset is None
        adjusted = z
    expected = F.cross_entropy(adjusted, y)
    torch.testing.assert_close(main, expected)
    torch.testing.assert_close(out.prob_ta, out.logits_ta.softmax(-1))
    actual, sizes = objectives(out, batch["labels"], main)
    text = F.cross_entropy(out.auxiliary["T"][out.mask], y)
    av = F.cross_entropy(out.auxiliary["AV"][out.mask], y)
    assert set(sizes.values()) == {sum(IEMO_COUNTS)}
    torch.testing.assert_close(actual["text_ce"], text)
    torch.testing.assert_close(actual["extra_ce"], av)
    torch.testing.assert_close(actual["objective"], expected + 0.1 * text + 0.1 * av)
    grad, = torch.autograd.grad(actual["objective"], out.logits_ta)
    torch.testing.assert_close(grad[out.mask], (adjusted.softmax(-1) - F.one_hot(y, 6)) / len(y))
    assert not grad[~out.mask].count_nonzero()


def test_iemocap_prior_returns_unchanged_logits_and_evaluates_raw_scores():
    base, batches = iemo("speaker")
    trial, _ = iemo("prior")
    assert trial.initialization == base.initialization
    with torch.random.fork_rng(devices=[]):
        raw, ordinary_ce = base.forward_batch(batches["train"], split="train")
    adjusted, prior_ce = trial.forward_batch(batches["train"], split="train")
    assert not torch.isclose(ordinary_ce, prior_ce)
    for field in ("logits_ta", "prob_ta", "auxiliary", "layer_states"):
        torch.testing.assert_close(getattr(adjusted, field), getattr(raw, field), atol=0, rtol=0)

    report = trial.evaluate(include_predictions=True, prediction_details=True)
    assert report == base.evaluate(include_predictions=True, prediction_details=True)
    assert trial.fit_metrics() == base.fit_metrics()
    dev = batches["dev"]
    out, loss = trial.forward_batch(dev, split="dev")
    expected = F.cross_entropy(out.logits_ta[out.mask], dev["labels"][out.mask])
    torch.testing.assert_close(loss, expected)
    assert report["metrics"]["loss"] == pytest.approx(expected.item())
    assert [r["logits"] for r in report["predictions"]] == out.logits_ta[out.mask].tolist()


@pytest.mark.parametrize("mode", ["speaker", "mass", "prior", "balanced"])
def test_meld_fit_routes_only_the_prior_arm_to_adjusted_main_loss(mode, monkeypatch):
    data, plan = rt.paired.synthetic()
    assign_labels(data["train"], MELD_COUNTS)
    for row in data["dev"]:
        row["labels"].fill_(6)
    receipt = {"synthetic": True, "meld": dict(plan, modes=list(rt.MELD_MODES)),
               "train_counts": {"meld": MELD_COUNTS}}
    args = {"mask": torch.tensor([[True, True, True, False]]),
            "audio": torch.tensor([[[1.], [0.], [0.], [0.]]]),
            "visual": torch.tensor([[[0.], [1.], [0.], [0.]]])}
    labels = torch.tensor([[0, 6, 4, -1]])
    rng = torch.Generator().manual_seed(61)
    outputs = {k: torch.randn(1, 4, 7, generator=rng, requires_grad=True)
               for k in ("logits", "text_logits", "av_logits")}
    initial = {k: value.detach().clone() for k, value in outputs.items()}

    def capture(arm, source, registered, folder, *, model_type, loss_fn, pause_at):
        assert arm == mode and source is data and registered is receipt
        assert model_type is rt.MeldModel and folder is None and pause_at is None
        return loss_fn(outputs, labels, args)

    # Exercise the exact callable passed to the common optimizer, without fitting.
    monkeypatch.setattr(rt.paired, "fit_arm", capture)
    loss = rt.fit(mode, data, receipt, None)
    logits = outputs["logits"][0, :3]
    if mode == "prior":
        logits = logits + oracle(MELD_COUNTS)
    expected = (F.cross_entropy(logits, labels[0, :3])
                + 0.1 * F.cross_entropy(outputs["text_logits"][0, :3], labels[0, :3])
                + 0.1 * F.cross_entropy(outputs["av_logits"][0, :2], labels[0, :2]))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(outputs, initial, atol=0, rtol=0)
    tensors = tuple(outputs.values())
    torch.testing.assert_close(torch.autograd.grad(loss, tensors), torch.autograd.grad(expected, tensors))
    receipt["train_counts"]["meld"] = MELD_COUNTS[::-1]
    with pytest.raises(ValueError, match="frequencies"):
        rt.fit(mode, data, receipt, None)


def test_meld_prior_is_an_unmodified_speaker_model_at_evaluation():
    data, _ = rt.paired.synthetic()
    base, trial = rt.MeldModel("speaker"), rt.MeldModel("prior")
    assert rt.paired.initial_hash(base) == rt.paired.initial_hash(trial)
    assert rt.paired.evaluate(base, data["dev"], 3, "cpu") == rt.paired.evaluate(trial, data["dev"], 3, "cpu")
