"""P1 synthetic-only coverage of all 12 original model/Dev interfaces."""

import csv
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation.training import logits, metrics
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest
from scripts.runtime.multidag_cl_seed_study.models import build
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from scripts.runtime.multidag_cl_supplement import plots, probes


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _inputs(ds):
    if ds == "meld":
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(29, "cpu")))
    return _synthetic_inputs(29, "cpu")


def test_native_and_nested_masks():
    native = np.ones((105, 3), dtype=bool)
    native[:5, 1] = False
    masks = list(probes.interventions("meld", native))
    assert len(masks) == 88
    for a, b in zip(masks, probes.interventions("meld", native)):
        assert a[:4] == b[:4]
        assert np.array_equal(a[-1], b[-1])
    for j, name in enumerate("AVT"):
        first = set()
        for repetition in probes.REPEATS:
            prev = set()
            for policy, channels, pct, rep, drop in masks:
                if policy != "off" or channels != name or rep != repetition:
                    continue
                selected = set(np.flatnonzero(drop[:, j]))
                assert prev < selected
                assert drop.sum() == len(selected) == (pct * int(native[:, j].sum()) + 50) // 100
                assert np.all(~drop | native)
                if pct == 10:
                    first.add(frozenset(selected))
                prev = selected
        assert len(first) == 5
    assert not np.array_equal(masks[13][-1], list(probes.interventions("iemocap", native))[13][-1])


def test_summary_matches_r18_and_empty_class():
    y = [0, 1, 2, 0, 1]
    scores = torch.eye(4)[[0, 0, 1, 2, 1]]
    expected = metrics(y, scores, 4)
    result = probes.summary(y, scores.argmax(1), 4)
    for key in ("accuracy", "weighted_f1", "macro_f1", "recall", "class_f1"):
        assert result[key] == pytest.approx(expected[key])
    assert result["support"] == [2, 2, 1, 0] and result["tp"] == [1, 1, 0, 0]
    assert result["predicted"] == [2, 2, 1, 0] and result["uar"] == .25
    assert result["confusion"] == expected["confusion"]
    with pytest.raises(ValueError):
        probes.summary(y, [0, 0, 1, 1, -1], 4)


@pytest.mark.parametrize("ds", probes.DATASETS)
@pytest.mark.parametrize("mode", probes.MODES)
@torch.no_grad()
def test_replay_all_branches(ds, mode):
    mel = ds == "meld"
    model = build(mode, mel, 2026).eval()
    if mode == "shared":
        model.change.weight.fill_(.01)
    args = _inputs(ds)
    backup = {k: x.clone() for k, x in args.items()}
    valid, native = probes._native(ds, args)
    labels = torch.zeros_like(valid, dtype=torch.long).masked_fill(~valid, -1)
    full = logits(model(**args))[valid]
    batches = [(None, args, labels)]
    rows = probes.replay(model, ds, mode, 2026, batches, full.tolist())
    assert len(rows) == 88 and all(r["n"] == len(full) for r in rows)
    assert rows[0]["logits_sha256"] == digest(full.tolist())
    for r in rows:
        assert r["native"] == probes._bits(native[valid].numpy())
        assert len(r["mask"]) == len(r["visible"]) == len(full)
        assert r["visible"].count("0") == r["all_missing"]
        assert r["tp"][0] == r["correct"] and sum(r["support"]) == len(full)
    for channel, off, zero in zip(probes.CHANNELS, rows[1:7], rows[7:13]):
        # R18 zeroes the raw input only. Verify against a separate native call.
        x = dict(args)
        for letter in channel:
            key = probes.FIELDS["AVT".index(letter)] + ("" if mel else "_features")
            x[key] = torch.zeros_like(args[key])
        assert zero["logits_sha256"] == digest(logits(model(**x))[valid].tolist())
        assert off["effective_fraction"] == 1
        if mel and "T" not in channel:
            assert zero["logits_sha256"] == off["logits_sha256"]
        else:
            assert zero["visible"] != off["visible"]
    assert all(torch.equal(args[k], v) for k, v in backup.items())
    if mode == "shared":
        with pytest.raises(ValueError, match="changed full-input logits"):
            probes.replay(model, ds, mode, 2026, batches, (full + 1).tolist())
        model.strength = 1
        with pytest.raises(ValueError, match="half-strength"):
            probes.replay(model, ds, mode, 2026, batches, full.tolist())


@pytest.mark.parametrize("ds", probes.DATASETS)
@torch.no_grad()
def test_hidden_rows_do_not_leak_through_lstm_or_history(ds):
    args = _inputs(ds)
    valid, native = probes._native(ds, args)
    drop = np.zeros_like(native[valid].numpy())
    drop[1:3, 2] = True
    for mode in probes.MODES:
        model = build(mode, ds == "meld", 42).eval()
        if mode == "shared":
            model.change.weight.fill_(.01)
        altered = {k: x.clone() for k, x in args.items()}
        altered["text" if ds == "meld" else "text_features"][0, 1:3] += 5

        def run(x):
            return probes._forward(model, ds, mode, [(x, valid, native, len(drop))], drop, "off")

        assert torch.equal(run(args), run(altered))


def _aggregate_rows():
    for idx, seed in enumerate(SEEDS):
        for policy, c, pct, repeats in plots._conditions():
            for rep in repeats:
                drop = (idx - 2 + rep) / 100 if pct else 0.
                yield dict(dataset="meld", split="dev", mode="shared", seed=seed,
                           policy=policy, channels=c, pct=pct, repeat=rep, epoch=3, version="synthetic",
                           weight_sha256=str(seed), native="777", mask="000", effective_fraction=pct / 100,
                           all_missing=0, weighted_f1=.5 - drop, accuracy=.5, macro_f1=.4, uar=.4)


def test_paired_aggregation_incomplete_guard_and_redraw(tmp_path):
    rows = list(_aggregate_rows())
    seeds, summary, missing = plots.aggregate(rows)
    assert len(seeds) == 28 * 5 and len(summary) == 28 and len(missing) == 11
    assert summary[13]["drop_pp_mean"] == pytest.approx(3.)
    assert summary[13]["drop_pp_sd"] == pytest.approx(np.sqrt(2.5))
    assert not plots.aggregate(rows[:-1])[1]
    with pytest.raises(ValueError, match="duplicate"):
        plots.aggregate(rows + rows[:1])
    with pytest.raises(ValueError, match="unpaired"):
        plots.aggregate([dict(rows[0], native="737")] + rows[1:])
    plots.write_reports(rows, tmp_path)
    with (tmp_path / "p1_summary.csv").open(encoding="utf-8") as stream:
        plots.redraw(csv.DictReader(stream), tmp_path)
    for filename in ("p1_curves.svg", "p1_heatmap.svg"):
        assert ET.parse(tmp_path / filename).getroot().tag.endswith("svg")
