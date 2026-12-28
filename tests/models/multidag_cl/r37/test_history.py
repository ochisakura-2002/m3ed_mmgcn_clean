"""No real data or weights: mask identity, full-input alignment and historical fallback."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r37 import history, masks
from scripts.runtime.multidag_cl_v2_ahr.runtime import synthetic


CPU = torch.device("cpu")
KEY = ("iemocap", "no_prototype", 42)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root = tmp_path_factory.mktemp("history")
        dev = synthetic("dev", 3)
        ids = [d["dialogue_id"] for d in dev][::-1]
        n = sum(len(d["labels"]) for d in dev)
        meld, info = mr.synthetic()
        rec = dict(hold=HOLD.copy(), synthetic=True, seed_list=[42],
                   iemocap=dict(epochs=2, steps=2, counts={"dev": [len(dev), n]}),
                   meld=dict(info, batch_size=2, epochs=2),
                   tape={"dev": {"1": [{"dialogue_ids": ids}]}})
        data = dict(iemocap={"dev": dev, "train": []}, meld=meld)
        rec["iemocap"]["dev_keys"] = history.validation.population("iemocap", data["iemocap"], rec)
        runs = history.load(root, rec, data, CPU)
        yield root, rec, data, runs
    finally:
        torch.set_num_threads(threads)


def test_immutable_paths_and_held_input(panel):
    root, rec, data, runs = panel
    assert len(runs) == 44 and runs[KEY]["predictions_status"] == "synthetic"
    assert not list(root.iterdir())
    assert history._folder("meld", "adjacent_matched", 2026) == (
        Path(history.replay.R19)/"runs/s2026/meld/adjacent_matched")
    assert history._folder("iemocap", "no_prototype", 2026) == Path(history.PRIOR)/"runs/iemocap/no_prototype"
    assert history._folder("iemocap", "last_hop", 42) == history.R29/"runs/train/last_hop/s42"
    with pytest.raises(ValueError, match="Train/Dev"):
        history.load(root, rec, dict(data, meld=dict(data["meld"], unexpected=[])), CPU)
    with pytest.raises(ValueError, match="unknown R29"):
        history._folder("meld", "last_hop", 42)
    with pytest.raises(ValueError, match="return changed"):
        bad = root/"bad.zip"
        bad.write_bytes(b"invalid")
        history._r19(root, rec, bad)


def test_selected_check_precedes_masking(panel, monkeypatch):
    root, rec, data, runs = panel
    fit = deepcopy(runs[KEY])
    fit["best"][0][0] += 0.1
    monkeypatch.setattr(masks.probes, "replay", lambda *a: pytest.fail("masked before full alignment"))
    with pytest.raises(ValueError, match="full-input"):
        history.probe_one(root, rec, data, CPU, 42, fit)
    absent = history.probe_one(root, dict(rec, synthetic=False), data, CPU, 42,
                               dict(fit, checkpoint_status="missing"))
    assert absent["reason"] == "checkpoint_missing" and not absent["rows"]
    assert not any(history.probe_tables([absent]).values())


def test_no_prototype_deployment_and_equal_seed_mask_aggregation(panel):
    root, rec, data, runs = panel
    probe = history.probe_one(root, rec, data, CPU, 42, runs[KEY])
    one = history.probe_tables([probe])
    rows = one["mask_runs.csv"]
    assert len(rows) == 88 and len(one["mask_summary.csv"]) == 28
    assert rows[0]["policy"] == "intact" and rows[0]["drop_pp"] == 0
    assert len(one["recurrence.csv"]) == 4 and one["timing.csv"][0]["measurements"] == 1
    assert rows[0]["logits_sha256"] == mr.digest(runs[KEY]["best"])
    assert all(r["weighted_f1_pct_sd"] is None and r["seed_count"] == 1 for r in one["mask_summary.csv"])
    assert all(r["masked_turns"] == len(runs[KEY]["best"]) for r in rows if r["added_missing_pct"] == 100)
    more = deepcopy(probe)
    more["seed"] = 100
    for r in more["rows"]:
        r["seed"] = 100
        r["drop_pp"] += 2.
    res = history.probe_tables([probe, more])
    assert len(res["mask_seed_means.csv"]) == 56
    assert all(x["drop_pp_sd"] == pytest.approx(2**.5) for x in res["mask_summary.csv"])
    with pytest.raises(ValueError, match="repeated"):
        history.probe_tables([probe, probe])
    more["rows"][5]["mask_sha256"] = "0"*64
    with pytest.raises(ValueError, match="drift"):
        history.probe_tables([probe, more])


def test_mask_digest_is_pinned_to_full_r29_order():
    visible = np.ones((980, 3), dtype=bool)
    rows = []
    for policy, channels, pct, repeat, drop in masks.probes.interventions("iemocap", visible):
        rows.append(dict(policy=policy, channels=channels, pct=pct, repeat=repeat, native="7"*980,
                         mask=masks.probes._bits(drop), logits_sha256="x"*64, **dict.fromkeys(masks.RATES, .5)))
    expected = masks._rows(rows, {}, False)
    assert expected[13]["masked_turns"] == 98 and expected[-1]["masked_turns"] == 882
    rows[13]["mask"] = "0"*980
    with pytest.raises(ValueError, match="order"):
        masks._rows(rows, {}, False)


def test_r29_verified_json_then_authenticated_checkpoint_only(panel, tmp_path, monkeypatch):
    _, rec, data, runs = panel
    mode = "last_hop"
    fit = runs["iemocap", mode, 42]
    key = ("iemocap", mode, 42)
    folder = tmp_path/history._folder(*key)
    folder.mkdir(parents=True)
    model = history.graph.build(mode, False, 42)
    path = folder/"best.pt"
    torch.save(model.state_dict(), path)
    digest = history.sha256_file(path)
    score = fit["history"][0]["dev"]
    epoch = [[i, score["loss"], score["weighted_f1"], score["correct"], 2, 0.0005] for i in (1, 2)]
    pin = (1, digest, mr.digest(score["confusion"]), mr.digest(epoch))
    monkeypatch.setitem(history.R29_REFS, (mode, 42), pin)
    identity = dict(dataset="iemocap", mode=mode, seed=42, initial=mr.initial_hash(model), binding=history.R29_BINDING)
    rows = [dict(r, lr=.0005, steps=[{}, {}]) for r in fit["history"]]
    obj = dict(identity=identity, selected=1, best_sha256=digest, history=rows, best=fit["best"],
               profile=dict(parameters=fit["deployed_params"]))
    source = folder/"result.json"
    source.write_text(json.dumps(obj), encoding="utf8")
    before = source.read_bytes()
    result = history._r29_one(tmp_path, rec, data, CPU, mode, 42)
    assert result["predictions_status"] == "verified_result" and result["checkpoint_status"] == "ok"
    assert source.read_bytes() == before
    source.write_bytes(b"{}")
    recovered = history._r29_one(tmp_path, rec, data, CPU, mode, 42)
    assert recovered["predictions_status"] == "replayed_selected_only" and recovered["best"] == fit["best"]
    path.write_bytes(b"modified")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("untrusted weights"))
    blocked = history._r29_one(tmp_path, rec, data, CPU, mode, 42)
    assert blocked["checkpoint_status"] == "sha256_mismatch" and blocked["best"] is None
