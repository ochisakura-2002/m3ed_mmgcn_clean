"""Tiny deterministic Dev records. No dataset, checkpoint or accelerator needed."""
import csv
from hashlib import sha256
import json
from statistics import stdev
from zipfile import ZipFile

import pytest

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_seed_study import bundle as b


@pytest.fixture
def matrix():
    seeds = [42, 2026, 3407]
    rec = dict(hold=HOLD, synthetic=True, plan=b.PLAN, seed_list=seeds,
               modes=list(b.MODES), paired=["shared", "adjacent"], reused={})
    for ds in b.DATASETS:
        rec[ds] = dict(dev_keys=[["d", 0, 0, 0, "first", True]], counts={"dev": [1, 1], "train": [1, 1]},
                       epochs=8, steps=1, sizes=dict.fromkeys(b.MODES, 22),
                       initial={str(s): dict.fromkeys(b.MODES, b.mr.digest(s)) for s in seeds})
    rec["binding_sha256"] = b.mr.digest(rec)
    runs = {}
    for s in seeds:
        runs[str(s)] = {}
        for ds in b.DATASETS:
            modes = runs[str(s)][ds] = {}
            for m in b.MODES:
                # shared minus adjacent gives +100, -100, 0 pp in order.
                good = (s == 42 and m == "shared") or (s == 2026 and m == "adjacent")
                events = []
                classes = b.PLAN[ds]["classes"]
                for epoch in range(1, 9):
                    p = 0 if good and epoch == 1 else 1
                    scores = [[float(i == p) for i in range(classes)]]
                    if epoch == 1:
                        best = scores
                    dev = b.metrics([0], scores, classes)
                    step = dict(batch="batch", targets=1, rng_in="a", rng_out="b", grad_norm=1., loss=.5)
                    events.append(dict(epoch=epoch, lr=b.PLAN["lr"], predicted=[p], dev=dev, fit=dev,
                                       seconds=1, reserved_bytes=0, steps=[step]))
                modes[m] = dict(identity=dict(dataset=ds, seed=s, mode=m, initial=b.mr.digest(s),
                                              binding=rec["binding_sha256"]),
                                history=events, best=best, last=scores, selected=1, warnings={},
                                best_sha256="1"*64, profile=dict(batch_ms=[1., 3.], median_batch_ms=2.,
                                ms_per_utterance=2., repeats=2, warmup_per_batch=1, parameters=11))
    return rec, runs


def test_round_trip_and_paired_sd(matrix, tmp_path):
    rec, runs = matrix
    path = tmp_path/"evidence.zip"
    digest = b.write(path, rec, runs, {"ok": True}, [])
    assert b.write(path, rec, runs, {"ok": True}, []) == digest
    assert b.verify(path, digest)["completed"] == 3*2*21
    with ZipFile(path) as archive:
        for s in runs:
            assert json.loads(archive.read("runs/"+s+".json")) == runs[s]
        focus = list(csv.DictReader(archive.read("seed2026.csv").decode("utf-8-sig").splitlines()))
        assert len(focus) == 42 and {r["seed"] for r in focus} == {"2026"}
        a = json.loads(archive.read("analysis.json"))
    row = next(r for r in a["summary"] if r["mode"] == "shared")
    assert row["n_seeds"] == 3
    assert row["weighted_f1_pct_mean"] == pytest.approx(100/3)
    assert row["weighted_f1_pct_sd"] == pytest.approx(stdev([100., 0., 0.]))
    assert row["last_five_pct_mean"] == row["e8_pct_mean"] == 0
    assert row["drop_to_last_pp_mean"] == row["weighted_f1_pct_mean"]
    assert row["train_seconds_mean"] == 8
    assert len(a["paired"]) == 2*26 and len(a["paired_per_seed"]) == 3*2*26
    p = next(x for x in a["paired"] if x["right"] == "adjacent")
    assert p["wins"] == p["ties"] == p["losses"] == 1
    assert p["weighted_f1_pp_mean"] == 0 and p["weighted_f1_pp_sd"] == 100
    assert [r["weighted_f1_pp"] for r in a["paired_per_seed"]
            if r["dataset"] == "meld" and r["right"] == "adjacent"] == [100, -100, 0]
    with pytest.raises(ValueError, match="overwrite"):
        b.write(path, rec, runs, {}, ["different"])
    assert b.sha256_file(path) == digest


def test_recomputed_csv_is_checked_even_after_rehash(matrix, tmp_path):
    path = tmp_path/"study.zip"
    b.write(path, *matrix, {}, [])
    with ZipFile(path) as archive:
        items = {n: archive.read(n) for n in archive.namelist() if n != "manifest.json"}
    items["paired.csv"] += b"extra"
    with ZipFile(path, "w") as out:
        for k, v in items.items():
            out.writestr(k, v)
        out.writestr("manifest.json", b.encode({k: sha256(v).hexdigest() for k, v in items.items()}))
    with pytest.raises(ValueError, match="recomputed"):
        b.verify(path, b.sha256_file(path))


def test_incomplete_or_misaligned_inputs(matrix, tmp_path):
    rec, runs = matrix
    path = tmp_path/"bad.zip"
    r = runs["2026"]["meld"]["adjacent"]
    for target, key, invalid, message in [
        (runs, "42", {}, "dataset coverage"),
        (runs["42"], "meld", {}, "mode coverage"),
        (r["identity"], "seed", 42, "identity"),
        (r["history"][0]["steps"][0], "rng_in", "altered", "unpaired"),
        (r["history"][3]["dev"], "weighted_f1", .91, "metrics"),
        (r, "best", r["last"], "endpoint"),
    ]:
        previous, target[key] = target[key], invalid
        with pytest.raises(ValueError, match=message):
            b.write(path, rec, runs, {}, [])
        target[key] = previous
    assert not path.exists()
    rec["synthetic"] = False
    del rec["binding_sha256"]
    rec["binding_sha256"] = b.mr.digest(rec)
    with pytest.raises(ValueError, match="seed coverage"):
        b.write(path, rec, runs, {}, [])


def test_reused_run_keeps_old_identity_and_full_digest(matrix):
    rec, runs = matrix
    rec["synthetic"] = False
    run = runs["2026"]["meld"]["shared"]
    run["identity"]["binding"] = "old"
    rec["reused"]["meld"] = {"shared": b.mr.digest(run)}
    assert b._run(rec, 2026, "meld", "shared", run, run["history"])["origin"] == "R18"
    run["warnings"]["1"] = ["changed"]
    with pytest.raises(ValueError, match="R18 record"):
        b._run(rec, 2026, "meld", "shared", run, run["history"])


def test_single_seed_has_no_sample_sd():
    assert b._stats([{"x": 3}], ["x"]) == {"n_seeds": 1, "x_mean": 3, "x_sd": None}
