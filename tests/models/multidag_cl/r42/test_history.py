"""Only synthetic Train/Dev and fake archive bytes. No historical file required."""
from copy import deepcopy
from statistics import mean

import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_r37 import report
from scripts.runtime.multidag_cl_r42 import history

CPU = torch.device("cpu")
KEY = ("meld", "no_prototype", 42)


@pytest.fixture(scope="module")
def panel():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        meld, info = history.mr.synthetic()
        info.update(batch_size=3, epochs=2, population={k: history.mr.population(v) for k, v in meld.items()})
        rec = dict(synthetic=True, hold=HOLD.copy(), seed_list=[42, 100], plan=history.PLAN, meld=info,
                   supplement_inputs=dict(stage="meld", meld=dict(status="SYNTHETIC")))
        info["dev_keys"] = history.validation.population("meld", meld, rec)
        data = dict(meld=meld, iemocap={"train": [], "dev": []})
        yield rec, data
    finally:
        torch.set_num_threads(threads)


def test_synthetic_report_has_no_archive_or_optimization(panel, monkeypatch):
    rec, data = panel
    before = history.mr.digest(rec)
    monkeypatch.setattr(history, "_read", lambda *a: pytest.fail("no archive reads"))
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("no weights"))
    runs = history.load(rec, data, CPU)
    assert set(runs) == {KEY, ("meld", "no_prototype", 100)}
    assert all(r["selected"] == 1 and r["origin"] == "synthetic" for r in runs.values())
    turns = report.population(rec, data, "meld")
    tables = report.basic_tables(runs, {"meld": turns})
    assert len(tables["selected.csv"]) == 2 and len(tables["epochs.csv"]) == 4
    assert all(row["updates"] == 0 and row["train_ce"] > 0 for row in tables["epochs.csv"])
    assert len(tables["predictions.csv"]) == len(turns)*2
    assert all(r["status"] == r["checkpoint_status"] == "synthetic" for r in tables["manifest.csv"])
    assert history.mr.digest(rec) == before


def test_scope_and_projection_checked_before_archive(panel, monkeypatch):
    rec, data = panel
    monkeypatch.setattr(history, "_read", lambda *a: pytest.fail("unchecked input"))
    with pytest.raises(ValueError, match="HOLD"):
        history.load(dict(rec, hold=dict(HOLD, test_loader_built=1)), data, CPU)
    with pytest.raises(ValueError, match="Train/Dev"):
        history.load(rec, dict(data, meld=dict(data["meld"], extra=[])), CPU)
    with pytest.raises(ValueError, match="seed panel"):
        history.load(dict(rec, synthetic=False), data, CPU)
    with pytest.raises(ValueError, match="projection"):
        history.load(dict(rec, synthetic=False, seed_list=list(history.SEEDS)), data, CPU)
    for split in ("train", "dev"):
        wrong = dict(data["meld"])
        wrong[split] = wrong[split][::-1]
        with pytest.raises(ValueError, match="population"):
            history.load(rec, dict(data, meld=wrong), CPU)


def test_reject_tampered_archive_before_opening(tmp_path, monkeypatch):
    path = tmp_path / "mock.zip"
    path.write_bytes(b"not authenticated")
    monkeypatch.setattr(history, "ZipFile", lambda *a: pytest.fail("archive opened before digest"))
    with pytest.raises(ValueError, match="SHA-256"):
        history._read({}, path)
    assert path.read_bytes() == b"not authenticated"


def test_selected_and_all_epoch_records_are_bound_to_pins(panel, monkeypatch):
    rec, data = panel
    sim = history.load(rec, data, CPU)[KEY]
    rec = deepcopy(rec)
    rec.update(head="mock", binding_sha256="bound", paired=[history.MODE])
    rec["meld"].update(initial={"42": {history.MODE: "start"}}, sizes={history.MODE: 100}, steps=1)
    item = dict(selected=1, identity=dict(dataset="meld", mode=history.MODE, seed=42, binding="bound",
                                         initial="start"), warnings=[], best_sha256="weight",
                best=sim["best"], last=sim["last"], history=deepcopy(sim["history"]),
                profile=dict(batch_ms=[1.], median_batch_ms=1., ms_per_utterance=1./len(sim["best"]),
                             repeats=1, parameters=90))
    for row in item["history"]:
        row.update(seconds=0., reserved_bytes=0, steps=[dict(targets=row["fit"]["n"], batch="b",
                                                            rng_in="x", rng_out="y")])
    runs = {history.MODE: item, "shared": {"history": deepcopy(item["history"])}}
    dev = item["history"][0]["dev"]
    w = 100*dev["weighted_f1"]
    pin = (1, dev["correct"], w, 100*dev["accuracy"], 100*dev["macro_f1"], w, w, 100*mean(dev["recall"]),
           "weight", history.mr.digest(item))
    monkeypatch.setitem(history.REFS, 42, pin)
    accepted = history._one(rec, 42, runs)
    assert accepted["history"] == item["history"] and accepted["origin"] == "R19"
    assert accepted["checkpoint_status"] == "archived_R37_ok"
    assert accepted["predictions_status"] == "verified_result"
    bad = deepcopy(runs)
    bad[history.MODE]["selected"] = 2
    with pytest.raises(ValueError, match="selection"):
        history._one(rec, 42, bad)
    bad = deepcopy(runs)
    bad[history.MODE]["history"][-1]["predicted"][0] = 99
    with pytest.raises(ValueError, match="invalid label"):
        history._one(rec, 42, bad)
    bad = deepcopy(runs)
    bad[history.MODE]["history"][0]["steps"][0]["rng_in"] = "different"
    with pytest.raises(ValueError, match="unpaired"):
        history._one(rec, 42, bad)
    bad = deepcopy(runs)
    bad[history.MODE]["best_sha256"] = "wrong"
    with pytest.raises(ValueError, match="R37 identity"):
        history._one(rec, 42, bad)
    monkeypatch.setitem(history.REFS, 42, (2, *pin[1:]))
    with pytest.raises(ValueError, match="table 05"):
        history._one(rec, 42, runs)
