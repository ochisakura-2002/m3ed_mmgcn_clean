"""Synthetic checks of the R49 inventory, history gates and staged Dev scheduling."""
from collections import defaultdict
from importlib import import_module
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import RAW
from scripts.runtime.multidag_cl_paper_validation import training
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS
from scripts.runtime.multidag_cl_r37 import report as past
from scripts.runtime.multidag_cl_r49 import reproduce, switch
from scripts.runtime.multidag_cl_seed_study import models


@pytest.fixture
def kit(monkeypatch):
    # The portable evaluation scripts also run together outside the repository.
    # Bind their sibling imports only while exercising that interface.
    modules = {}
    for name in ("reproduce", "tables", "history_check", "inputs49", "switch", "run49"):
        module = import_module("scripts.runtime.multidag_cl_r49." + name)
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield SimpleNamespace(**modules)
    finally:
        torch.set_num_threads(threads)


def refs(kit):
    out = []
    for ds in reproduce.LABELS:
        for seed in reproduce.SEEDS:
            for rule in ("S", "M"):
                origin, path = kit.history_check.job_path(ds, rule, seed)
                out.append(dict(dataset=ds, seed=str(seed), train_rule=rule, origin=origin,
                                mode="no_prototype" if rule == "S" else "np_adjacent_matched",
                                expected_location=path, selected_epoch="1", population_sha256="synthetic",
                                best_pt_sha256="", historical_prediction_sha256=""))
    return out


def synthetic_dev(ds):
    """Build small variable-length dialogues through the original Dev collator."""
    mel = ds == "meld"
    gen = torch.Generator().manual_seed(3407)
    dims = DIMS if mel else RAW
    samples = []
    for i, n in enumerate((8, 5, 2)):
        features = {k if mel else k + "_features": torch.randn(n, dims[v], generator=gen)
                    for k, v in (("audio", "A"), ("text", "T"), ("visual", "V"))}
        speakers = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1][:n])
        if mel:
            features.update(id=i, speakers=speakers)
        else:
            features.update(dialogue_id=i, speaker_ids_int=speakers, utterance_ids=list(range(n)), split="dev")
        samples.append(dict(features, labels=torch.arange(n) % len(reproduce.LABELS[ds.upper()])))
    rec = {ds: dict(batch_size=16, counts=dict(dev=[3, 15])),
           "tape": dict(dev={"1": [dict(dialogue_ids=[0, 1, 2])]})}
    data = {"dev": samples}
    rec[ds]["dev_keys"] = training.population(ds, data, rec)
    turns = past.population(rec, {ds: data}, ds)
    args = [x for _, x, _ in training.batches(ds, data, rec, "cpu", "dev")]
    return turns, args


@pytest.mark.parametrize("ds", reproduce.LABELS)
@pytest.mark.parametrize("rule", ("S", "M"))
def test_driver(kit, ds, rule, tmp_path):
    r, tables = kit.run49, kit.tables
    turns, batches = synthetic_dev(ds.lower())
    source = next(t for t in refs(kit) if t["dataset"] == ds and t["train_rule"] == rule)
    net = models.build("no_prototype" if rule == "S" else "adjacent_matched", ds == "MELD", 42)
    path = tmp_path / source["expected_location"]
    path.parent.mkdir(parents=True)
    torch.save(net.state_dict(), path)
    source["best_pt_sha256"] = tables.sha(path.read_bytes())
    ref, = r.inventory(tmp_path, [source], False)
    assert ref["file_check"] == "PASS" and ref["companion"].startswith("missing")
    model = r.model_for(tmp_path, ref, "cpu")
    pred = np.argmax(switch.native(model, batches), axis=1).tolist()
    y = [row["true_id"] for row, _ in turns]
    ref.update(n=len(y), expected_native_wf1_pct=0,
               expected_native_correct=sum(a == b for a, b in zip(pred, y)),
               historical_prediction_sha256=tables.sha(bytes(pred)))
    idx = defaultdict(list)
    dialogs = []
    for i, (item, last) in enumerate(turns):
        j = item["turn"]
        group = "opening" if not j else "later_first" if last is None else "consecutive" if last == j - 1 else "return"
        idx[group].append(i)
        dialogs.append("d" + item["dialogue_id"][1:])
    meta = dict(y=y, dialogues=dialogs, idx=idx, identity=ref["population_sha256"])
    ref["expected_native_wf1_pct"] = tables.compare(ds, meta, pred, ref)["wf1_pct"]
    cache = {}
    for step in ("P0", "P1", "P2"):
        cells, groups = r.evaluate(step, tmp_path, ref, (meta, batches), cache, "cpu")
        assert sum(c["count"] for c in cells) == len(y) * (2 if step == "P2" else 1)
        if step == "P1":
            assert ref["opening_differences"] == 0 and groups[0]["stratum"] == "opening"
        if step == "P2":
            assert ref["targets"] == len(idx["return"]) and groups[0]["n"] == ref["targets"]

    for changed in (dict(historical_prediction_sha256="invalid"),
                    dict(expected_native_correct=ref["expected_native_correct"] + 1),
                    dict(expected_native_wf1_pct=ref["expected_native_wf1_pct"] + .001)):
        failed_cache = {}
        with pytest.raises(ValueError, match="historical_replay"):
            r.evaluate("P0", tmp_path, {**ref, **changed}, (meta, batches), failed_cache, "cpu")
        assert not failed_cache
    # When a historical aggregate ZIP is unavailable, both pins remain mandatory.
    metric_pin = tables.sha(f"{ref['expected_native_correct']}|{ref['expected_native_wf1_pct']:.8f}".encode())
    fallback = dict(ref, native_pin=metric_pin, expected_native_correct="", expected_native_wf1_pct="")
    r.evaluate("P0", tmp_path, fallback, (meta, batches), {}, "cpu")
    assert fallback["native_error_pp"] is None and fallback["prediction_match"]
    for update in (dict(native_pin="invalid"), dict(native_pin=""), dict(historical_prediction_sha256="bad")):
        rejected = {}
        with pytest.raises(ValueError, match="native_"):
            r.evaluate("P0", tmp_path, {**fallback, **update}, (meta, batches), rejected, "cpu")
        assert not rejected
    with path.open("ab") as f:
        f.write(b"!")
    assert r.inventory(tmp_path, [source], False)[0]["file_check"] == "weight_sha256_mismatch"
    with pytest.raises(ValueError, match="checkpoint_changed"):
        r.model_for(tmp_path, ref, "cpu")


def test_missing(kit, tmp_path):
    r = kit.run49
    ledger = r.inventory(tmp_path, refs(kit), False)
    assert len(ledger) == 20 and all(v["file_check"] == "file_missing" for v in ledger)
    audit = {}
    r.execute(tmp_path, ledger, {}, [], audit, [], [])
    assert "blocked" in audit and all(v["P0"] != r.OK for v in ledger)


def test_control_flow(kit, monkeypatch, tmp_path):
    r = kit.run49
    ledger = r.inventory(tmp_path, refs(kit), False)
    for entry in ledger[1:]:
        entry["file_check"] = r.OK
    monkeypatch.setattr(r, "check_source", lambda root: 0)
    monkeypatch.setattr(r, "receipt", lambda *x: None)
    monkeypatch.setattr(r, "prepare", lambda *x: ({}, []))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for backend, attr in ((torch.backends.cuda.matmul, "allow_tf32"), (torch.backends.cudnn, "allow_tf32"),
                          (torch.backends.cudnn, "deterministic"), (torch.backends.cudnn, "benchmark")):
        monkeypatch.setattr(backend, attr, getattr(backend, attr))

    def fake(step, root, row, *x):
        if (step, row["dataset"], row["train_rule"], row["seed"]) in (
                ("P0", "IEMOCAP", "S", "100"), ("P1", "MELD", "M", "42")):
            raise ValueError("bad_stage")
        return [], []

    monkeypatch.setattr(r, "evaluate", fake)
    events = []
    r.execute(tmp_path, ledger, {}, events, {}, [], [])
    assert [sum(v[k] == r.OK for v in ledger) for k in ("file_check", "P0", "P1", "P2")] == [19, 18, 17, 17]
    seq = [(e["stage"], e["dataset"]) for e in events]
    assert sorted(seq) == seq
    assert ledger[2]["P1"] == "requires_P0" and ledger[11]["P2"] == "requires_P1"


def test_labels_and_dev_order(kit):
    for dataset, labels in reproduce.LABELS.items():
        ds = dataset.lower()
        assert tuple(past.LABELS[ds]) == labels
        population, args = synthetic_dev(ds)
        assert len(population) == 15
        state = models.build("no_prototype", ds == "meld", 42).state_dict()
        net = switch.build(ds, "S", 42, state, "cpu")
        assert len(switch.native(net, args)) == 15


def test_no_dialogue_duplicates(kit):
    tr = {"id": 0, "speakers": torch.tensor([0, 1]), "labels": torch.zeros(2),
          "text": torch.ones(2), "audio": torch.zeros(2), "visual": torch.ones(2)}
    with pytest.raises(ValueError, match="duplicate_id"):
        kit.inputs49.split_audit("MELD", dict(train=[tr, tr], dev=[]), {})


def test_source_pins(kit, monkeypatch, tmp_path):
    r = kit.run49
    base = tmp_path / r.WORK
    base.mkdir()
    files = {"__init__.py": b"", "example.py": b"value = 1\n"}
    for name, content in files.items():
        (base / name).write_bytes(content)
    plan = dict(source_files={name: kit.tables.sha(b) for name, b in files.items()},
                base_revision=r.REV, test_policy="HOLD", fits=0, updates=0)
    raw = json.dumps(plan).encode()
    (tmp_path / "plan.json").write_bytes(raw)
    monkeypatch.setattr(r, "HERE", tmp_path)
    monkeypatch.setattr(r, "PLAN_SHA", kit.tables.sha(raw))
    assert r.check_source(tmp_path) == len(files)
    (base / "__init__.py").write_bytes(b"# unexpected\n")
    with pytest.raises(ValueError, match="empty_init_mismatch"):
        r.check_source(tmp_path)
    (tmp_path / "plan.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="wrong_plan"):
        r.check_source(tmp_path)
