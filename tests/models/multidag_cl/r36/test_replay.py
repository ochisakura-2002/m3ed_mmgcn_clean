"""Generate an authentic R35 package layout with made-up CPU scores and no model files."""
from hashlib import sha256
import json

import pytest
import torch

from scripts.runtime.multidag_cl_r36 import replay
from scripts.workflows.benchmarks import run_merc_r35 as old
from utils.output_paths import resolve_output_paths


def make_archive(base, data):
    paths = resolve_output_paths(output_base=base, experiment_date="20261231",
                                 experiment_group="merc_r35", batch_id="r35_meld")
    labels, shared = data[3:]
    seeds = sorted(shared)
    cfg = dict(old.recipe(), epochs=2, seeds=seeds, fits=6, updates_per_epoch=2, updates=24)
    rec = dict(plan=cfg, hold=old.HOLD, synthetic=True, sources={}, head="synthetic")
    checks = dict(updates=0)
    binding = sha256(old.bundle.as_json(rec)).hexdigest()
    state = dict(phase="ARCHIVED", binding=binding, completed={}, failures=[])
    records = {}
    rng = torch.Generator().manual_seed(438)
    for mode in cfg["modes"]:
        for seed in seeds:
            job = f"{mode}_{seed}"
            identity = dict(binding=binding, mode=mode, seed=seed, synthetic=True)
            scores = [torch.randn(len(labels), 7, generator=rng).tolist() for _ in range(2)]
            history = [dict(epoch=i, steps=2, loss=1., lr=.02, head_lr=.04,
                            **old.training.endpoint(z, labels)) for i, z in enumerate(scores, 1)]
            selected = old.training.select(history)
            item = dict(identity=identity, selected=selected, history=history, parameters=123, peak_reserved=0,
                        best=scores[selected-1], last=scores[-1], best_sha256=sha256(job.encode()).hexdigest())
            path = paths.runs_root / job / "result.json"
            path.parent.mkdir(parents=True)
            old.durable_json(path, item)
            state["completed"][job] = old.sha256_file(path)
            records[mode, seed] = item
    info = old.pack(paths.analysis_root / "r35_meld.zip", rec, checks, state, records, data)
    state["sha256"] = info["sha256"]
    paths.manifest_root.mkdir(parents=True)
    for name, value in (("receipt", rec), ("state", state), ("preflight", checks)):
        old.durable_json(paths.manifest_root / (name+".json"), value)
    return paths


@pytest.fixture
def case(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        labels = torch.arange(15) % 7
        rng = torch.Generator().manual_seed(119)
        shared = {s: torch.randn(15, 7, generator=rng) for s in (42, 100)}
        data = [], [], labels, labels, shared
        yield make_archive(tmp_path, data), data
    finally:
        torch.set_num_threads(previous)


def test_replay_all_tables_and_no_writes(case):
    paths, data = case

    def hashes():
        return {p: old.sha256_file(p) for p in paths.experiment_root.rglob("*") if p.is_file()}

    before = hashes()
    records, proof = replay.load(paths, data, tiny=True)
    assert set(records) == {(m, s) for m in old.text.MODES for s in (42, 100)}
    assert proof["fits"] == 6 and proof["matrices"] == 36 and proof["tables"] == 14
    assert proof["forwards"] == proof["updates"] == 0
    assert "scores" not in json.dumps(proof) and "best" not in json.dumps(proof)
    assert hashes() == before
    with pytest.raises(ValueError, match="outer ZIP checksum"):
        replay.load(paths, data)


@pytest.mark.parametrize("fault", ["missing", "digest", "receipt", "ledger", "zip"])
def test_missing_or_drift(case, fault):
    paths, data = case
    score = paths.runs_root / "prefix_100" / "result.json"
    if fault == "missing":
        score.unlink()
    elif fault == "digest":
        score.write_bytes(score.read_bytes()+b" ")
    elif fault == "receipt":
        old.durable_json(paths.manifest_root / "receipt.json", {})
    elif fault == "ledger":
        path = paths.manifest_root / "state.json"
        old.durable_json(path, dict(json.loads(path.read_bytes()), binding="different"))
    else:
        (paths.analysis_root / "r35_meld.zip").unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="R35"):
        replay.load(paths, data, tiny=True)


@pytest.mark.parametrize("key,field", [("per_seed.csv", "dev_ce"), ("confusion.csv", "count")])
def test_reject_last_endpoint_drift(case, monkeypatch, key, field):
    tables = replay.analysis.tables
    calls = []

    def drift(*args, **kwargs):
        output = tables(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            output[key][-1][field] += 1
        return output

    monkeypatch.setattr(replay.analysis, "tables", drift)
    with pytest.raises(ValueError, match="R35 replay mismatch: last_" + key):
        replay.load(*case, tiny=True)
