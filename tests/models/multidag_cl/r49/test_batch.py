"""The public R49 code has no result files. Check staging, isolation and partial returns."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.workflows.benchmarks import run_merc_r49 as batch


def test_additions_only():
    allow = ["A\t"+name for name in (*batch.SOURCES, *batch.TESTS)]
    batch.additions(allow)
    for bad in (allow[:-1], [*allow, "M\tmodels/old.py"], [*allow, "A\toutputs/weights.pt"],
                ["M"+allow[0][1:], *allow[1:]], [*allow, allow[-1]]):
        with pytest.raises(ValueError):
            batch.additions(bad)


def test_frozen_before_after(tmp_path, monkeypatch):
    p = tmp_path / "selected.pt"
    p.write_bytes(b"synthetic")
    monkeypatch.setattr(batch, "FROZEN", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()})
    snap = batch.fingerprint(tmp_path)
    assert snap == batch.FROZEN
    assert batch.frozen_report(snap, batch.fingerprint(tmp_path))["status"] == "PASS"
    p.write_bytes(b"different")
    assert batch.frozen_report(snap, batch.fingerprint(tmp_path))["status"] == "CHANGED"
    absent = batch.fingerprint(tmp_path/"absent")
    assert batch.frozen_report(absent, absent)["status"] == "UNVERIFIED"
    assert p.read_bytes() == b"different"


def test_portable_missing_returns(tmp_path):
    work = tmp_path/"kit"
    sources = {k: hashlib.sha256((batch.ROOT/k).read_bytes()).hexdigest() for k in batch.SOURCES}
    rec = dict(head="a"*40, sources=sources)
    batch.stage(batch.ROOT, work, rec)
    assert {p.name for p in work.iterdir()} == {Path(k).name for k in sources} | {"git_receipt.json"}
    with pytest.raises(ValueError):
        batch.stage(batch.ROOT, work, rec)
    # Standalone runtime imports and output checks, no model or real archive access.
    code = """
import sys
from pathlib import Path
import run49 as r
root=Path.cwd()
plan=r.load_plan(root/'plan.json')
status=r.prepare_history(root,root/'no_repositories',plan)
assert set(status.values())=={'missing_archive'}
refs=r.read(root/'checkpoints.csv')
r.apply_pins(refs,plan)
rows=r.inventory(root,refs,False)
assert len(rows)==20 and all(i['file_check']=='file_missing' for i in rows)
dest=root.parent/'r49_supplement'
dest.mkdir()
r.finish(dest, rows, {'history':status}, {'offline':False}, [], [], [])
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=work, check=True)
    missing = batch.frozen_report(batch.FROZEN, batch.FROZEN)
    info = batch.collect(tmp_path, tmp_path/"absent.zip", 1, 0, missing)
    assert not info["complete"] and info["R49"] == "PARTIAL" and info["R37"] == "FAILED"
    with ZipFile(tmp_path/"R37_R49_return.zip") as z:
        assert z.testzip() is None and "r49_supplement.zip" in z.namelist()
        assert json.loads(z.read("frozen_check.json"))["status"] == "PASS"
        assert not any(k.endswith((".pt", ".pkl", ".npz")) for k in z.namelist())
    with pytest.raises(FileExistsError):
        batch.collect(tmp_path, tmp_path/"missing.zip", 1, 1, missing)


def test_worker_continues_after_r37_failure(tmp_path, monkeypatch):
    calls = []
    record = dict(head="b"*40)
    monkeypatch.setattr(batch, "guard", lambda head: record)
    monkeypatch.setattr(batch, "stage", lambda *args: None)
    monkeypatch.setattr(batch, "fingerprint", lambda p: batch.FROZEN)

    def run(cmd, env):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if len(calls)==1 else 0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        batch.worker(record["head"], "r49_abcdefgh", tmp_path, record)
    assert exc.value.code == 3 and len(calls) == 2
    assert "fusion" in calls[0] and any(p.endswith("run49.py") for p in calls[1])
    with ZipFile(tmp_path/"R37_R49_return.zip") as z:
        assert json.loads(z.read("status.json"))["R49"] == "VERIFICATION_FAILED"


def test_r37_only_changes_destination(tmp_path, monkeypatch):
    import torch
    from scripts.runtime.multidag_cl_r37_meld import protocol
    from scripts.workflows.benchmarks import run_merc_r37_meld
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda yes: None)
    monkeypatch.setattr(protocol, "receipt", lambda head: {"head": head})
    monkeypatch.setattr(protocol, "inputs", lambda old: "checked")
    run = tmp_path/"new"
    run.mkdir()

    def record(dest, old36, old35, rec, inputs):
        assert dest.analysis_root == dest.experiment_root == run
        assert old36.analysis_root.name == "r36_meld" and old35.analysis_root.name == "r35_meld"
        assert rec["head"] == "c"*40 and inputs == "checked"
        return dict(fits=0, updates=0, forwards=0, sha256="mock")

    monkeypatch.setattr(run_merc_r37_meld, "execute", record)
    batch.fusion("c"*40, run)
    (run/"r37_meld.zip").write_bytes(b"old")
    with pytest.raises(ValueError, match="existing"):
        batch.fusion("c"*40, run)
