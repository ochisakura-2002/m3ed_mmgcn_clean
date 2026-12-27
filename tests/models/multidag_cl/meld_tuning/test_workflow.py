"""Tests for the R30 queue, input restrictions and collection. No real datasets."""
from hashlib import sha256
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_meld_tuning import evidence
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.workflows.benchmarks import run_merc_meld_tuning as run
from utils.output_paths import resolve_output_paths


def test_design_and_rank():
    plan = evidence.recipe(False)
    jobs = run.screen_order(plan)
    assert len(jobs) == len(set(jobs)) == 16
    assert len(jobs) + len(plan["confirm_seeds"])*(1+plan["top_k"]) == plan["fits"] == 25
    assert plan["fits"] * plan["epochs"] * plan["updates_per_epoch"] == plan["updates"] == 16500
    assert plan["screen_seeds"] == [2026,42]
    # Compare screen means, ignoring single extreme results and the unselected epoch.
    results = {}
    for mode, seed in jobs:
        rate = 0.9 if mode == "baseline" else .55
        if mode == "wd":
            rate = .62 if seed == 2026 else .41
        loss = .9 if mode == "lr_high" else 1.
        results[mode,seed] = dict(selected=1,history=[dict(dev=dict(weighted_f1=rate,loss=loss)), {}])
    assert run.choose(plan,results) == ["lr_high","decay_late"]
    del results["wd",42]
    with pytest.raises(ValueError,match="incomplete"):
        run.choose(plan,results)


def test_stage_is_immutable(tmp_path):
    src, dst = tmp_path/"source", tmp_path/"dest"
    src.write_bytes(b"synthetic")
    digest = sha256(src.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        evidence.stage_file(src,dst,"0"*64,64)
    assert not dst.exists()
    evidence.stage_file(src,dst,digest,64)
    evidence.stage_file(src,dst,digest,64)
    dst.chmod(0o600)
    dst.write_bytes(b"mismatch")
    with pytest.raises(ValueError,match="existing"):
        evidence.stage_file(src,dst,digest,64)
    assert dst.read_bytes() == b"mismatch"


def test_projection_required_before_any_model_or_archive(tmp_path,monkeypatch):
    monkeypatch.setattr(evidence, "ROOT", tmp_path/"repo")
    monkeypatch.setattr(evidence, "PARENT", tmp_path/"original")
    plan = run.evidence.CONFIG
    path = tmp_path/"repo"/plan
    path.parent.mkdir(parents=True)
    path.write_bytes((run.ROOT/plan).read_bytes())
    monkeypatch.setattr(evidence, "stage", lambda:pytest.fail("attempted to stage without approval"))
    with pytest.raises(ValueError,match="projection"):
        evidence.prepare(False,tmp_path,None)
    directory = tmp_path/"data/MELD/r29_train_dev_v1"
    directory.mkdir(parents=True)
    (directory/"manifest.json").write_text("{}")
    with pytest.raises(ValueError,match="projection"):
        evidence.prepare(False,tmp_path,"0"*64)


def test_reject_different_seed_tape_or_baseline_predictions():
    checks = {"r19":{"42":dict(epoch=2, logits_sha256=mr.digest([[.2]]))}}
    ref = dict(selected=2,best=[[.2]],identity={"initial":"a"},history=[])
    run.paired_check("baseline",42,ref,None,checks,False)
    with pytest.raises(ValueError,match="R19"):
        run.paired_check("baseline",42,dict(ref,best=[[.21]]),None,checks,False)
    with pytest.raises(ValueError,match="unpaired"):
        run.paired_check("wd",42,dict(ref,identity={"initial":"b"}),ref,checks,False)


def test_cpu_resume_and_return(tmp_path,monkeypatch):
    paths = resolve_output_paths(output_base=tmp_path, experiment_date="20261227",
                                 experiment_group="merc_meld_tuning",batch_id="r30_meld")
    monkeypatch.setattr(run,"paths_for",lambda args:paths)
    cpu = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(cpu)

    def call(action, pause=False):
        return run.workflow(SimpleNamespace(action=action,synthetic_dir=tmp_path,projection_sha=None,
                                            candidate_head=None,stop_after_one=pause))
    try:
        assert call("preflight")["updates"] == 0
        assert call("run",True)["completed"] == 1
        with pytest.raises(ValueError,match="resume"):
            call("collect")
        assert call("resume")["phase"] == "COMPLETE"
        result = call("collect")
        assert result["synthetic"] and result["fits"] == 3 and result["updates"] == 12
        assert call("collect") == result
        assert call("status")["phase"] == "ARCHIVED"
        with ZipFile(result["archive"]) as z:
            assert len(z.namelist()) == 15
            assert json.loads(z.read("report.json"))["hold"]["test_policy"] == "HOLD"
            assert not any(k.endswith((".pt",".npz",".pkl")) for k in z.namelist())
        (paths.manifest_root/"preflight.json").write_bytes(b"{}")
        with pytest.raises(ValueError,match="receipt"):
            call("resume")
    finally:
        checkpoint.restore(rng,cpu)
        torch.set_num_threads(threads)


def test_private_export_is_separate_and_fail_closed(tmp_path, monkeypatch):
    from scripts.runtime.multidag_cl_meld_tuning import export_frozen as export
    assert export.FROZEN == evidence.FROZEN
    root = tmp_path / "original"
    folder = root / export.SOURCE
    folder.mkdir(parents=True)
    names = ("best_model.pt", "deploy_state_dict.pt", "meld_shared_E16.pt")
    ref = {"files": {k:sha256(k.encode()).hexdigest() for k in names}}
    (folder / "receipt.json").write_text(json.dumps(ref))
    for k in names:
        (folder / k).write_bytes(k.encode())
    with pytest.raises(SystemExit, match="receipt"):
        export.export(root)
    monkeypatch.setattr(export, "FROZEN", mr.digest(ref))
    (folder / names[-1]).write_bytes(b"bad")
    with pytest.raises(SystemExit, match="SHA256"):
        export.export(root)
    assert not (root / "outputs/20261227").exists()
    (folder / names[-1]).write_bytes(names[-1].encode())
    path = export.export(root)
    assert path.with_suffix(".zip.sha256").read_text().split()[0] == sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as package:
        assert set(package.namelist()) == set(names) | {"receipt.json", "transfer.json"}
        assert json.loads(package.read("transfer.json"))["source"] == str(folder)
    assert export.export(root) != path
