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
    assert len(jobs) == len(set(jobs)) == 50
    assert len(jobs) + len(plan["confirm_seeds"])*(1+plan["top_k"]) == plan["fits"] == 65
    assert plan["fits"] * plan["epochs"] * plan["updates_per_epoch"] == plan["updates"] == 42900
    assert plan["screen_seeds"] == [2026,42]
    # Compare screen means, ignoring single extreme results and the unselected epoch.
    results = {}
    for mode, seed in jobs:
        rate = 0.9 if mode == "baseline" else .55
        if mode == "wd":
            rate = .62 if seed == 2026 else .41
        loss = .9 if mode == "lr_high" else 1.
        results[mode,seed] = dict(selected=1,history=[dict(dev=dict(weighted_f1=rate,loss=loss)), {}])
    assert run.choose(plan,results) == ["lr_high", "decay_06", "decay_10", "decay_late"]
    del results["wd",42]
    with pytest.raises(ValueError,match="incomplete"):
        run.choose(plan,results)


def test_all_candidates_are_distinct_and_matched():
    plan = evidence.recipe(False)
    base = plan["arms"]["baseline"]
    assert not plan["allow_combined_meld"] and plan["test"] == "HOLD"
    assert plan["initialization"] == "fresh_shared_per_seed"
    assert plan["confirm_seeds"] == [100, 2024, 3407] and plan["top_k"] == 4
    settings, changes = set(), []
    for hp in plan["arms"].values():
        delta = {k: v for k, v in hp.items() if base[k] != v}
        changes.append(delta)
        rates = tuple(run.training._rate(hp, e) for e in range(1, 21))
        n = hp["decay_after"]
        assert rates == (hp["lr"],)*n + (hp["tail"],)*(20-n)
        settings.add((rates, hp["dropout"], hp["weight_decay"]))
    assert len(settings) == 25
    assert [sum(len(c) == n for c in changes) for n in (0, 1, 2)] == [1, 16, 8]
    assert all({k: v} in changes for d in changes for k, v in d.items())


def test_expanded_queue_resume_and_report(monkeypatch, tmp_path):
    """Simulate the registered 65 jobs and exercise actual queue, resume, pairing and ZIP logic."""
    from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
    from scripts.runtime.multidag_cl_paper_validation.training import metrics

    plan = evidence.recipe(False)
    rec = dict(r30=plan, synthetic=True, head="test", binding_sha256="0"*64, hold=HOLD.copy(),
               sources={}, supplement_inputs={"stage": "meld"}, seed_list=[42, 100, 2024, 2026, 3407],
               meld=dict(batch_size=32, counts={"dev": [1, 7], "train": [1, 7]}, epochs=20, steps=33))
    paths = resolve_output_paths(output_base=tmp_path, experiment_date="20261227",
                                 experiment_group="merc_meld_tuning_24", batch_id="r30_meld_24")
    assert paths.analysis_root == tmp_path / "20261227/merc_meld_tuning_24/analysis/batches/r30_meld_24"
    paths.runs_root.mkdir(parents=True)
    paths.analysis_root.mkdir(parents=True)
    state = dict(completed=[], pending=None, finalists=[], phase="READY")
    statefile = tmp_path / "state.json"
    score = metrics(list(range(7)), torch.eye(7).tolist(), 7)
    jobs = {}

    def fit(folder, mode, seed, data, record, device, stream):
        assert stream == seed and (mode, seed) not in jobs
        folder.mkdir(parents=True)
        (folder / "result.json").write_text("{}", encoding="utf8")
        step = dict(batch="synthetic", targets=7, loss=1., grad_norm=1., rng_in="a", rng_out="b")
        history = [dict(epoch=e, dev=score, fit=score, seconds=0., reserved_bytes=0,
                        lr=run.training._rate(plan["arms"][mode], e), steps=[step]*33) for e in range(1, 21)]
        jobs[mode, seed] = dict(identity=dict(initial=str(seed)), history=history, selected=1,
                                best_sha256="a"*64, warnings={})

    monkeypatch.setattr(run, "initial_stream", lambda data, opts, seed: seed)
    monkeypatch.setattr(run, "check_bound_sources", lambda _: None)
    monkeypatch.setattr(run.training, "fit", fit)
    monkeypatch.setattr(run.training, "read_result", lambda folder, rec, m, s: jobs[m, s])
    args = (paths, statefile, rec, {}, state, torch.device("cpu"))
    panel = ({"meld": {}}, {})
    assert run.batch(*args, panel, pause=True)["completed"] == 1
    assert run.batch(*args, panel)["completed"] == 65
    assert list(jobs)[:2] == [("baseline", 2026), ("baseline", 42)]
    assert len(state["finalists"]) == 4
    assert all({seed for mode, seed in jobs if mode == m} == set(rec["seed_list"])
               for m in ["baseline", *state["finalists"]])
    target = paths.analysis_root / "r30_meld.zip"
    results = run.batch(*args)
    info = run.report.collect(target, rec, {}, state, results)
    assert (info["fits"], info["epochs"], info["updates"], info["pairs"]) == (65, 1300, 42900, 60)
    with ZipFile(target) as z:
        for table, n in dict(per_seed=65, epochs=1300, classes=455, pairs=60, class_pairs=420,
                             summary=35, paired_summary=32).items():
            assert len(z.read(table + ".csv").splitlines()) == n + 1
        assert all(name.endswith((".csv", ".json", ".txt")) for name in z.namelist())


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
    for wrong in ("0"*64, sha256(b"{}").hexdigest()):
        with pytest.raises(ValueError, match="projection"):
            evidence.prepare(False, tmp_path, wrong)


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
                                 experiment_group="merc_meld_tuning_24",batch_id="r30_meld_24")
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
