"""Train/Dev-only R31 regression and queue tests. No external data or model files."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_meld_tuning import evidence, r31, training
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.runtime.multidag_cl_paper_validation.training import metrics
from scripts.workflows.benchmarks import run_merc_meld_tuning as run
from utils.output_paths import resolve_output_paths


def test_registered_control_and_interventions(tmp_path, monkeypatch):
    old = evidence.recipe(False)
    plan = evidence.recipe(False, local=True)
    assert plan["control"] == "lr_low" and plan["initialization"] == "fresh_shared_per_seed"
    assert plan["test"] == "HOLD" and plan["allow_combined_meld"] is False
    assert plan["screen_seeds"] == [2026, 42] and plan["confirm_seeds"] == [100, 2024, 3407]
    assert plan["top_k"] == 2 and plan["selection"] == old["selection"] and plan["rank"] == old["rank"]
    settings = dict(baseline=(0., 0.), W15=(.15, 0.), W30=(.30, 0.), M25=(0., .25), M50=(0., .50))
    assert plan["arms"] == {k: dict(old["arms"]["lr_low"], beta=b, mix=m) for k, (b, m) in settings.items()}
    assert [training._rate(plan["arms"]["baseline"], i) for i in range(1, 21)] == [.00035]*8 + [.00005]*12
    assert [plan["control_reference"][str(s)]["epoch"] for s in [2026, 42, 100, 2024, 3407]] == [8, 14, 12, 9, 19]
    cfg = tmp_path / r31.CONFIG
    cfg.parent.mkdir(parents=True)
    cfg.write_bytes((r31.ROOT/r31.CONFIG).read_bytes().replace(b"beta: 0.15", b"beta: 0.25"))
    monkeypatch.setattr(r31, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="plan drift"):
        evidence.recipe(False, local=True)


def test_train_histogram_no_dev_or_padding():
    rows = [{"labels": torch.tensor([3, 0, 3])}, {"labels": torch.tensor([1, 4, 6, 2, 5])}]
    info = {"counts": {"train": [2, 8], "dev": [1, 1]}}
    assert r31.train_counts(rows, info, False) == [1, 1, 1, 2, 1, 1, 1]
    for bad in (-1, 7):
        rows[1]["labels"][0] = bad
        with pytest.raises(ValueError, match="labels"):
            r31.train_counts(rows, info, False)
    rows[1]["labels"][0] = 0
    with pytest.raises(ValueError, match="missing class"):
        r31.train_counts(rows, info, False)


def test_reference_gate_and_projection(monkeypatch, tmp_path):
    plan = evidence.recipe(False, local=True)
    checks = {"r30_lr_low": plan["control_reference"]}
    ref = checks["r30_lr_low"]["42"]
    fit = dict(selected=ref["epoch"], best_sha256=ref["weight_sha256"])
    run.paired_check("baseline", 42, fit, None, checks, False)
    for change in [dict(selected=1), dict(best_sha256="0"*64)]:
        with pytest.raises(ValueError, match="lr_low replay"):
            run.paired_check("baseline", 42, {**fit, **change}, None, checks, False)
    monkeypatch.setattr(evidence, "PARENT", tmp_path/"old")
    monkeypatch.setattr(evidence, "ROOT", tmp_path/"repo")
    cfg = tmp_path / "repo" / evidence.CONFIG
    cfg.parent.mkdir(parents=True)
    cfg.write_bytes((run.ROOT/evidence.CONFIG).read_bytes())
    monkeypatch.setattr(evidence, "stage", lambda: pytest.fail("staged without approved input"))
    with pytest.raises(ValueError, match="projection"):
        evidence.prepare(False, tmp_path, evidence.PROJECTION_SHA, local=True)


def test_formal_queue_and_collection(tmp_path, monkeypatch):
    """Run the formal scheduler and report on fabricated rows, including a failed control."""
    plan = evidence.recipe(False, local=True)
    checks = {"r30_lr_low": plan["control_reference"]}
    rec = dict(r31=plan, synthetic=False, head="fixture", binding_sha256="0"*64, hold=HOLD.copy(),
               sources={}, supplement_inputs={"stage": "meld"}, seed_list=[42, 100, 2024, 2026, 3407],
               meld=dict(batch_size=32, counts={"dev": [1, 7], "train": [1, 7]}, epochs=20, steps=33))
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(evidence, "guard", lambda _: None)
    paths = run.paths_for(SimpleNamespace(synthetic_dir=None, r31=True, candidate_head="fixture"))
    assert paths.analysis_root == tmp_path/"outputs/20261228/merc_meld_local/analysis/batches/r31_meld"
    paths.analysis_root.mkdir(parents=True)
    state = dict(completed=[], pending=None, finalists=[], phase="READY")
    score = metrics(list(range(7)), torch.eye(7).tolist(), 7)
    jobs = {}

    def fake_fit(folder, mode, seed, data, record, device, stream):
        assert stream == seed and (mode, seed) not in jobs
        folder.mkdir(parents=True)
        (folder/"result.json").write_bytes(b"{}")
        ref = plan["control_reference"][str(seed)]
        step = dict(batch="synthetic", targets=7, loss=1., grad_norm=1., rng_in="a", rng_out="b")
        history = []
        for e in range(1, 21):
            # W15 wins on CE. All others tie, so M25 wins by name.
            dev = dict(score, loss=(.1 if mode == "W15" else .2) + int(e != ref["epoch"]))
            history.append(dict(epoch=e, dev=dev, fit=score, seconds=0., reserved_bytes=0,
                                lr=training._rate(plan["arms"][mode], e), steps=[step]*33))
        jobs[mode, seed] = dict(identity=dict(initial=str(seed)), history=history, selected=ref["epoch"],
                                best_sha256=ref["weight_sha256"], warnings={})

    monkeypatch.setattr(run, "initial_stream", lambda data, opts, seed: seed)
    monkeypatch.setattr(run, "check_bound_sources", lambda _: None)
    monkeypatch.setattr(training, "fit", fake_fit)
    monkeypatch.setattr(training, "read_result", lambda folder, rec, m, s: jobs[m, s])
    args = (paths, tmp_path/"state.json", rec, checks, state, torch.device("cpu"))
    panel = ({"meld": {}}, {})
    assert run.batch(*args, panel)["completed"] == len(jobs) == 19
    assert state["finalists"] == ["W15", "M25"]
    assert list(jobs)[:2] == [("baseline", 2026), ("baseline", 42)]
    assert list(jobs)[10:13] == [("baseline", s) for s in (100, 2024, 3407)]
    assert run.batch(*args, panel)["completed"] == 19
    target = paths.analysis_root/"r31_meld.zip"
    report = run.report.collect(target, rec, checks, state, run.batch(*args))
    assert (report["fits"], report["epochs"], report["updates"], report["pairs"]) == (19, 380, 12540, 14)
    with ZipFile(target) as z:
        for table, count in dict(per_seed=19, epochs=380, classes=133, pairs=14, class_pairs=98,
                                 summary=11, paired_summary=8).items():
            assert len(z.read(table+".csv").splitlines()) == count+1
    jobs["baseline", 2026]["best_sha256"] = "0"*64
    with pytest.raises(ValueError, match="lr_low replay"):
        run.batch(*args)


def test_cpu_panel_matches_lr_low_and_resumes(tmp_path, monkeypatch):
    """Real CPU forward/backward, resume and package for all five arms on synthetic examples."""
    paths = resolve_output_paths(output_base=tmp_path, experiment_date="20261228",
                                 experiment_group="merc_meld_local", batch_id="r31_meld")
    monkeypatch.setattr(run, "paths_for", lambda _: paths)
    cpu = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(cpu)

    def call(action, pause=False):
        return run.workflow(SimpleNamespace(action=action, synthetic_dir=tmp_path, projection_sha=None,
                                            candidate_head=None, stop_after_one=pause, r31=True))

    try:
        assert call("preflight")["updates"] == 0
        assert call("run", True)["completed"] == 1
        with pytest.raises(ValueError, match="resume"):
            call("collect")
        assert call("resume")["phase"] == "COMPLETE"
        info = call("collect")
        assert info["synthetic"] and info["fits"] == 5 and info["updates"] == 20 and info["pairs"] == 4
        assert call("collect") == info and call("status")["phase"] == "ARCHIVED"
        archive = Path(info["archive"])
        assert archive.name == "r31_meld.zip"
        assert archive.with_suffix(".sha256").read_text().split()[0] == sha256(archive.read_bytes()).hexdigest()
        with ZipFile(archive) as z:
            report = json.loads(z.read("report.json"))
            checks = json.loads(z.read("preflight.json"))
            assert checks["probe"]["backward"] == 5
            assert sum(checks["train_class_counts"]) == report["sample_counts"]["train"][1]
            assert report["schema"] == "r31_meld_dev_v1" and report["hold"] == HOLD
            assert {r["mode"] for r in csv.DictReader(z.read("per_seed.csv").decode().splitlines())} == {
                "baseline", "W15", "W30", "M25", "M50"}
            assert all(name.endswith((".csv", ".json", ".txt")) for name in z.namelist())
            assert {r31.CONFIG, r31.ENTRY} <= json.loads(z.read("sources.json")).keys()
        new = json.loads((paths.runs_root/"baseline/s42/result.json").read_bytes())
        old, data, opts = evidence.prepare(True, paths.experiment_root, None)
        previous = training.fit(tmp_path/"previous", "lr_low", 42, data["meld"], old,
                                cpu, run.initial_stream(data, opts, 42))
        for key in ("selected", "best_sha256", "best", "last"):
            assert new[key] == previous[key]
        for a, b in zip(new["history"], previous["history"]):
            for key in ("steps", "lr", "dev", "fit", "predicted"):
                assert a[key] == b[key]
    finally:
        checkpoint.restore(rng, cpu)
        torch.set_num_threads(threads)
