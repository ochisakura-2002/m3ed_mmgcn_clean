"""Synthetic integration tests for the new panel, including the full schedule."""
import csv
import json
from random import Random
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_meld_tuning import evidence, r33, training
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.workflows.benchmarks import run_merc_meld_tuning as run
from utils.output_paths import resolve_output_paths


def _paths(folder):
    return resolve_output_paths(output_base=folder, experiment_date="20261229",
                                experiment_group="merc_meld_r33", batch_id="r33_meld")


def test_recipe_and_admission():
    plan = evidence.recipe(False, expand=True)
    assert plan["test"] == "HOLD" and not plan["allow_combined_meld"]
    assert plan["dataset"] == "meld" and plan["initialization"] == "fresh_shared_per_seed"
    assert plan["control_reference"] == evidence.recipe(False, refine=True)["control_reference"]
    w30 = evidence.recipe(False, local=True)["arms"]["W30"]
    assert plan["arms"]["baseline"] == dict(w30, neutral_aux=0., balance=0, v_none=1., v_single=1., v_both=1.)
    assert len(plan["neutral"]) == len(plan["visibility"]) == 8
    assert len(set(run.screen_order(plan))) == 58
    assert len({mr.digest(hp) for hp in plan["arms"].values()}) == 29
    assert all(all(hp[k] == v for k, v in w30.items()) for hp in plan["arms"].values())
    assert plan["updates"] == 58080 and plan["fits"] == 88
    rng = Random(42)
    ranked = sorted(set(plan["arms"]) - {"baseline"})
    for _ in range(100):
        rng.shuffle(ranked)
        chosen = r33.promote(plan, ranked)
        assert chosen[:3] == ranked[:3] and len(set(chosen)) == len(chosen) == 9
        for name in chosen:
            assert set(name.split("_")) <= set(chosen)
    with pytest.raises(ValueError, match="rank"):
        r33.promote(plan, ranked[:-1])
    with pytest.raises(ValueError, match="one experiment"):
        evidence.recipe(False, expand=True, refine=True)


def test_all_jobs_and_collection(tmp_path, monkeypatch):
    """Exercise the formal queue shape, but substitute seven synthetic logits for each fit."""
    plan = evidence.recipe(False, expand=True)
    paths = _paths(tmp_path)
    paths.runs_root.mkdir(parents=True)
    paths.analysis_root.mkdir(parents=True)
    seeds = [42, 100, 2024, 2026, 3407]
    dev = [[3, j, j, j, "first", bool(j % 2)] for j in range(7)]
    rec = dict(r33=plan, synthetic=True, head="test", binding_sha256="a"*64, hold=HOLD.copy(),
               sources={}, supplement_inputs={"stage": "meld"}, seed_list=seeds,
               meld=dict(batch_size=32, counts={"train": [1, 7], "dev": [1, 7]}, epochs=20, steps=33,
                         dev_keys=dev))
    state = dict(completed=[], pending=None, finalists=[], phase="READY")
    checks = {"w30_dev": dict(replayed={}, unavailable=seeds, updates=0)}
    args = (paths, tmp_path/"state.json", rec, checks, state, torch.device("cpu"))
    jobs = {}

    def fit(folder, mode, seed, data, record, device, stream):
        assert seed == stream and (mode, seed) not in jobs
        if mode != "baseline":
            assert all(("baseline", s) in jobs for s in seeds)
            assert state["control_diagnostics"]["seeds"] == seeds
        folder.mkdir(parents=True)
        (folder / "result.json").write_text("{}", encoding="ascii")
        scores = torch.eye(7)
        if mode != "B20_M50":
            scores[0, 1] = 2
        summary = validation.metrics(list(range(7)), scores.tolist(), 7)
        step = dict(batch="synthetic", targets=7, loss=1., grad_norm=1., rng_in="a", rng_out="b")
        history = [dict(epoch=e, dev=summary, fit=summary, seconds=0., reserved_bytes=0,
                        predicted=scores.argmax(1).tolist(), lr=training._rate(plan["arms"][mode], e),
                        steps=[step]*33) for e in range(1, 21)]
        jobs[mode, seed] = dict(identity=dict(mode=mode, seed=seed, initial=str(seed)), history=history,
                                best=scores.tolist(), selected=1, best_sha256="a"*64, warnings={})

    monkeypatch.setattr(run, "initial_stream", lambda data, opts, seed: seed)
    monkeypatch.setattr(run, "check_bound_sources", lambda _: None)
    monkeypatch.setattr(training, "fit", fit)
    monkeypatch.setattr(training, "read_result", lambda folder, rec, m, s: jobs[m, s])
    panel = ({"meld": {}}, {})
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for _ in range(6):
            assert run.batch(*args, panel, pause=True)["completed"] == len(jobs)
        assert run.batch(*args, panel)["completed"] == 88
        assert list(jobs)[:5] == [("baseline", s) for s in seeds]
        assert state["finalists"][0] == "B20_M50" and {"B20", "M50"} <= set(state["finalists"])
        assert len(state["finalists"]) == 9
        target = paths.analysis_root / "r33_meld.zip"
        results = run.batch(*args)
        result = run.report.collect(target, rec, checks, state, results)
        assert (result["fits"], result["epochs"], result["updates"], result["pairs"]) == (88, 1760, 58080, 83)
        with ZipFile(target) as z:
            for name, n in dict(per_seed=88, classes=616, epochs=1760, paired_summary=46,
                                neutral_by_stratum=88*56, neutral_confidence=88*42).items():
                assert len(z.read(name+".csv").splitlines()) == n + 1
            comparisons = list(csv.DictReader(z.read("factor_contrasts.csv").decode().splitlines()))
            pooled = next(x for x in comparisons if x["panel"] == "pooled" and x["mode"] == "B20_M50"
                          and x["metric"] == "accuracy")
            assert float(pooled["interaction_pp"]) == pytest.approx(100/7)
        state["control_diagnostics"]["neutral_to_other"] = -1
        with pytest.raises(ValueError, match="diagnostics changed"):
            run.batch(*args)
    finally:
        torch.set_num_threads(threads)


def test_r33_cpu_end_to_end(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    monkeypatch.setattr(run, "paths_for", lambda _: paths)
    cpu = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(cpu)

    def call(action, pause=False):
        return run.workflow(SimpleNamespace(action=action, synthetic_dir=tmp_path, projection_sha=None,
                                            candidate_head=None, stop_after_one=pause, r33=True))

    try:
        assert call("preflight")["updates"] == 0
        assert call("run", True)["completed"] == 1
        with pytest.raises(ValueError, match="resume"):
            call("collect")
        assert call("resume")["phase"] == "COMPLETE"
        info = call("collect")
        assert call("status")["phase"] == "ARCHIVED"
        assert info == call("collect") and info["synthetic"] and (info["fits"], info["updates"]) == (6, 24)
        with ZipFile(info["archive"]) as z:
            report = json.loads(z.read("report.json"))
            assert report["schema"] == "r33_meld_dev_v1" and report["hold"] == HOLD
            assert {r33.CONFIG, r33.ENTRY} <= json.loads(z.read("sources.json")).keys()
            assert not any(k.endswith((".pt", ".pkl", ".npz")) for k in z.namelist())
            assert not any(k in z.namelist() for k in ("receipt.json", "predictions.csv", "result.json"))
            assert len(z.read("neutral_by_stratum.csv").splitlines()) == 6*56 + 1
        old, data, opts = evidence.prepare(True, paths.experiment_root, None, local=True)
        ref = training.fit(tmp_path/"previous", "W30", 42, data["meld"], old,
                           cpu, run.initial_stream(data, opts, 42))
        actual = json.loads((paths.runs_root/"baseline/s42/result.json").read_bytes())
        for k in ("best_sha256", "selected", "best", "last"):
            assert actual[k] == ref[k]
        for a, b in zip(actual["history"], ref["history"]):
            for k in ("dev", "fit", "steps", "predicted"):
                assert a[k] == b[k]
        rec = json.loads((paths.manifest_root/"receipt.json").read_bytes())
        rec["r33"]["control_reference"]["42"] = dict(epoch=ref["selected"], weight_sha256=ref["best_sha256"])
        rec.pop("binding_sha256")
        rec["binding_sha256"] = mr.digest(rec)
        replay = r33.control_replay(rec, data["meld"], cpu, paths.runs_root, training.build)
        assert replay == dict(replayed={"42": mr.digest(ref["best"])}, unavailable=[], updates=0)
        rec["r33"]["control_reference"]["42"]["weight_sha256"] = "0"*64
        with pytest.raises(ValueError, match="checkpoint changed"):
            r33.control_replay(rec, data["meld"], cpu, paths.runs_root, training.build)
    finally:
        checkpoint.restore(rng, cpu)
        torch.set_num_threads(threads)
