"""R34 synthetic-only design, training, recovery and return checks."""
import csv
import json
from random import Random
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_meld_tuning import evidence, r33, r34, report, training
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.workflows.benchmarks import run_merc_meld_tuning as run
from utils.output_paths import resolve_output_paths


@pytest.fixture
def cpu():
    device = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(device)
    torch.set_num_threads(1)
    try:
        yield device
    finally:
        checkpoint.restore(rng, device)
        torch.set_num_threads(threads)


def _paths(root):
    return resolve_output_paths(output_base=root, experiment_date="20261229",
                                experiment_group="merc_meld_r34", batch_id="r34_meld")


def test_design_and_matched_parents():
    plan = evidence.recipe(False, generalize=True)
    assert plan["test"] == "HOLD" and not plan["allow_combined_meld"]
    assert plan["dataset"] == "meld" and plan["initialization"] == "fresh_shared_per_seed"
    assert plan["control_reference"] == evidence.recipe(False, expand=True)["control_reference"]
    base = evidence.recipe(False, local=True)["arms"]["W30"]
    assert plan["arms"]["baseline"] == dict(base, smooth=0., ema=0., confidence=0., head=0)
    assert plan["screen_seeds"] == [2026, 42, 100] and plan["confirm_seeds"] == [2024, 3407]
    assert len(plan["singles"]) == len(plan["combinations"]) == 24
    assert len(set(run.screen_order(plan))) == 147
    assert len({mr.digest(hp) for hp in plan["arms"].values()}) == 49
    assert plan["fits"] == 173 and plan["updates"] == 114180
    for name, hp in plan["arms"].items():
        changed = {k for k, v in hp.items() if v != plan["arms"]["baseline"][k]}
        assert len(changed) == (0 if name == "baseline" else 2 if "_" in name else 1)
    rng = Random(42)
    ranking = sorted(set(plan["arms"]) - {"baseline"})
    for _ in range(100):
        rng.shuffle(ranking)
        chosen = r33.promote(plan, ranking)
        assert chosen[:4] == ranking[:4] and len(set(chosen)) == len(chosen) == 12
        assert all(set(name.split("_")) <= set(chosen) for name in chosen)
    with pytest.raises(ValueError, match="one experiment"):
        evidence.recipe(False, expand=True, generalize=True)
    with pytest.raises(ValueError, match="one MELD"):
        run._panel(SimpleNamespace(r33=True, r34=True))
    # Do not call a pairwise tie a decline due to sub-ulp roundoff.
    small = report._stats([dict(accuracy_pp=-5.55e-15)], ["accuracy"], paired=True)
    assert small["declines"] == []


def test_full_schedule_simulation(tmp_path, monkeypatch, cpu):
    plan = evidence.recipe(False, generalize=True)
    paths = _paths(tmp_path)
    paths.runs_root.mkdir(parents=True)
    paths.analysis_root.mkdir(parents=True)
    seeds = [42, 100, 2024, 2026, 3407]
    rec = dict(r34=plan, synthetic=True, head="test", binding_sha256="a"*64, hold=HOLD.copy(),
               sources={}, supplement_inputs={"stage": "meld"}, seed_list=seeds,
               meld=dict(batch_size=32, counts={"train": [1, 7], "dev": [1, 7]}, epochs=20, steps=33,
                         dev_keys=[[1, j, j, j, "first", bool(j % 2)] for j in range(7)]))
    state = dict(completed=[], pending=None, finalists=[], phase="READY")
    checks = {"w30_dev": dict(replayed={}, unavailable=seeds, updates=0)}
    args = (paths, tmp_path/"state.json", rec, checks, state, cpu)
    jobs = {}

    def fit(folder, mode, seed, data, record, device, stream):
        assert stream == seed and (mode, seed) not in jobs
        if mode != "baseline":
            assert state["control_diagnostics"]["seeds"] == seeds
        folder.mkdir(parents=True)
        (folder / "result.json").write_text("{}", encoding="ascii")
        scores = torch.eye(7)
        if mode != "Skip_E98":
            scores[0, 1] = 2
        logits = scores.tolist()
        metrics = validation.metrics(list(range(7)), logits, 7)
        step = dict(batch="tiny", targets=7, loss=1., grad_norm=1., rng_in="a", rng_out="b")
        hist = [dict(epoch=e, dev=metrics, fit=metrics, seconds=0., reserved_bytes=0,
                     predicted=scores.argmax(1).tolist(), lr=training._rate(plan["arms"][mode], e),
                     steps=[step]*33) for e in range(1, 21)]
        jobs[mode, seed] = dict(identity=dict(mode=mode, seed=seed, initial=str(seed)), history=hist,
                                best=logits, last=logits, selected=1, best_sha256="a"*64, warnings={})

    monkeypatch.setattr(run, "initial_stream", lambda data, opts, seed: seed)
    monkeypatch.setattr(run, "check_bound_sources", lambda _: None)
    monkeypatch.setattr(training, "fit", fit)
    monkeypatch.setattr(training, "read_result", lambda folder, rec, m, s: jobs[m, s])
    panel = ({"meld": {}}, {})
    for _ in range(6):
        assert run.batch(*args, panel, pause=True)["completed"] == len(jobs)
    assert run.batch(*args, panel)["completed"] == 173
    assert list(jobs)[:5] == [("baseline", s) for s in seeds]
    assert state["finalists"][0] == "Skip_E98" and {"Skip", "E98"} <= set(state["finalists"])
    assert len(state["finalists"]) == 12
    result = report.collect(paths.analysis_root/"r34_meld.zip", rec, checks, state, run.batch(*args))
    assert (result["fits"], result["epochs"], result["updates"], result["pairs"]) == (173, 3460, 114180, 168)
    with ZipFile(result["archive"]) as z:
        for name, n in dict(per_seed=173, classes=1211, epochs=3460, paired_summary=72, weight_policy=173,
                            neutral_by_stratum=173*56, neutral_confidence=173*42,
                            calibration=346, calibration_bins=3460).items():
            assert len(z.read(name+".csv").splitlines()) == n + 1
        comparisons = list(csv.DictReader(z.read("factor_contrasts.csv").decode().splitlines()))
        pooled = next(x for x in comparisons if x["panel"] == "pooled" and x["mode"] == "Skip_E98"
                      and x["metric"] == "accuracy")
        assert float(pooled["interaction_pp"]) == pytest.approx(100/7)
    state["finalists"].reverse()
    with pytest.raises(ValueError, match="selection changed"):
        run.batch(*args)


def test_ema_resume_and_return(tmp_path, monkeypatch, cpu):
    paths = _paths(tmp_path)
    monkeypatch.setattr(run, "paths_for", lambda _: paths)

    def call(action, pause=False):
        return run.workflow(SimpleNamespace(action=action, synthetic_dir=tmp_path, projection_sha=None,
                                            candidate_head=None, stop_after_one=pause, r34=True))

    assert call("preflight")["updates"] == 0
    assert call("run", True)["completed"] == 1
    with pytest.raises(ValueError, match="resume"):
        call("collect")
    assert call("resume")["phase"] == "COMPLETE"
    info = call("collect")
    assert call("status")["phase"] == "ARCHIVED" and info == call("collect")
    assert info["synthetic"] and (info["fits"], info["updates"]) == (8, 32)
    with ZipFile(info["archive"]) as z:
        meta = json.loads(z.read("report.json"))
        assert meta["schema"] == "r34_meld_dev_v1" and meta["hold"] == HOLD
        assert {r34.CONFIG, r34.ENTRY} <= json.loads(z.read("sources.json")).keys()
        policies = list(csv.DictReader(z.read("weight_policy.csv").decode().splitlines()))
        assert {r["mode"] for r in policies if r["evaluation"] == "ema"} == {"Skip_E98", "E98"}
        assert all(r["same_training_steps"] == "True" and r["ema_updates"] == "4"
                   for r in policies if r["evaluation"] == "ema")
        assert not any(k.endswith((".pt", ".pkl", ".npz")) for k in z.namelist())
        assert not any(k in z.namelist() for k in ("receipt.json", "predictions.csv", "result.json"))
    rec, data, opts = evidence.prepare(True, paths.experiment_root, None, generalize=True)
    stream = run.initial_stream(data, opts, 42)
    args = ("Skip_E98", 42, data["meld"], rec, cpu, stream)
    folder = tmp_path/"resume_ema"
    assert training.fit(folder, *args, pause=1) is None
    restored = training.fit(folder, *args)
    full = training.read_result(paths.runs_root/"Skip_E98/s42", rec, "Skip_E98", 42)
    old, data, opts = evidence.prepare(True, paths.experiment_root, None, local=True)
    previous = training.fit(tmp_path/"old", "W30", 42, data["meld"], old, cpu, run.initial_stream(data, opts, 42))
    control = training.read_result(paths.runs_root/"baseline/s42", rec, "baseline", 42)
    for a, b in ((restored, full), (control, previous)):
        for k in ("best_sha256", "selected", "best", "last"):
            assert a[k] == b[k]
        for x, y in zip(a["history"], b["history"]):
            for k in ("dev", "fit", "steps", "predicted"):
                assert x[k] == y[k]
    # Independently reload the final shadow rather than the selected model.
    ck = mr._committed(folder, full["identity"])
    assert ck["ema"]["steps"] == 4
    model = training.build(rec, "Skip_E98", 42)
    model.load_state_dict(ck["ema"]["model"], strict=True)
    assert validation.evaluate(model, "meld", data["meld"], rec, cpu)[1] == full["last"]
    model.load_state_dict(ck["model"], strict=True)
    assert validation.evaluate(model, "meld", data["meld"], rec, cpu)[1] != full["last"]
