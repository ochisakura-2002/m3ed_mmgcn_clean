"""W30 control fidelity, new settings, ordering and an entire small synthetic panel."""
import csv
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_meld_tuning import evidence, r32, training
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.workflows.benchmarks import run_merc_meld_tuning as run
from utils.output_paths import resolve_output_paths


def test_w30_design_and_schedule():
    plan = evidence.recipe(False, refine=True)
    arms = plan["arms"]
    w30 = evidence.recipe(False, local=True)["arms"]["W30"]
    assert arms["baseline"] == dict(w30, delay=0, late_beta=.30)
    assert len(arms) == 13 and len(set(run.screen_order(plan))) == 26
    assert len(plan["confirm_seeds"])*(1+plan["top_k"]) + 26 == plan["fits"] == 38
    assert plan["updates"] == 25080 and plan["test"] == "HOLD" and not plan["allow_combined_meld"]
    schedules = set()
    for name, hp in arms.items():
        epochs = range(1, 21)
        schedule = tuple(r32.exponent(hp, i) for i in epochs)
        schedules.add((schedule, hp["mix"], tuple(training._rate(hp, i) for i in epochs)))
        if name in ("W30_after3", "W30_after8"):
            delay = int(name[-1])
            assert schedule == (0.,)*delay + (.30,)*(20-delay)
        elif name == "W30_then15":
            assert schedule == (.30,)*8 + (.15,)*12
        else:
            assert schedule == (hp["beta"],)*20
    assert len(schedules) == len(arms)
    assert set(plan["control_reference"]) == {"42", "100", "2024", "2026", "3407"}
    for seed, ref in plan["control_reference"].items():
        checks = {"r31_w30": plan["control_reference"]}
        result = {"selected": ref["epoch"], "best_sha256": ref["weight_sha256"]}
        run.paired_check("baseline", int(seed), result, None, checks, False)
        with pytest.raises(ValueError, match="W30 replay"):
            run.paired_check("baseline", int(seed), dict(result, selected=0), None, checks, False)


def test_synthetic_r32_control_resume_and_report(tmp_path, monkeypatch):
    paths = resolve_output_paths(output_base=tmp_path, experiment_date="20261228",
                                 experiment_group="merc_meld_refine", batch_id="r32_meld")
    monkeypatch.setattr(run, "paths_for", lambda _: paths)
    cpu = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(cpu)

    def call(action, pause=False):
        return run.workflow(SimpleNamespace(action=action, synthetic_dir=tmp_path, projection_sha=None,
                                            candidate_head=None, stop_after_one=pause, r32=True))

    try:
        assert call("preflight")["updates"] == 0
        assert call("run", True)["completed"] == 1
        assert call("resume")["phase"] == "COMPLETE"
        info = call("collect")
        assert info == call("collect") and info["synthetic"] and info["fits"] == 5 and info["updates"] == 20
        with ZipFile(info["archive"]) as z:
            assert json.loads(z.read("report.json"))["schema"] == "r32_meld_dev_v1"
            assert {r32.ENTRY, r32.CONFIG} <= json.loads(z.read("sources.json")).keys()
            r = list(csv.DictReader(z.read("per_seed.csv").decode().splitlines()))
            assert {x["mode"] for x in r} == set(evidence.recipe(True, refine=True)["arms"])
        old, data, opts = evidence.prepare(True, paths.experiment_root, None, local=True)
        ref = training.fit(tmp_path/"previous", "W30", 42, data["meld"], old,
                           cpu, run.initial_stream(data, opts, 42))
        baseline = json.loads((paths.runs_root/"baseline/s42/result.json").read_bytes())
        for k in ("best_sha256", "selected", "best", "last"):
            assert baseline[k] == ref[k]
        for a, b in zip(baseline["history"], ref["history"]):
            for k in ("dev", "fit", "steps", "predicted"):
                assert a[k] == b[k]
    finally:
        checkpoint.restore(rng, cpu)
        torch.set_num_threads(threads)
