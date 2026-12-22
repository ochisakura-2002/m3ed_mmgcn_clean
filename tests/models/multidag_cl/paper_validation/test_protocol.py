"""Guards for the preregistered single-seed comparison and progress reporting."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation import engine, training
from scripts.runtime.multidag_cl_paper_validation.spec import CONFIG, MODES, PLAN, DATASETS
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_speaker_bridge import model as old, training as loss16
from scripts.workflows.benchmarks import run_merc_paper_validation as flow


def test_registration_and_compatibility():
    assert PLAN == json.loads(Path(CONFIG).read_bytes())
    assert PLAN["train"] == list(MODES) and len(set(flow.JOBS)) == len(flow.JOBS) == 36
    assert sum(PLAN[ds]["updates"] for ds, _ in flow.JOBS) == 15660
    assert PLAN["test"] == "HOLD" and PLAN["seed"] == 2026
    assert len(DATASETS) == 2 and flow.JOBS[:2] == [(ds, "shared") for ds in DATASETS]
    for source in [Path(flow.__file__), *Path(engine.__file__).parent.glob("*.py")]:
        ast.parse(source.read_text(encoding="utf8"), feature_version=9)


@pytest.mark.parametrize("meld", [True, False])
def test_full_half_and_paired_are_different_gradients_and_paired_is_exact_r16(meld):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        if meld:
            x = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(2026, "cpu")))
            ref = old.meld_model("shared", 2026)
        else:
            x = _synthetic_inputs(2026, "cpu")
            ref = old.candidate(2026, "shared")
        mask = x["mask" if meld else "attention_mask"]
        y = torch.arange(mask.numel()).reshape(mask.shape).remainder(6).masked_fill(~mask, -100)
        with torch.no_grad():
            ref.change.weight.normal_(std=.07)
        states = {}
        for mode in ("R16", "shared", "half_delta", "single_delta", "no_aux", "no_prototype", "hard_ce"):
            model = ref if mode == "R16" else training.build(mode, meld)
            model.load_state_dict(ref.state_dict())
            torch.manual_seed(541)
            if mode == "R16":
                args = dict(x, return_current=True) if meld else x
                second = loss16._alternate(model, "shared", args)
                primary = model(**args)
                loss = loss16._combine("shared", primary, second, y, mask, 42, meld=meld, args=x)[0]["objective"]
            else:
                loss = training.objective(model, mode, x, y, meld, 42)
            loss.backward()
            assert torch.isfinite(loss)
            states[mode] = (loss.item(), model.change.weight.grad.clone(), torch.get_rng_state())
        assert states["R16"][0] == states["shared"][0]
        assert torch.equal(states["R16"][1], states["shared"][1])
        assert all(torch.equal(v[2], states["shared"][2]) for v in states.values())
        assert len({v[0] for k, v in states.items() if k != "R16"}) == len(states)-1
        assert not torch.equal(states["half_delta"][1], states["single_delta"][1])


def test_metrics_and_bad_scores():
    m = training.metrics([0, 1, 1], [[3, 1], [2, 5], [7, 0]], 2)
    assert m["correct"] == 2 and m["confusion"] == [[1, 0], [1, 1]]
    assert m["weighted_f1"] == pytest.approx(2/3)
    with pytest.raises(ValueError):
        training.metrics([0], [[float("nan"), 0]], 2)
    with pytest.raises(ValueError):
        next(training.batches("meld", {}, {}, None, "test"))


def test_review_and_nonselective_local_leader(tmp_path):
    diag = tmp_path / "diag.json"
    diag.write_text(json.dumps({"meld": {"r16_selected": {"R16_shared": [[1.]]}}}))
    state = dict(review=[])
    ref = {"epoch": 1, "weighted_f1": .64}
    rec = dict(synthetic=False, meld=dict(epochs=5), parent_manifest=dict(meld=dict(best=dict(shared=ref))))
    history = []
    alerts = []
    for i, f1 in enumerate([.65, .60, .60, .60, .60], 1):
        history.append(dict(epoch=i, fit=dict(accuracy=.95), dev=dict(weighted_f1=f1, accuracy=.65),
                            reserved_bytes=0))
        alerts += engine.progress(tmp_path, "meld", "no_change", i, history, rec, 1)
    assert alerts == ["CONTROL_MATCHES_OR_BEATS_FROZEN", "SUSTAINED_DEV_DROP"]
    flow.record_job(state, dict(history=history, best=[[0.]], selected=1, warnings={}), "meld", "shared", diag)
    assert state["leaders"]["meld"]["weighted_f1"] == .65
    assert state["review"][0]["events"]["replay"] == ["SELECTED_LOGITS_DIFFER_FROM_R16"]
    assert ref["weighted_f1"] == .64
    assert (tmp_path/"epochs.log").read_text().count("Train ACC") == 5


def test_status_does_not_lock_and_collect_never_fits(tmp_path, monkeypatch):
    man = tmp_path / "man"
    man.mkdir()
    paths = SimpleNamespace(manifest_root=man, runs_root=tmp_path/"runs", analysis_root=tmp_path/"analysis")
    rec = dict(synthetic=True, head="H", seed=2026, hold={"test_policy": "HOLD"}, plan=PLAN,
               **{ds: dict(steps=2, epochs=2) for ds in DATASETS})
    hashes = {}
    for name, value in [("receipt.json", rec), ("diagnostics.json", {}), ("preflight.json", {})]:
        (man/name).write_text(json.dumps(value))
        hashes[name] = flow.sha256_file(man/name)
    state = dict(phase="RUNNING", completed=[], review=[], results={}, hashes=hashes, head="H")
    (man/"state.json").write_text(json.dumps(state))
    args = SimpleNamespace(synthetic_dir=tmp_path, action="status", stop_after=None)
    monkeypatch.setattr(flow, "paths_for", lambda *a, **kw: paths)
    monkeypatch.setattr(flow, "git_head", lambda: "H")
    monkeypatch.setattr(engine, "fit", lambda *a, **kw: pytest.fail("unexpected train"))
    with flow.batch_lock(man/"batch.lock"):
        assert flow.workflow(args)["completed"] == 0
    args.action = "collect"
    with pytest.raises(ValueError, match="all jobs"):
        flow.workflow(args)
    (man/"receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="input seal changed"):
        flow.workflow(args)
