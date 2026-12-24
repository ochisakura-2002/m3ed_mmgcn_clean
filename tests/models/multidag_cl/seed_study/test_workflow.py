"""R19 workflow boundaries and single occurrence of each seed and model."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.runtime.multidag_cl_seed_study import engine, evidence, spec
from scripts.workflows.benchmarks import run_merc_seed_study as flow


def test_registration():
    queue = spec.jobs()
    assert len(set(queue)) == len(queue) == 174
    assert spec.SEEDS == (42, 100, 2024, 2026, 3407)
    assert spec.PLAN == json.loads(Path(spec.CONFIG).read_bytes())
    reused = {(2026, d, m) for d in spec.DATASETS for m in spec.BASE_MODES}
    assert not set(queue) & reused
    assert reused | set(queue) == {(s, d, m) for d in spec.DATASETS for m in spec.MODES for s in spec.SEEDS}
    assert sum(spec.PLAN[d]["updates"] for _, d, _ in queue) == 75690
    assert sum(spec.PLAN[d]["epochs"] for _, d, _ in queue) == 4350
    for i, (seed, d, m) in enumerate(queue):
        if m != "shared":
            assert (seed, d, "shared") in reused | set(queue[:i])
    for path in [Path(flow.__file__), *Path(engine.__file__).parent.glob("*.py")]:
        ast.parse(path.read_text(encoding="utf8"), feature_version=9)


def test_prior_requires_pinned_zip(tmp_path):
    path = tmp_path / "old.zip"
    path.write_bytes(b"not real data")
    with pytest.raises(ValueError, match="missing or changed"):
        evidence.read_prior(False, path)
    assert evidence.read_prior(True)[0] is None


@pytest.mark.parametrize("key", ["data", "hold", "tape", "signatures"])
def test_changed_protocol_rejected_before_use(key):
    orig = dict(data={}, hold={}, tape={}, signatures={})
    current = deepcopy(orig)
    current[key]["x"] = "new"
    with pytest.raises(ValueError, match="changed R18"):
        evidence.confirm_parent(orig, current, {})


def test_one_reference_per_seed_and_no_cross_seed_alert(tmp_path):
    state = dict(scores={}, review=[], leaders={})
    for seed, score in ((42, .70), (2026, .69)):
        row = dict(epoch=1, fit=dict(accuracy=.8), dev=dict(accuracy=.71, weighted_f1=score), reserved_bytes=0)
        flow.register(state, dict(history=[row], warnings={}, selected=1), seed, "meld", "shared", seed == 2026)
    assert len(state["scores"]) == len(state["leaders"]) == 2
    row["dev"]["weighted_f1"] = .695
    for seed, count in ((42, 0), (2026, 1)):
        ref = state["scores"][flow.name_of(seed, "meld", "shared")]
        events = engine.progress(tmp_path, "meld", "adjacent", 1, [row], {"meld": {"epochs": 20}}, 1, seed, ref)
        assert len(events) == count


def test_status_reads_locked_snapshot_and_early_collect_cannot_fit(tmp_path, monkeypatch):
    man = tmp_path / "man"
    man.mkdir()
    paths = SimpleNamespace(manifest_root=man, runs_root=tmp_path/"runs", analysis_root=tmp_path/"analysis")
    rec = dict(synthetic=True, head="H", seed_list=[42], hold={"test_policy": "HOLD"},
               reused={d: {} for d in spec.DATASETS}, **{d: dict(steps=2, epochs=2) for d in spec.DATASETS})
    hashes = {}
    for name, value in [("receipt.json", rec), ("preflight.json", {})]:
        (man/name).write_text(json.dumps(value))
        hashes[name] = flow.sha256_file(man/name)
    state = dict(phase="RUNNING", completed=[], review=[], leaders={}, results={}, hashes=hashes, head="H")
    (man/"state.json").write_text(json.dumps(state))
    args = SimpleNamespace(synthetic_dir=tmp_path, action="status", stop_after=None, tiny_seeds=None)
    monkeypatch.setattr(flow, "paths_for", lambda *a, **kw: paths)
    monkeypatch.setattr(flow, "git_head", lambda: "H")
    monkeypatch.setattr(engine, "fit", lambda *a, **kw: pytest.fail("unexpected fit"))
    with flow.batch_lock(man/"batch.lock"):
        assert flow.workflow(args)["new_total"] == 42
    args.action = "collect"
    with pytest.raises(ValueError, match="all jobs"):
        flow.workflow(args)
    (man/"receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="input seal changed"):
        flow.workflow(args)


def test_no_seed_filter_on_formal_path():
    args = SimpleNamespace(synthetic_dir=None, action="run", stop_after=None, tiny_seeds=[42])
    with pytest.raises(ValueError, match="override"):
        flow.workflow(args)
