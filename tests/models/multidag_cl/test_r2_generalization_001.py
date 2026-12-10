"""Protocol B gates exercise the actual V1 CPU forward/backward and export code."""

from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from scripts.analysis.models.multidag_cl.protocol_b_analysis import pairs, paired, summary, validate_view
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.budget import assignments
from scripts.runtime.multidag_cl_protocol_b.diagnostics import intervention_logits, qualify
from scripts.runtime.multidag_cl_protocol_b.protocol import (
    GRID, PAIRS, SESSIONS, SMOKE_GRID, Population, pair_name, role_manifests, seal, select_budget,
    synthetic_population, unseal,
)
from scripts.runtime.multidag_cl_protocol_b.training import (
    checked_input, checkpoint_model, fit, initialize, optimizer_for, predict, tape, update,
)
from scripts.workflows.benchmarks.run_merc_r2_generalization_001 import parse, publish

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def data():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield synthetic_population()
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def scratch():
    path = Path("tmp/r2_generalization_001/test_cases") / uuid4().hex[:10]
    path.mkdir(parents=True)
    return path


def test_roles_and_hold(data):
    roles = role_manifests(data)
    assert len(roles) == 32 and len({r["role_sha256"] for r in roles.values()}) == 32
    assert Counter(p for _, _, p in assignments()) == {p: 2 for p in PAIRS}
    outer_ids = []
    for outer, val, pair in assignments():
        fit = roles[f"{outer}/{val}/INNER_FIT"]
        held = roles[f"{outer}/{val}/INNER_VALIDATION"]
        test = roles[f"{outer}/OUTER_EVALUATION"]
        assert set(fit["sessions"]) == set(pair)
        assert not set(fit["actors"]) & (set(held["actors"]) | set(test["actors"]))
        assert not set(fit["dialogue_ids"]) & (set(held["dialogue_ids"]) | set(test["dialogue_ids"]))
    for session in SESSIONS:
        outer_ids.extend(roles[f"{session}/OUTER_EVALUATION"]["dialogue_ids"])
    assert Counter(outer_ids) == Counter(data.items.keys())
    items = list(data.items.values())
    for bad in ([*items, items[0]], [{**items[0], "split": "test"}], [
        {**items[0], "dialogue_id": "Ses05F_impro00", "utterance_ids": ("Ses05F_impro00_F000",)}
    ], [{**items[0], "speaker_ids_int": torch.tensor([1])}]):
        with pytest.raises(ValueError):
            Population(bad, {}, synthetic=True)
    with pytest.raises(SystemExit):
        parse(["test"])
    with pytest.raises(SystemExit):
        parse(["run-inner", "--formal", "--experiment-date", "20261210", "--batch-id", "hold",
               "--stop-after", "1"])


def test_budget_unrounded_ties(data, scratch):
    views = []
    for outer, val, _ in assignments():
        scores = dict(zip(GRID, (.5, .500000000001, .500000000001, .500000000001, .49)))
        views.append({"outer": outer, "validation": val, "metrics": {
            str(u): {"metrics": {"weighted_f1": f1, "hard_nll": 2 if u == 60 else 1,
                                 "support": len(data.turns((val,)))}} for u, f1 in scores.items()}})
    chosen = select_budget(views, GRID)
    assert {v["updates"] for v in chosen.values()} == {90}
    # A smallest validation Session can outweigh much larger validation Sessions
    # in a way that pooled/support-weighted scoring would reverse.
    subset = [v for v in views if v["outer"] == "Ses01"]
    smallest = min(subset, key=lambda v: len(data.turns((v["validation"],))))
    smallest["metrics"]["150"]["metrics"]["weighted_f1"] = .525
    assert select_budget(views, GRID)["Ses01"]["updates"] == 150
    with pytest.raises(ValueError, match="duplicate"):
        select_budget(views + [views[0]], GRID)
    path = scratch / "lock.json"
    assert publish(path, chosen) == publish(path, chosen)
    with pytest.raises(ValueError, match="immutable"):
        publish(path, {"altered": chosen})
    with pytest.raises(ValueError, match="SHA256"):
        unseal({**seal(chosen), "foreign": 1})


def test_diagnostics_reference_and_no_state_change(data):
    model, init = initialize(CPU)
    assert init["parameters"] == [2_326_402, 2_325_238]
    model.eval()
    original = {k: v.clone() for k, v in model.state_dict().items() if isinstance(v, torch.Tensor)}
    batch = collate(list(data.items.values())[:4])
    inputs = checked_input(batch, CPU)
    # Use arbitrary dialogue-local numeric IDs and a first actor in either slot.
    speakers = inputs["speaker_ids_int"]
    inputs["speaker_ids_int"] = torch.where(speakers >= 0, speakers * 14 + 7, speakers)
    evidence = qualify(model, inputs)
    assert len(evidence["max_absolute_errors"]) >= 35
    assert not any(evidence["reference_argmax_changes"].values())
    baseline = intervention_logits(model, inputs)
    one_turn = [logits[0, 0] for name, logits in baseline.items() if "STRICT_PAST" in name]
    for logits in one_turn:
        torch.testing.assert_close(logits, baseline["FULL"][0, 0], atol=1e-6, rtol=1e-5)
    separate = checked_input(collate([list(data.items.values())[1]]), CPU)
    for name, logits in intervention_logits(model, separate).items():
        torch.testing.assert_close(logits[0], baseline[name][1, :logits.shape[1]], atol=1e-6, rtol=1e-5)
    assert all(torch.equal(original[k], v) for k, v in model.state_dict().items() if k in original)
    assert not any(m._forward_hooks for m in model.modules())


def assert_identical(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_identical(left[key], right[key])
    elif isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    else:
        assert left == right


def test_shared_validation_views_and_update_recovery(data, scratch):
    pair = ("Ses03", "Ses04")
    schedule = tape(data, pair, SMOKE_GRID[-1])
    assert schedule == tape(data, pair, SMOKE_GRID[-1])
    assert schedule["steps_per_epoch"] == 2
    context = {"inner_pair": pair_name(pair)}
    continuous = fit(scratch / "continuous", data, schedule, SMOKE_GRID, context, CPU)
    assert continuous["exposure"]["complete_epochs"] == 2
    assert continuous["exposure"]["partial_epoch"] == 3
    assert continuous["exposure"]["batch_size_counts"] == {"16": 3, "1": 2}
    assert sum(continuous["exposure"]["utterance_exposures"].values()) == sum(
        r["valid_targets"] for r in schedule["order"])
    assert fit(scratch / "resume", data, schedule, SMOKE_GRID, context, CPU, stop_after=3) is None
    resumed = fit(scratch / "resume", data, schedule, SMOKE_GRID, context, CPU)
    model, init = initialize(CPU)
    assert continuous["identity"]["initialization"] == init == resumed["identity"]["initialization"]
    plain_state = torch.load(scratch / "continuous/recovery.pt", weights_only=True)
    resume_state = torch.load(scratch / "resume/recovery.pt", weights_only=True)
    for key in ("model", "optimizer", "rng"):
        assert_identical(plain_state[key], resume_state[key])
    for val in ("Ses01", "Ses02"):
        model, _ = initialize(CPU)
        optimizer = optimizer_for(model)
        for step, record in enumerate(schedule["order"], 1):
            batch = collate([data.items[d] for d in record["dialogue_ids"]])
            observed = update(model, optimizer, batch, CPU)
            assert all(v == continuous["trajectory"][step - 1][k] for k, v in observed.items() if k != "update_seconds")
            expected = checkpoint_model(scratch / "continuous", continuous, step, CPU)
            assert_identical(model.state_dict(), expected.state_dict())
            rng = training_rng_identity(CPU)
            validate_view(predict(model, data, (val,), CPU)["FULL"], data.turns((val,)))
            assert rng == training_rng_identity(CPU)
            assert model.training
            assert_identical(model.state_dict(), expected.state_dict())
        assert_identical(plain_state["optimizer"], optimizer.state_dict())
    grid = scratch / "resume/u3.pt"
    with grid.open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="SHA256"):
        checkpoint_model(scratch / "resume", resumed, 3, CPU)


def test_metrics_and_duplicate_oof(data):
    rows = [{**r, "logits": [2.0, 1.0, 0.0, -1.0, -2.0, -3.0]} for r in data.rows[:1]]
    report = summary(rows)
    assert report["metrics"]["support"] == 1
    assert report["metrics"]["macro_f1"] == 1 / 6
    assert report["metrics"]["uar"] == 1 / 6
    assert len(list(pairs(np.array([0]), np.zeros((1, 6))))) == 15
    scores = paired(np.array([0, 1]), np.array([1, 1]), np.array([0, 2]))
    assert scores["repair_after_removal"] == scores["damage_after_removal"] == 1
    with pytest.raises(ValueError, match="universe"):
        validate_view(rows * 2, data.rows[:2])
