"""Synthetic P2 checks. No data files, training or GPU required."""
import pytest
import torch

from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_seed_study import models
from scripts.runtime.multidag_cl_supplement import paired, timing


def test_joint_visibility_and_matched_coverage():
    rows = paired.classify([
        ["private1", 0, 0, 0, "first", True],
        ["private1", 1, 1, 1, "first", False],
        ["private1", 2, 0, 1, "shift", True],
        ["private1", 3, 1, 1, "same", True],
        ["private1", 4, 1, 2, "shift", True],
        ["private1", 5, 0, 1, "same", False],
        ["private2", 0, 1, 1, "first", True],
    ])
    assert [x["joint_visibility"] for x in rows] == [
        "ineligible", "ineligible", "S_only", "M_only", "both", "neither", "ineligible"]
    assert rows[1]["M_reference"] is None and rows[1]["A_reference"] == 0
    assert rows[2]["S_reference"] == 0 and rows[2]["M_reference"] == 1
    assert rows[3]["speaker_group"] == "return_after_switch"
    assert rows[4]["speaker_group"] == "consecutive"
    assert rows[6]["dialogue"] == "d002" and "private" not in str(rows)
    strata = paired._strata(rows)
    assert strata["eligible", "all"] == [2, 3, 4, 5]
    assert strata["consecutive", "M_only"] == []
    assert strata["return_after_switch", "all"] == [2, 3, 5]


def test_reject_bad_history_and_order():
    with pytest.raises(ValueError, match="history"):
        paired.classify([["d", 0, 1, 0, "same", True]])
    with pytest.raises(ValueError, match="position"):
        paired.classify([["d", 0, 1, 0, "first", True], ["d", 3, 1, 0, "same", True]])


def test_paired_outcomes_and_sample_sd():
    counts = paired._paired_counts([True, False, False, True, True],
                                   [True, False, True, False, False], range(5))
    assert counts == dict(n=5, left_correct=3, right_correct=2, both_correct=1,
                          both_wrong=1, left_only_correct=2, right_only_correct=1, net_correct=1)
    rows = [dict(dataset="meld", split="dev", contrast="CSL_source", left="shared", n=5,
                 right="adjacent_matched", seed=seed, net_correct=i, **{
                     f"delta_{metric}_pp": i / 10 for metric in paired.METRICS})
            for i, seed in enumerate(paired.SEEDS)]
    result, = paired._summary(rows)
    assert result["delta_weighted_f1_pp_mean"] == pytest.approx(0.2)
    assert result["delta_weighted_f1_pp_sd"] == pytest.approx(0.025 ** 0.5)
    with pytest.raises(ValueError, match="incomplete"):
        list(paired._summary(rows[:-1]))


def test_commits_on_both_sides_of_design_seed_pair():
    receipt = {"plan": {"reuse": {"commit": "R18", "seed": 2026, "modes": ["shared"]}}, "head": "R19"}
    assert paired._source_commit(receipt, 2026, "shared") == "R18"
    assert paired._source_commit(receipt, 2026, "adjacent_matched") == "R19"
    assert paired._source_commit(receipt, 2024, "shared") == "R19"


def test_refuses_changed_archive(tmp_path):
    bad = tmp_path / "wrong.zip"
    bad.write_bytes(b"not an R19 result")
    with pytest.raises(ValueError, match="wrong R19"):
        paired.analyze(bad, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("mode", timing.MODES)
@pytest.mark.parametrize("ds", ["iemocap", "meld"])
def test_ms_proof_and_timing(mode, ds):
    meld = ds == "meld"
    model = models.build(mode, meld, 42).eval().deployment()
    batch = (dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(42, "cpu")))
             if meld else _synthetic_inputs(42, "cpu"))
    hooks = len(model.graph_core._forward_hooks)
    out = timing.measure(model, ds, [batch], warmup=1, repeats=2)
    assert len(model.graph_core._forward_hooks) == hooks
    proof = out["proof"]
    if ds == "iemocap" and mode == "shared":
        assert [r["layer"] for r in proof] == [1, 2, 3, 4]
        assert max(r["pre_readout_max_abs"] for r in proof) < 1e-5
        assert max(r["masses_max_abs"] for r in proof) < 1e-5
        assert all(r["dialogues"] == 3 and r["turns"] == 9 for r in proof)
    else:
        assert not proof
    assert sum(r["samples"] for r in out["timing"]) == 6
    assert sum(r["turns"] for r in out["timing"]) == (10 if meld else 9)
    assert len(out["timing"]) == (2 if meld else 1)
    for row in out["timing"]:
        assert row["p95_ms"] >= row["median_ms"] > 0
        assert row["peak_allocated_bytes"] is None
        assert row["batch_size"] == 1
    with pytest.raises(ValueError, match="empty Dev"):
        timing.measure(model, ds, [])
    with pytest.raises(ValueError, match="deployment"):
        timing.measure(model.train(), ds, [batch])
