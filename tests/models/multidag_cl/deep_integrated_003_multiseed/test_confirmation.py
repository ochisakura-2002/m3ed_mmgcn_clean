"""CPU contracts for seed flow, frozen computation, durable training and history."""

import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003
from scripts.analysis.models.multidag_cl.deep_integrated_003_multiseed_analysis import POINTS, seed_summary
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import certify_fusion, certify_seed100
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import ARMS, ROOT, SEEDS, TASK, job_key
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input, objectives, read_completed
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks import run_merc_design003_paired5seed as cli
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


@pytest.fixture
def artifact_dir():
    parent = ROOT / "tmp"
    folder = parent / f"design003_test_{uuid4().hex[:10]}"
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        assert folder.resolve().parent == parent.resolve()
        shutil.rmtree(folder)


@pytest.mark.parametrize("arm", ARMS)
def test_seed100_frozen_forward_backward_and_dropout(arm):
    inputs_batch = synthetic_batch([4, 2])
    inputs = checked_input(inputs_batch, torch.device("cpu"))
    rng = torch.get_rng_state().clone()
    new, old = SeededTrack(arm), DeepIntegrated003(arm)
    assert torch.equal(rng, torch.get_rng_state())
    assert new.forward.__func__ is old.forward.__func__
    assert new.state_dict().keys() == old.state_dict().keys()
    for k, v in old.named_parameters():
        assert torch.equal(v, dict(new.named_parameters())[k])
    for training in (True, False):
        observations = []
        for model in (old, new):
            torch.set_rng_state(rng)
            model.train(training)
            output = model(**inputs, collect_mechanism=True)
            labels = inputs_batch["labels"]
            ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
            losses, counts = objectives(output, labels, ce)
            gradients = torch.autograd.grad(losses["objective"], tuple(model.parameters()))
            observations.append((output, losses, counts, gradients, torch.get_rng_state()))
        left, right = observations
        assert left[2] == right[2]
        for key in ("h_ta", "logits_ta", "prob_ta", "mask"):
            assert torch.equal(getattr(left[0], key), getattr(right[0], key))
        for key in ("factors", "interactions", "auxiliary", "readout_components"):
            for name, tensor in getattr(left[0], key).items():
                assert torch.equal(tensor, getattr(right[0], key)[name])
        assert all(torch.equal(v, right[1][k]) for k, v in left[1].items())
        assert all(torch.equal(a, b) for a, b in zip(left[3], right[3]))
        assert torch.equal(left[4], right[4])
        if training:
            assert not torch.equal(rng, right[4])
    deployed = new.deployment()
    assert deployed.seed == 100 and not hasattr(deployed, "auxiliary_heads")
    assert torch.equal(new(**inputs).logits_ta, deployed(**inputs).logits_ta)
    with pytest.raises(ValueError, match="identity mismatch"):
        SeededTrack(arm, seed=42, deploy=True).load_state_dict(deployed.state_dict())


@pytest.fixture(scope="module")
def fixtures():
    prepared = cli.prepare("synthetic")
    args = SimpleNamespace(mode="synthetic", batch_id="cpu_test", experiment_date="20261130")
    state = cli.state_for(args, prepared, 2)
    tapes, initialization, probes, resources = cli.inspect_pairs(prepared, state)
    return prepared, state, tapes, initialization, probes, resources


def test_all_seed_pairings_and_probes(fixtures):
    prepared, state, tapes, initialization, probes, resources = fixtures
    assert not resources
    assert len({json_identity(value["train"]) for value in tapes.values()}) == 5
    assert len({row["all_sha256"] for row in initialization.values()}) == 5
    assert len({json_identity(row["first_update_rng"]) for row in initialization.values()}) == 5
    for seed in SEEDS:
        left, right = (initialization[job_key(seed, arm)] for arm in ARMS)
        assert left == right
        for arm in ARMS:
            assert probes[job_key(seed, arm)]["fp32"]
            runtime = prepared.runtime(seed, arm, state, tapes[str(seed)])
            assert runtime.identity["seed"] == runtime.model.seed == seed
            before = training_rng_identity(runtime.device)
            result = runtime.diagnose()
            assert training_rng_identity(runtime.device) == before
            assert result["gradient"]["encoders.T"]["weighted_extra_ce"]["norm"] == 0
            assert result["gradient"]["encoders.A"]["weighted_text_ce"]["norm"] == 0
            assert result["gradient"]["encoders.T"]["weighted_text_ce"]["norm"] > 0


@pytest.mark.parametrize("arm", ARMS)
def test_seed100_matches_frozen_loader_and_diagnostics(arm, fixtures):
    prepared, state, tapes, init, _, _ = fixtures
    old = CandidateRuntime(arm, prepared.datasets, experiment={}, data_identity=prepared.identity["data_identity"],
                           git_head=prepared.identity["git_head"], synthetic=True)
    assert old.audit_sampler(epochs=2) == tapes["100"]
    assert old.initialization["all_sha256"] == init[job_key(100, arm)]["all_sha256"]
    assert old.initialization["first_update_rng"] == init[job_key(100, arm)]["first_update_rng"]
    previous = old.diagnose()
    new = prepared.runtime(100, arm, state, tapes["100"])
    assert new.diagnose() == previous


def snapshot(path):
    return load_checkpoint(path / "checkpoints/last_model.pt", torch.device("cpu"))


def equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(equal_tree(a, b) for a, b in zip(left, right))
    if hasattr(left, "tolist"):
        return left.tolist() == right.tolist()
    return left == right


def test_training_resume_matches_continuous_and_rejects_foreign_checkpoint(fixtures, artifact_dir):
    prepared, state, tapes, init, _, _ = fixtures
    seed, arm = 42, ARMS[1]

    def runtime():
        return prepared.runtime(seed, arm, state, tapes[str(seed)])

    continuous, interrupted = (artifact_dir / name for name in ("continuous", "interrupted"))
    expected = train_arm(runtime(), continuous, epochs=2)
    assert train_arm(runtime(), interrupted, epochs=2, stop_after=1) is None
    first = snapshot(interrupted)
    assert first["epoch"] == first["optimizer_steps"] == 1
    foreign = prepared.runtime(2024, arm, state, tapes["2024"])
    with pytest.raises(ValueError, match="identity mismatch"):
        foreign.validate_checkpoint(first)
    wrong_tape = prepared.runtime(seed, arm, state, tapes["2024"])
    with pytest.raises(ValueError, match="identity mismatch"):
        wrong_tape.validate_checkpoint(first)
    actual = train_arm(runtime(), interrupted, epochs=2, resume=True)
    assert read_completed(runtime(), interrupted, epochs=2) == actual
    assert actual["Best"] == expected["Best"] and actual["E30"] == expected["E30"]
    assert actual["batch_pairing"] == expected["batch_pairing"]
    assert actual["history"][0]["steps"][0]["rng_before_sha256"] == json_identity(init[job_key(seed, arm)]["first_update_rng"])
    for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "selector", "batch_pairing"):
        assert equal_tree(snapshot(continuous)[key], snapshot(interrupted)[key]), key
    with pytest.raises((FileExistsError, ValueError)):
        train_arm(runtime(), interrupted, epochs=2)


def test_batch_lock_rejects_concurrent_owner(artifact_dir):
    path = artifact_dir / "shared.lock"
    with batch_lock(path):
        with pytest.raises((OSError, ValueError)):
            with batch_lock(path):
                pytest.fail("conflicting owner acquired the lock")
    with batch_lock(path):
        assert path.is_file()


def test_seed_grid_denominator_and_incomplete_f0():
    metrics = ("accuracy", "weighted_f1", "macro_f1", "uar")
    rows = [{"seed": s, "arm": a, "endpoint": p, **dict.fromkeys(metrics, .71 if a == ARMS[1] else .70)}
            for s in SEEDS for a in ARMS for p in POINTS]
    reference = {"seed": 100, "arm": "F0", "endpoint": "Best", **dict.fromkeys(metrics, .70)}
    summaries, deltas, paired, gate = seed_summary([*rows, reference], "formal")
    n0, = [r for r in paired if r["endpoint"] == "Best" and r["metric"] == "weighted_f1" and r["control"] == ARMS[0]]
    assert n0["n_seeds"] == 5 and n0["df"] == 4 and n0["wins"] == 5
    assert n0["mean_pp"] == pytest.approx(1) and n0["sample_sd_pp"] == 0
    assert gate["p_minus_n0_pass"] is True and gate["p_minus_f0_pass"] is None
    assert gate["f0_certified_seeds"] == 1 and gate["decision"] == "REVIEW_INCOMPLETE_F0"
    assert len(deltas) == 5 * 3 * 4 + 2 * 4
    assert any(r["arm"] == "F0" and r["n_seeds"] == 1 for r in summaries)
    with pytest.raises(ValueError, match="duplicated"):
        seed_summary([*rows, rows[0]], "formal")


def test_missing_fusion_archive_has_per_seed_status():
    results = certify_fusion(None, None)
    assert list(results) == list(SEEDS)
    assert all(row["status"] == "ASSET_UNAVAILABLE" for row in results.values())


def test_wrong_outer_sha_rejected_before_parsing(artifact_dir):
    bad = artifact_dir / "bad.tar.gz"
    bad.write_bytes(b"error fixture")
    with pytest.raises(ValueError, match="outer SHA256"):
        certify_seed100(bad)


def test_real_archives_when_supplied():
    if not os.environ.get("MERC_DESIGN003_SEED100_ARCHIVE") or not os.environ.get("MERC_DESIGN003_FUSION_ARCHIVE"):
        pytest.skip("real archives supplied separately from the lightweight review")
    verified = certify_seed100(Path(os.environ["MERC_DESIGN003_SEED100_ARCHIVE"]))
    assert verified["certificate"]["status"] == "CERTIFIED_ARCHIVE"
    assert len(verified["entries"]) == 980
    assert all(run["endpoints"]["Best"]["epoch"] == 11 for run in verified["certificate"]["runs"].values())
    refs = certify_fusion(Path(os.environ["MERC_DESIGN003_FUSION_ARCHIVE"]), verified)
    assert refs[100]["status"] == "CERTIFIED" and refs[100]["Best"]["epoch"] == 21
    assert [s for s, r in refs.items() if r["status"] == "REFERENCE_ONLY"] == [42, 2024, 2026, 3407]
    assert len({json_identity(r["pairing"]["train"]) for r in refs.values()}) == 5


def test_preflight_receipt_state_binding(artifact_dir):
    args = SimpleNamespace(mode="formal", experiment_date="20261130", batch_id="formal_test", approved_head="a" * 40)
    file = artifact_dir / "preflight.json"
    state = {"identity": {"git_head": args.approved_head}, "identity_sha256": "a" * 64}
    receipt = {**HOLD, "task": TASK, "status": "PASS", "optimizer_updates": 0,
               "experiment_date": args.experiment_date, "batch_id": args.batch_id,
               "identity_sha256": state["identity_sha256"], "git_head": args.approved_head}
    cli.write_json_atomic(file, receipt)
    args.preflight_sha = state["preflight_sha256"] = cli.sha256_file(file)
    paths = SimpleNamespace(manifest_root=artifact_dir)
    assert cli.approve_receipt(args, paths, state) == receipt
    cli.write_json_atomic(file, {**receipt, "status": "PARTIAL"})
    with pytest.raises(ValueError, match="exact matching PASS"):
        cli.approve_receipt(args, paths, state)
