import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r04.spec import ROOT, SCHEMA, TASK, UPDATES
from scripts.workflows.benchmarks import summarize_merc_v2_r04_preflight as summary
from scripts.workflows.benchmarks.run_merc_v2_r04 import Batch


def write_fixture(directory, head, *, native_outside=0, ratio=1.2, mandatory=True,
                  memory=2 << 30, disk=1 << 30, test_count=0, inference_count=0):
    """Use the real receipt writer with explicitly fabricated formal probe evidence."""
    directory.mkdir(parents=True)
    paths = SimpleNamespace(manifest_root=directory, run_root=directory / "run", analysis_root=directory / "analysis")
    batch = Batch(None, paths, {"git_head": head, "mode": "formal"})
    batch.state = {**HOLD, "task": TASK, "schema": f"{SCHEMA}_batch_v1", "mode": "formal",
                   "source_sha256": batch.source_sha, "date": "20261211", "batch_id": directory.name, "git_head": head}
    history = {"status": "CERTIFIED", "assets": {
        name: {"status": "BYTE_IDENTITY_PASS", "sha256": "c" * 64} for name in ("paired", "original")},
        "identity": {"sampler_sha256": "d" * 64, "p_initialization_sha256": "e" * 64,
                     "first_training_rng_sha256": "f" * 64, "source_policy": {"protected_files": 42}}}
    structure = {"population": {"train": {"dialogues": 100, "utterances": 4830},
                                "dev": {"dialogues": 20, "utterances": 980}},
                 "projection_sha256": {"train_dev_tav.pkl": "a" * 64}, "batches": [{}] * UPDATES,
                 "sampler_sha256": "d" * 64, "history": history, "test_forward_count": test_count}
    digest = batch.write_receipt("structure", structure)
    batch.commit("structure_passed", structure_sha256=digest)
    zero = {"outside": 0, "values": 8, "max_absolute": 0.0, "max_tolerance_ratio": 0.0}
    path = {"logits": zero, "argmax_changes": 0, "numeric": {"current_coeff": zero, "h0": zero},
            "metadata": {"padding": True}}
    probes = {
        "optimizer_updates": 0, "real_inferences": inference_count,
        "initial_gradients": {"logits_bitwise": True, "l0_bitwise": True, "rng_preserved": True,
                              "shared_preclip_gradients_bitwise": True, "first_gradient_norms": {"J_S": 0.05}},
        "first_update": {"logits_bitwise": True, "batch_shape": [16, 96], "signature": ["f" * 64]},
        "private_initialization": {"seed": 10000404, "sha256": "b" * 64},
        "mathematics": {"comparisons": {"logits": zero}, "zero_support": {"padding": True}},
        "mixed_derivatives": {"current_same": -1.0, "current_same_other": -.5, "analytic": [-1.0, -.5]},
        "source_gradients": {name: {"future_padding_other_dialogue_max": 0.0} for name in ("injection_s", "injection_o")},
        "deployment": {
            "length": 128, "tolerance": {"atol": 1e-6, "rtol": 1e-5}, "step_interleaved_and_reset_exact": True,
            "fixed_h0": {"step_logits": zero}, "domain": {name: {"prefix": zero} for name in ("dense", "scan")},
            "path_parity": {"required_pass": mandatory, "all_native_tensor_bounds_pass": True,
                            "deploy_dense_equal": True, "scan": path, "step": path},
            "source_and_cache": {"scan": {}, "step": {"cache": {
                "C2": {**zero, "outside": native_outside, "max_absolute": 8e-6, "max_tolerance_ratio": 2.0}}}},
        },
        "resources": {
            "device": "cuda:0", "cuda_free_before_bytes": memory, "output_disk_free_bytes": disk,
            "optimizer_updates": 0, "real_inferences": 0, "step_p95_ratio": ratio, "step_p95_review_target": 1.25,
            "step_p95_meets_review_target": ratio <= 1.25, "V1": {"step_p95_ms": 10.0},
            "R04": {"step_p95_ms": 10.0 * ratio, "train_peak_allocated_bytes": 1 << 30, "adamw_two_moment_bytes": 1 << 20},
        },
    }
    preflight = batch.write_receipt("preflight", {"mode": "formal", "structure_sha256": digest,
        "history": history, "sampler_sha256": "d" * 64, "rng_chain_sha256": "1" * 64, "environment": {"gpu": "V100"},
        "initialization": {"all_sha256": "e" * 64}, "probes": probes})
    batch.commit("preflight_passed", preflight_sha256=preflight)


@pytest.fixture
def directory():
    return ROOT / "tmp/r2_implementation_004/test_cases" / f"summary_{uuid4().hex[:12]}"


@pytest.mark.parametrize(("options", "status"), [
    ({}, "PASS"),
    ({"native_outside": 2}, "PASS WITH ISSUES"),
    ({"ratio": 1.4}, "PASS WITH ISSUES"),
    ({"native_outside": 2, "ratio": 1.4}, "PASS WITH ISSUES"),
    ({"mandatory": False, "native_outside": 2}, "FAIL"),
    ({"memory": 1 << 30}, "FAIL"),
    ({"disk": 1}, "FAIL"),
    ({"test_count": 1}, "FAIL"),
    ({"inference_count": 1}, "FAIL"),
])
def test_read_only_summary(directory, capsys, options, status):
    head = summary.git("rev-parse", "HEAD")
    write_fixture(directory, head, **options)
    files = {path.name: sha256_file(path) for path in directory.iterdir()}
    assert summary.main([str(directory)]) == int(status == "FAIL")
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == status and report["head"] == head
    assert report["batch_state"]["phase"] == "preflight_passed"
    assert report["receipt_sha256"] == {name: digest for name, digest in files.items() if name != "state.json"}
    assert report["step_p95"]["ratio"] == options.get("ratio", 1.2)
    assert bool(report["native_tensor_exceedances"]) == bool(options.get("native_outside"))
    assert {path.name: sha256_file(path) for path in directory.iterdir()} == files


def test_missing_receipt_stale_head_and_byte_tamper(directory):
    head = "0" * 40
    write_fixture(directory, head)
    assert summary.summarize(directory, "1" * 40)["status"] == "FAIL"
    preflight = directory / "preflight.json"
    preflight.write_bytes(preflight.read_bytes() + b"\n")
    report = summary.summarize(directory, head)
    assert report["status"] == "FAIL"
    assert "preflight.json bytes differ from the registered SHA256" in report["errors"]
    preflight.unlink()
    state_path = directory / "state.json"
    state = json.loads(state_path.read_bytes())
    state["failure"] = {"status": "IDENTITY_MISMATCH", "detail": "simulated history failure"}
    write_json_atomic(state_path, state)
    report = summary.summarize(directory, head)
    assert report["status"] == "FAIL"
    assert report["batch_state"]["failure"] == state["failure"]
