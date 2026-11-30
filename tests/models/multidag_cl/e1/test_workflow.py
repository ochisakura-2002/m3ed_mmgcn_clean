"""Actual E1 batch state, preflight gates and reporting-only recovery."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_e1 import history
from scripts.runtime.multidag_cl_e1.history import failure_class, verify_frozen_f0_source
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import save_checkpoint_atomic
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from scripts.workflows.benchmarks import run_merc_e1 as e1
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from tests.models.multidag_cl.tav_full_audit_v1.conftest import artifact_dir
from utils.output_paths import resolve_output_paths


def test_actual_batch_analysis_retry_and_publish(artifact_dir, monkeypatch):
    flags = ["--smoke-root", str(artifact_dir), "--experiment-date", "20261129", "--batch-id", "analysis-retry"]
    paths = resolve_output_paths(output_base=artifact_dir, experiment_date="20261129",
                                 experiment_group=e1.SMOKE_GROUP, batch_id="analysis-retry")
    state_path = paths.manifest_root / "state.json"
    export = e1.export_bundle
    publish = e1.publish

    def disk_failure(*_):
        raise OSError("injected failure before sealing")

    def crossing_publication(*_):
        raise OSError("injected failure after sealing")

    monkeypatch.setattr(e1, "export_bundle", disk_failure)
    with pytest.raises(OSError, match="before sealing"):
        e1.main(["smoke", *flags, "--smoke-epochs", "1"])
    state = e1.read_json(state_path)
    assert state["phase"] == "analysis" and state["training"] == "COMPLETE"
    assert state["analysis_export"] == "ANALYSIS_ARCHIVE_PENDING"
    assert all(state[key] == value for key, value in HOLD.items())
    results = {path: sha256_file(path) for path in paths.runs_root.glob("*/result.json")}
    assert len(results) == 5
    with pytest.raises(ValueError, match="already exists"):
        e1.main(["smoke", *flags])
    lock = paths.manifest_root / ".lock"
    with batch_lock(lock), pytest.raises(OSError if e1.os.name == "nt" else ValueError):
        e1.main(["resume-analysis", *flags])

    monkeypatch.setattr(e1, "export_bundle", export)
    monkeypatch.setattr(e1, "publish", crossing_publication)
    with pytest.raises(OSError, match="after sealing"):
        e1.main(["resume-analysis", *flags])
    assert e1.read_json(state_path)["phase"] == "publishing"

    monkeypatch.setattr(e1, "export_bundle", disk_failure)
    monkeypatch.setattr(e1, "publish", publish)
    assert e1.main(["resume-analysis", *flags]) == 0
    assert e1.main(["status", *flags]) == 0
    assert e1.main(["collect", *flags]) == 0
    published = e1.read_json(state_path)
    assert published["phase"] == "complete" and published["plot_ready"] == "YES"
    assert results == {path: sha256_file(path) for path in results}
    assert all(record["status"] == "PASS" for record in published["arms"].values())


def test_preflight_receipt_cannot_trigger_unapproved_fallback(artifact_dir):
    paths = SimpleNamespace(manifest_root=artifact_dir)
    tape_path, receipt_path = artifact_dir / "sampler_tape.json", artifact_dir / "preflight.json"
    write_json_atomic(tape_path, {"fixture": "synthetic sampler evidence only"})
    identity = {"mode": "synthetic_receipt_fixture"}
    receipt = {**HOLD, "identity": identity, "batch_id": "fixture", "experiment_date": "20261129",
               "optimizer_updates": 0, "status": "REVIEW_MISSING_CTRL", "shared_off_parity": {"same_shape": True},
               "sampler_sha256": sha256_file(tape_path)}
    write_json_atomic(receipt_path, receipt)
    state = {"preflight_sha256": sha256_file(receipt_path)}
    args = SimpleNamespace(batch_id="fixture", experiment_date="20261129", preflight_sha256=state["preflight_sha256"],
                           approve_missing_ctrl=False)
    prepared = SimpleNamespace(identity=identity, baseline=None)
    with pytest.raises(ValueError, match="explicit user approval"):
        e1.checked_preflight(args, paths, state, prepared)
    args.approve_missing_ctrl = True
    e1.checked_preflight(args, paths, state, prepared)
    prepared.baseline = {"fixture": "present"}
    with pytest.raises(ValueError, match="explicit user approval"):
        e1.checked_preflight(args, paths, state, prepared)
    args.preflight_sha256 = "0" * 64
    with pytest.raises(ValueError, match="receipt"):
        e1.checked_preflight(args, paths, state, prepared)
    assert failure_class(FileNotFoundError(2, "missing", str(artifact_dir / "absent"))) == "ASSET_UNAVAILABLE"
    assert failure_class(AttributeError("wrong historical symbol")) == "ENGINEERING_ERROR"
    assert failure_class(ValueError("UNSUPPORTED_SCHEMA: missing field")) == "UNSUPPORTED_SCHEMA"
    assert failure_class(ValueError("wrong SHA")) == "IDENTITY_MISMATCH"


def test_real_frozen_scope_and_preflight_synthetic_probe():
    torch.set_num_threads(1)
    verify_frozen_f0_source()
    config, arm_configs = e1.recipe()
    prepared = e1.prepare_synthetic(config, arm_configs)
    args = SimpleNamespace(batch_id="prefix", experiment_date="20261129")
    for arm in (e1.CONTROL, *e1.ARMS):
        result = e1.probe_causality(prepared.runtime(arm, args))
        assert result["optimizer_updates"] == 0 and result["tested_prefix_lengths"] == [1, 2, 3, 4]
        assert result["checked_auxiliary_logits"] == (arm in ("B0", "B"))


def test_authenticate_f0_and_d0_checkpoint_bytes_and_exact_missing_endpoint(artifact_dir, monkeypatch):
    torch.set_num_threads(1)
    config, arm_configs = e1.recipe()
    prepared = e1.prepare_synthetic(config, arm_configs)
    args = SimpleNamespace(batch_id="historical-weight-fixture", experiment_date="20261129")
    control = prepared.runtime(e1.CONTROL, args)
    f0_run = Path("frozen_f0")
    paths = SimpleNamespace(runs_root=artifact_dir / "runs", manifest_root=artifact_dir / "manifests/reference")
    monkeypatch.setattr(history, "ROOT", artifact_dir)
    monkeypatch.setattr(history, "F0_RUN", f0_run)
    monkeypatch.setattr(history, "history_paths", lambda: paths)
    run = history.arm_run(paths, "D0")
    f0 = artifact_dir / f0_run / "checkpoints/best_model.pt"
    d0 = run / "checkpoints/best_model.pt"
    end_relative = "checkpoints/alignment/epoch_30.pt"
    endpoint = run / end_relative
    weights = control.model.state_dict()
    save_checkpoint_atomic(f0, {"model_state_dict": weights})
    save_checkpoint_atomic(d0, {"model_state_dict": weights})
    (run / "manifests").mkdir()
    experiment = {"arm": "D0", "fixture": True}
    write_json_atomic(run / "manifests/run_manifest.json", {"experiment": experiment})
    record = {"epoch": 30, "optimizer_steps": 210, "epoch_complete": True}
    save_checkpoint_atomic(endpoint, {**record, "identity": experiment, "model_state_dict": weights})
    write_json_atomic(run / "manifests/alignment_snapshots.json",
                      {"epoch_30": {**record, "path": end_relative, "sha256": sha256_file(endpoint)}})
    reference = {"best_checkpoint_sha256": sha256_file(f0)}
    baseline = {"checkpoints": {d0.as_posix(): sha256_file(d0)}}
    verified, actual, disposition = history.certify_weights(control, reference, baseline, {"status": "CERTIFIED_REUSE"})
    assert len(verified) == 3 and actual["checkpoints"][str(endpoint)] == sha256_file(endpoint)
    assert disposition["status"] == "CERTIFIED_REUSE"
    endpoint.write_bytes(b"unexpected endpoint bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        history.certify_weights(control, reference, baseline, disposition)
    endpoint.rename(endpoint.with_suffix(".corrupt"))
    verified, actual, disposition = history.certify_weights(control, reference, baseline, disposition)
    assert len(verified) == 1 and actual is None
    assert disposition["status"] == "ONE_SHARED_OFF_REQUIRED" and "ASSET_UNAVAILABLE" in disposition["d0_reuse_blocker"]
