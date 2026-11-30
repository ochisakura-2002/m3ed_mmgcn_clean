"""Read-only E1 adapter for the reviewed F0 and PIL Stage A/B contracts."""

import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import PROJECTION_MANIFEST, validate_hold
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import (
    ROOT, load_inputs, read_config, read_reference, read_state,
)
from scripts.runtime.multidag_cl_group_isolated.protocol import read_frozen, read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_pil_screen import InvalidRun
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.confirm import SOURCE_SCOPE
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_FRONTEND_SOURCE
from scripts.workflows.benchmarks.original_dev_stage_b import canonical
from scripts.workflows.benchmarks.run_original_dev_alignment import AUDITED_SOURCE, arm_run
from scripts.workflows.benchmarks.run_pil_screen import (
    D0_BATCH, D0_ROOT, F0_RUN, PROJECTION_SHA, STAGE_A_SHA, history_paths, select_baseline,
    verify_shared_control,
)


def verify_frozen_f0_source():
    # The historical scope includes models/multidag_cl recursively. E1 adds a
    # separate lineage there, so exclude only that namespace from the comparison.
    scope = (*SOURCE_SCOPE, F0_FRONTEND_SOURCE, "scripts/runtime/multidag_cl_fusion", "datasets/iemocap/ta_v0_dataset.py",
             ":(exclude)scripts/runtime/multidag_cl_fusion/original_dev_alignment.py",
             ":(exclude)models/multidag_cl/e1")
    command = ["git", "diff", "--quiet", AUDITED_SOURCE, "--", *scope]
    outcome = subprocess.run(command, cwd=ROOT, check=False).returncode
    if outcome > 1:
        raise subprocess.CalledProcessError(outcome, command)
    if outcome:
        raise ValueError("F0 source differs from the audited G4 freeze checkout")


def source_environment(stage):
    # PIL measures its historical import closure through sys.modules. Isolate
    # the collector so E1 imports never enter the reviewed D/PIL comparison.
    code = ("import json, sys; "
            "from scripts.workflows.benchmarks.run_pil_screen import source_environment; "
            "from scripts.runtime.multidag_cl_group_isolated.protocol import SEED; "
            "from scripts.runtime.multidag_cl_ta_v0.training import seed_everything; "
            "seed_everything('cuda', SEED); "
            "print(json.dumps(source_environment(json.load(sys.stdin))))")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, input=canonical(stage),
                            capture_output=True, text=True, encoding="utf-8", check=False)
    if result.returncode:
        raise InvalidRun(f"Reviewed D/PIL environment or source check failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def read_registered_inputs(projection_dir):
    frozen, raw = read_frozen(ROOT)
    verify_frozen_f0_source()
    stage_path = ROOT / D0_ROOT / "manifests/batches" / D0_BATCH / "stage_a.json"
    if sha256_file(stage_path) != STAGE_A_SHA:
        raise ValueError("reviewed D Stage A SHA mismatch")
    stage = read_json(stage_path)
    validate_hold(stage)
    if stage["status"] != "PASS" or not stage["numerical_audit"]["numerical_identity"]:
        raise ValueError("reviewed D Stage A numerical identity did not pass")
    historical, best, logs = read_reference(ROOT / F0_RUN, frozen, raw)
    projection_path = projection_dir / PROJECTION_MANIFEST
    if read_json(projection_path)["sha256"] != PROJECTION_SHA:
        raise ValueError("E1 accepts only the frozen Train/Dev projection")
    datasets, entries, projection, summary = load_inputs(projection_dir, frozen, historical, best)
    if canonical(projection) != canonical(stage["projection"]):
        raise ValueError("Train/Dev projection differs from the reviewed D certificate")
    baseline, disposition = select_baseline(read_config(frozen), stage, historical, best, logs, entries)
    return (stage, raw, historical, best, logs, datasets, entries, projection, summary, baseline, disposition)


def certify_weights(control, historical, baseline, disposition):
    f0_path = ROOT / F0_RUN / "checkpoints/best_model.pt"
    f0_sha = sha256_file(f0_path)
    if f0_sha != historical["best_checkpoint_sha256"]:
        raise ValueError("historical F0 Best checkpoint SHA mismatch")
    f0_state = load_checkpoint(f0_path, torch.device("cpu"))["model_state_dict"]
    control.model.load_state_dict(f0_state, strict=True)
    hashes = {str(f0_path.relative_to(ROOT)): f0_sha}
    if baseline is None:
        return hashes, baseline, disposition
    run = arm_run(history_paths(), "D0")
    d0_best = run / "checkpoints/best_model.pt"
    d0_state = load_checkpoint(d0_best, torch.device("cpu"))["model_state_dict"]
    if f0_state.keys() != d0_state.keys() or any(
        (not torch.equal(value, d0_state[key])) if isinstance(value, torch.Tensor) else value != d0_state[key]
        for key, value in f0_state.items()
    ):
        raise ValueError("reviewed D0 and original F0 Best checkpoint states differ")
    manifest = read_json(run / "manifests/run_manifest.json")
    record = read_json(run / "manifests/alignment_snapshots.json")["epoch_30"]
    if (record["epoch"], record["optimizer_steps"], record["epoch_complete"]) != (30, 210, True):
        raise ValueError("D0 E30 checkpoint does not match the frozen endpoint")
    expected_path = run / "checkpoints/alignment/epoch_30.pt"
    try:
        endpoint = read_state(run, "epoch_30", record, manifest["experiment"], control.model)
    except FileNotFoundError as error:
        if (error.filename is None or Path(error.filename).absolute() != expected_path.absolute()
                or os.path.lexists(expected_path)):
            raise
        return hashes, None, {"arm": "CTRL", "status": "ONE_SHARED_OFF_REQUIRED",
                              "d0_reuse_blocker": f"ASSET_UNAVAILABLE: {error}"}
    control.model.load_state_dict(endpoint, strict=True)
    baseline["checkpoints"][str(run / record["path"])] = record["sha256"]
    return {**hashes, **baseline["checkpoints"]}, baseline, disposition


def verify_trained_control(result, reference_logs, reference_best):
    historical_fields = set(reference_best["predictions"][0])
    best = {**result["Best"], "predictions": [
        {key: row[key] for key in historical_fields} for row in result["Best"]["predictions"]
    ]}
    verify_shared_control({**result, "Best": best}, reference_logs, reference_best)


def failure_class(error):
    if "UNSUPPORTED_SCHEMA" in str(error):
        return "UNSUPPORTED_SCHEMA"
    if isinstance(error, FileNotFoundError):
        return "ASSET_UNAVAILABLE" if error.filename and not os.path.lexists(error.filename) else "ENGINEERING_ERROR"
    if isinstance(error, ValueError):
        return "IDENTITY_MISMATCH"
    return "ENGINEERING_ERROR"
