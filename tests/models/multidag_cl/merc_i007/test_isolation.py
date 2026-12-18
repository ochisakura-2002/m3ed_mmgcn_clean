"""Cross-arm identity and dependency isolation through independent CLI processes."""

import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest

from scripts.runtime.multidag_cl_v2_ahr.reference import digest
from scripts.workflows.benchmarks.run_merc_c005 import validate_approval

ROOT = Path(__file__).resolve().parents[4]
ARMS = {
    "v1r": "V1-R", "v1n": "V1-N", "v1ls": "V1-LS", "pr": "P-R",
    "an": "A-N", "bn": "B-N", "cn": "C-N",
}
EXPERIMENT_DATE = "20261217"


def invoke(key, *args, success=True):
    completed = subprocess.run(
        [sys.executable, "-B", "-m", f"scripts.workflows.benchmarks.run_merc_i007_{key}", *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if success:
        assert completed.returncode == 0, completed.stderr
    else:
        assert completed.returncode != 0, completed.stdout
    return completed


@pytest.mark.parametrize("key,arm", ARMS.items())
def test_help_plan_status_preserve_native_experiment_partitions(key, arm):
    token = uuid4().hex[:12]
    batch = f"syn_{key}_{token}"
    common = ("--synthetic", "--experiment-date", EXPERIMENT_DATE, "--batch-id", batch)
    help_text = invoke(key, "--help").stdout
    assert "audit-prepare" in help_text and "audit-bind" in help_text
    assert all(option not in help_text for option in ("rebuild-history", "--astra-input", "--fix-input"))
    plan = json.loads(invoke(key, "plan", *common).stdout)
    status = json.loads(invoke(key, "status", *common).stdout)
    assert {k: status[k] for k in ("task", "group", "arm", "scope", "batch_id", "run_id")} == {
        "task": "MERC-ASTRA-007-INTEGRATION", "group": "I007", "arm": arm,
        "scope": "synthetic", "batch_id": batch, "run_id": batch,
    }
    assert status["status"] == "NOT_STARTED"
    assert status["test_policy"] == "HOLD"
    for field, expected in (("run", f"runs/{batch}"), ("preflight", f"manifests/batches/{batch}/preflight.json"),
                            ("archive", f"analysis/batches/{batch}.zip")):
        actual = Path(plan[field])
        assert actual.as_posix() == f"tmp/I007/synthetic/{EXPERIMENT_DATE}/I007/{expected}"
        assert not (ROOT / actual).exists()
    assert not (ROOT / Path(plan["preflight"]).parent).exists()
    assert not status.keys() & {"optimizer_updates", "preflight_sha256", "approval_sha256"}


@pytest.mark.parametrize("key", tuple(ARMS))
def test_source_closure_excludes_siblings_tests_and_joint(key):
    response = invoke(key, "audit-source", "--synthetic", "--experiment-date", EXPERIMENT_DATE,
                      "--batch-id", f"syn_{key}_sources")
    files = json.loads(response.stdout)["files_sha256"]
    arm_files = {
        f"configs/multidag_cl/merc_i007_{key}/seed100.yaml",
        f"scripts/workflows/benchmarks/run_merc_i007_{key}.py",
        f"scripts/runtime/multidag_cl_merc_i007_{key}/runtime.py",
        f"scripts/analysis/models/multidag_cl/merc_i007_{key}.py",
        "scripts/runtime/multidag_cl_merc_i007/recipe.py",
        "scripts/runtime/multidag_cl_merc_i007/binding.py",
    }
    if not key.startswith("v1"):
        arm_files.add(f"models/experimental/merc_i007_{key}/model.py")
    assert {path for path in files if "merc_i007" in path} == arm_files
    assert all(files[path] == digest((ROOT / path).read_bytes()) for path in files)


def test_wrong_batch_scope_duplicate_and_abbreviated_options_are_rejected():
    rest = ("--experiment-date", EXPERIMENT_DATE, "--batch-id", "syn_v1n_rejected")
    assert "synthetic scope" in invoke("v1r", "plan", "--synthetic", *rest, success=False).stderr
    assert "duplicate options" in invoke("v1n", "plan", "--synthetic", *rest, "--batch-id=syn_v1n_other",
                                         success=False).stderr
    assert "unrecognized arguments" in invoke("v1n", "plan", "--synthetic", *rest, "--epo=2",
                                              success=False).stderr
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = invoke("v1n", "plan", "--formal", "--experiment-date", EXPERIMENT_DATE,
                 "--batch-id", "I007-S100-B01__V1-R", "--approved-head", head, success=False)
    assert "exact batch" in out.stderr


def test_native_approval_binds_each_arm_scope_and_batch():
    head = "a" * 40
    preflight = "b" * 64
    receipts = {
        key: {"task": "MERC-ASTRA-007-INTEGRATION", "arm": arm, "scope": "synthetic",
              "batch_id": f"syn_{key}_approval", "experiment_date": EXPERIMENT_DATE,
              "source": {"head": head}, "tape": {"train": {"1": [{"valid_targets": 4}]}}}
        for key, arm in ARMS.items()
    }
    for key, receipt in receipts.items():
        expected = {field: receipt[field] for field in ("task", "arm", "scope", "batch_id", "experiment_date")}
        record = {**expected, "seed": 100, "approved": True, "approved_head": head, "preflight_sha256": preflight,
                  "max_updates": 1, "max_targets": 4, "gpu_budget_seconds": 60, "disk_budget_bytes": 4096}
        raw = json.dumps(record).encode()
        assert validate_approval(raw, receipt, preflight) == record
        for other, other_receipt in receipts.items():
            if other != key:
                with pytest.raises(ValueError, match="approval differs"):
                    validate_approval(raw, other_receipt, preflight)
        with pytest.raises(ValueError, match="approval differs"):
            validate_approval(raw, dict(receipt, scope="formal"), preflight)
        with pytest.raises(ValueError, match="approval differs"):
            validate_approval(raw, receipt, "c" * 64)
