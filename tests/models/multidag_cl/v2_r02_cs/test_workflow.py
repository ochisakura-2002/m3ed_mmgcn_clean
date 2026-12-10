import json
from pathlib import Path
from uuid import uuid4

import pytest

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.workflows.benchmarks import run_merc_v2_r02_cs as cli


def test_analysis_failure_can_resume_without_another_update(monkeypatch):
    # Keep Torch's Windows checkpoint names short even inside a candidate snapshot.
    name = f"a-{uuid4().hex[:8]}"
    root = Path("tmp/r2_implementation_002/t")
    batch = ["--experiment-date", "20261209", "--batch-id", name, "--synthetic-root", str(root)]
    top = root.resolve() / "20261209/merc_v2_r02_cs_synthetic"
    manifest = top / "manifests/batches" / name
    result = top / "runs" / f"v2_r02_cs_s100_{name}" / "result.json"

    def fail_once(*args, **kwargs):
        raise RuntimeError("synthetic analysis fault")

    with monkeypatch.context() as fixture:
        fixture.setattr(cli, "export", fail_once)
        assert cli.main(["smoke", *batch, "--epochs", "1"]) == 5
    digest = sha256_file(result)
    state = json.loads((manifest / "state.json").read_bytes())
    assert state["phase"] == "analysis_failed" and state["failure"]["detail"] == "synthetic analysis fault"
    assert cli.main(["resume-training", *batch, "--synthetic"]) == 5

    def forbidden(*args, **kwargs):
        pytest.fail("analysis resume called the training transaction")

    with monkeypatch.context() as fixture:
        fixture.setattr(cli, "train_arm", forbidden)
        assert cli.main(["resume-analysis", *batch, "--synthetic"]) == 0
    assert sha256_file(result) == digest
    state = json.loads((manifest / "state.json").read_bytes())
    assert state["phase"] == "complete" and state["archive"]["updates"] == 1
    assert cli.main(["collect", *batch, "--synthetic"]) == 0
    assert cli.main(["status", *batch, "--synthetic"]) == 0
    assert cli.main(["smoke", *batch, "--epochs", "1"]) == 5
    assert sha256_file(result) == digest


def test_gpu_gate_rejects_coverage_status_and_modified_receipt():
    root = Path("tmp/r2_implementation_002/test_cases") / f"coverage-gate-{uuid4().hex}"
    root.mkdir(parents=True)
    path = root / "pairing_coverage.json"
    paths = type("Paths", (), {"manifest_root": root})()
    source = {"file": "fixture"}
    receipt = {**HOLD, "source_sha256": json_identity(source), "mode": "formal", "status": "BELOW_TARGET",
               "gates": {"overall_at_least_70pct": False}, "batches": [{}] * 210}
    write_json_atomic(path, receipt)
    state = {"pairing_sha256": sha256_file(path)}
    with pytest.raises(ValueError, match="coverage has not passed"):
        cli._coverage_receipt(paths, state, source)
    receipt["status"] = "PASS"
    write_json_atomic(path, receipt)
    with pytest.raises(ValueError, match="receipt hash differs"):
        cli._coverage_receipt(paths, state, source)
