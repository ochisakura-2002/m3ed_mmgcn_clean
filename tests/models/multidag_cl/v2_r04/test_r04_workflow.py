from io import BytesIO
import json
import tarfile
from uuid import uuid4

import numpy as np
import pytest
import torch

from scripts.analysis.models.multidag_cl.v2_r04_analysis import decide, verify
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import write_json_atomic
from scripts.runtime.multidag_cl_v2_r04.spec import CONFIG, GROUP, ROOT
from scripts.workflows.benchmarks import run_merc_v2_r03 as lifecycle
from scripts.workflows.benchmarks import run_merc_v2_r04 as cli
from utils.output_paths import resolve_output_paths


@pytest.fixture
def case():
    root = ROOT / "tmp/r2_implementation_004/test_cases" / uuid4().hex[:12]
    root.mkdir(parents=True)
    return root


def rc(root, action, batch, *args):
    return cli.main([action, "--experiment-date", "20261210", "--batch-id", batch, "--synthetic-root", str(root), *args])


def paths(root, batch):
    return resolve_output_paths(output_base=root, experiment_date="20261210", experiment_group=f"{GROUP}_synthetic",
                                batch_id=batch, run_id=f"v2_r04_s100_{batch}")


def test_on_off_lifecycle_resume_and_failure_gates(case, monkeypatch):
    report = {}
    exporter = cli.export
    off = case / "off.yaml"
    off.write_text(CONFIG.read_text(encoding="utf-8").replace("enabled: true", "enabled: false"), encoding="utf-8")
    try:
        assert rc(case, "smoke", "continuous", "--epochs", "3") == 0
        assert rc(case, "smoke", "off", "--epochs", "3", "--config", str(off)) == 0
        assert rc(case, "smoke", "recovered", "--epochs", "3", "--stop-after", "1") == 0
        assert rc(case, "status", "recovered", "--synthetic") == 0
        assert rc(case, "resume-analysis", "recovered", "--synthetic") != 0
        recovered = paths(case, "recovered")

        def interrupted(*args, **kwargs):
            raise OSError("synthetic interruption before analysis publication")

        monkeypatch.setattr(cli, "export", interrupted)
        assert rc(case, "resume-training", "recovered", "--synthetic") != 0
        state = json.loads((recovered.manifest_root / "state.json").read_bytes())
        assert state["phase"] == "analysis" and "interruption" in state["failure"]["detail"]
        assert rc(case, "resume-training", "recovered", "--synthetic") != 0
        monkeypatch.setattr(cli, "export", exporter)
        assert rc(case, "resume-analysis", "recovered", "--synthetic") == 0
        assert rc(case, "collect", "recovered", "--synthetic") == 0
        assert rc(case, "collect", "off", "--synthetic", "--config", str(off)) == 0
        assert rc(case, "smoke", "recovered") != 0

        continuous = paths(case, "continuous")
        for filename in ("best_model.pt", "last_model.pt"):
            a, b = [load_checkpoint(run / "checkpoints" / filename, torch.device("cpu")) for run in
                    (continuous.run_root, recovered.run_root)]
            assert _state_identity(a["model_state_dict"]) == _state_identity(b["model_state_dict"])
            torch.testing.assert_close(a["optimizer_state_dict"], b["optimizer_state_dict"], rtol=0, atol=0)
            for field in ("selector", "batch_pairing"):
                assert a[field] == b[field]
            left, right = a["rng_state"], b["rng_state"]
            assert left["python"] == right["python"] and torch.equal(left["torch"], right["torch"])
            np.testing.assert_equal(left["numpy"], right["numpy"])
            steps = lambda data: [{k: v for k, v in step.items() if k != "update_seconds"}
                                  for epoch in data["history"] for step in epoch["steps"]]
            assert steps(a) == steps(b)
        a, b = [json.loads((run.run_root / "result.json").read_bytes()) for run in (continuous, recovered)]
        assert all(a[k]["predictions"] == b[k]["predictions"] for k in ("Best", "E30"))
        baseline = json.loads((paths(case, "off").run_root / "result.json").read_bytes())
        assert a["initialization"] == baseline["initialization"] and a["batch_pairing"] == baseline["batch_pairing"]
        for on_step, off_step in zip(steps(a), steps(baseline)):
            assert all(on_step[key] == off_step[key] for key in ("dropout", "rng_before_sha256", "rng_after_sha256"))
        assert a["history"][0]["steps"][0]["objective"] == baseline["history"][0]["steps"][0]["objective"]
        for batch in ("continuous", "off", "recovered"):
            directory = paths(case, batch).analysis_root
            archive = directory.with_name(directory.name + ".tar.gz")
            report[batch] = verify(archive)
            assert report[batch]["updates"] == 3
            assert cli.main(["verify", str(archive)]) == 0
        modified = case / "tampered.tar.gz"
        with tarfile.open(archive, "r:gz") as source, tarfile.open(modified, "w:gz") as target:
            for member in source.getmembers():
                content = source.extractfile(member)
                if member.name == "decision.json":
                    content = BytesIO(b"{}")
                    member.size = 2
                target.addfile(member, content)
        with pytest.raises(ValueError, match="SHA"):
            verify(modified)
        write_json_atomic(case / "recovery_evidence.json", {**report, "exact": ["model", "AdamW", "RNG", "selector", "sampler",
            "step records excluding wall time", "Best and endpoint predictions"],
            "gates": ["premature analysis", "committed training replay", "batch collision", "tampered archive"]})
    finally:
        monkeypatch.setattr(cli, "export", exporter)


def test_refuses_without_approval_and_history(case):
    args = ["--experiment-date", "20261210", "--batch-id", "no_approval"]
    with pytest.raises(SystemExit) as missing:
        lifecycle.parse(["real-structure-preflight", *args], batch_type=cli.Batch)
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as formal:
        lifecycle.parse(["run", *args, "--approved-head", "0" * 40, "--preflight-sha", "0" * 64], batch_type=cli.Batch)
    assert formal.value.code == 2
    assert cli.main(["history-check", "--original-archive", str(case / "absent_original"),
                    "--paired-archive", str(case / "absent_paired")]) == 3


def test_protocol_a_thresholds_apply_to_original_best():
    v1 = {"accuracy": 695 / 980, "weighted_f1": .7059162689688828}
    assert decide({"accuracy": 699 / 980, "weighted_f1": .713}, v1, 699)["status"] == "REVIEW"
    assert decide({"accuracy": 700 / 980, "weighted_f1": .713}, v1, 700)["status"] == "GO"
    assert decide({"accuracy": 705 / 980, "weighted_f1": .713}, v1, 705)["status"] == "STRONG_GO"
