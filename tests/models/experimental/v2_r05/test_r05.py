"""R05 gate coverage using generated features and generated archive fixtures."""

from argparse import Namespace
from copy import deepcopy
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tarfile
from uuid import uuid4

import pytest
import torch
import yaml

from models.experimental.v2_r05.model import R05, build_model
from models.experimental.v2_r05.online import Online
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.analysis.models.multidag_cl.v2_r04_analysis import decide
from scripts.runtime.multidag_cl_chain04.checks import step_rows
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_v2_r05 import history
from scripts.runtime.multidag_cl_v2_r05.qualification import qualification
from scripts.runtime.multidag_cl_v2_r05.spec import CONFIG, ROOT
from scripts.workflows.benchmarks import run_merc_v2_r05 as cli


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def work():
    path = ROOT / "tmp/r2_implementation_005/tests" / uuid4().hex
    path.mkdir(parents=True)
    return path


def test_full_qualification():
    data = qualification("cpu")
    assert data["mathematics"]["fd_coordinates"] == 12600
    assert data["deployment"]["path_parity"]["required_pass"]
    assert data["initialization"]["init_true_input_matrix_max_deviation"] > 0
    assert data["initialization"]["common_and_slices_exact"]
    assert data["gradients"]["strict_h0_past_gradient_norm"] > 0


def test_off_and_state_schema():
    inputs, _ = fixture(torch.device("cpu"), lengths=(12, 3))
    original = DeepIntegrated003(PRODUCT).eval()
    off = build_model(enabled=False).eval()
    assert type(off) is DeepIntegrated003
    assert _state_identity(original.state_dict()) == _state_identity(off.state_dict())
    with torch.no_grad():
        assert torch.equal(off(**inputs).logits_ta, original(**inputs).logits_ta)
    on = R05().eval()
    with pytest.raises(ValueError):
        on.load_state_dict(off.state_dict())
    with pytest.raises(ValueError):
        on.deployment().load_state_dict(on.state_dict())
    with pytest.raises(ValueError):
        on.load_state_dict(on.state_dict(), strict=False)
    deploy = post = on.deployment()
    restored = R05(deploy=True).eval()
    restored.load_state_dict(deploy.state_dict())
    with torch.no_grad():
        assert torch.equal(post(**inputs).logits_ta, restored(**inputs).logits_ta)


def test_state_and_protected_output():
    inputs, _ = fixture(torch.device("cpu"), lengths=(12,))
    model = R05(deploy=True).eval()
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([4., 1., 0., 0., 0., 0.]))
        model.history_head[-1].weight.zero_()
        model.history_head[-1].bias.reshape(6, 6).zero_()[:, 1] = 25.
    online = Online(model)
    dense, scan = online.dense(**inputs), online.scan(**inputs)
    assert torch.equal(dense.logits_ta.argmax(-1), torch.zeros_like(dense.mask, dtype=torch.int64))
    assert torch.equal(dense.logits_ta, scan.logits_ta)
    state = online.initial_state()
    for row in step_rows(inputs)[0]:
        before = state.track.sums.clone()
        output, updated = online.step(state, **row)
        assert torch.equal(state.track.sums, before)
        assert output.logits_ta.argmax().item() == 0
        state = updated
    with pytest.raises(ValueError, match="two speakers"):
        online.step(state, **{**step_rows(inputs)[0][0], "speaker_id": 17})
    with pytest.raises(ValueError, match="nonfinite"):
        online.step(state, **{**step_rows(inputs)[0][0], "text_features": torch.full((1024,), float("nan"))})


def test_verdict_thresholds():
    reference = {"accuracy": 695/980, "weighted_f1": .7059162689688828}
    def verdict(correct, wf):
        return decide({"accuracy": correct/980, "weighted_f1": wf}, reference, correct)["status"]
    assert verdict(700, .7109162689688828) == "GO"
    assert verdict(705, .7109162689688828) == "STRONG_GO"
    assert verdict(699, .711) == "REVIEW"
    assert verdict(705, .7109162689688827) == "REVIEW"
    assert verdict(695, .7109162689688828) == "REVIEW"
    assert verdict(700, .7059) == "STOP"


def _read(path):
    return json.loads(path.read_bytes())


def test_lifecycle_recovery_and_collect(work, monkeypatch, capsys):
    common = ["--experiment-date", "20261211", "--synthetic-root", str(work)]

    def run(action, batch, *rest):
        return cli.main([action, *common, "--batch-id", batch, *rest])

    assert run("synthetic-check", "continuous", "--epochs", "2") == 0
    assert run("synthetic-check", "resumed", "--epochs", "2", "--stop-after", "1") == 0
    assert run("status", "resumed", "--synthetic") == 0
    assert "training_paused" in capsys.readouterr().out
    root = work / "20261211/merc_v2_r05_synthetic"
    manifest = root / "manifests/batches/resumed"
    def fail_once(*args, **kwargs):
        raise RuntimeError("synthetic fault after the committed training result")
    with monkeypatch.context() as patch:
        patch.setattr(cli, "export", fail_once)
        assert run("resume-training", "resumed", "--synthetic") == 5
    failures = list(manifest.glob("failure-resume-training-*.json"))
    assert len(failures) == 1 and "RuntimeError" in _read(failures[0])["traceback"]
    assert _read(manifest / "state.json")["phase"] == "analysis"
    assert run("resume-analysis", "resumed", "--synthetic") == 0
    assert run("collect", "resumed", "--synthetic") == 0
    archive = root / "analysis/batches/resumed.tar.gz"
    assert cli.main(["verify", str(archive)]) == 0
    assert cli.main(["preflight-summary", str(manifest)]) == 0
    left, right = [root / f"runs/v2_r05_s100_{name}" for name in ("continuous", "resumed")]
    actual, expected = [_read(run_path / "result.json") for run_path in (right, left)]
    for key in ("Best", "E30", "best_epoch", "optimizer_steps", "batch_pairing", "initialization"):
        assert actual[key] == expected[key]
    a, b = [load_checkpoint(run_path / "checkpoints/last_model.pt", torch.device("cpu")) for run_path in (left, right)]
    assert _state_identity(a["model_state_dict"]) == _state_identity(b["model_state_dict"])
    assert a["selector"] == b["selector"]
    assert a["optimizer_state_dict"].keys() == b["optimizer_state_dict"].keys()
    for key, values in a["optimizer_state_dict"]["state"].items():
        assert all(torch.equal(x, b["optimizer_state_dict"]["state"][key][name]) for name, x in values.items())
    strip_time = lambda update: {k: v for k, v in update.items() if k != "update_seconds"}
    assert [[strip_time(step) for step in epoch["steps"]] for epoch in a["history"]] == [
        [strip_time(step) for step in epoch["steps"]] for epoch in b["history"]]
    assert run("synthetic-check", "resumed", "--epochs", "2") != 0
    assert run("collect", "resumed", "--synthetic") == 0


def test_off_lifecycle_and_approval_gates(work):
    recipe = yaml.safe_load(CONFIG.read_bytes())
    recipe["enabled"] = False
    path = work / "off.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    assert cli.main(["synthetic-check", "--config", str(path), "--experiment-date", "20261211",
                     "--batch-id", "off", "--synthetic-root", str(work), "--epochs", "1"]) == 0
    archive = work / "20261211/merc_v2_r05_synthetic/analysis/batches/off.tar.gz"
    assert cli.main(["verify", str(archive)]) == 0
    with pytest.raises(SystemExit) as rejected:
        cli.main(["run", "--experiment-date", "20261211", "--batch-id", "only_a_parser_test"])
    assert rejected.value.code == 2


def test_historical_cohort_keys_and_hashes(work, monkeypatch):
    old = [{"utterance_id": f"u{i}", "dialogue_id": f"d{i//49}", "true_label": 0,
            "predicted_label": int(i < 285)} for i in range(980)]
    reference = Namespace(paired={"references": {PRODUCT: {"Best": {"predictions": old}}}})
    table = deepcopy(history.FROZEN)
    args = Namespace()
    for index, (key, (arm, _, _, _)) in enumerate(table.items()):
        path = work / f"{key}.tar.gz"
        setattr(args, key + "_archive", path)
        data = StringIO()
        writer = csv.DictWriter(data, fieldnames=("utterance_id", "dialogue_id", "true_label_id",
                                                  "predicted_label_id", "arm", "endpoint"))
        writer.writeheader()
        for current in (PRODUCT, arm):
            for i, row in enumerate(old):
                prediction = row["predicted_label"] if current == PRODUCT else int(i < (274 if index == 2 else 278))
                writer.writerow({"utterance_id": row["utterance_id"], "dialogue_id": row["dialogue_id"],
                                 "true_label_id": 0, "predicted_label_id": prediction, "arm": current, "endpoint": "Best"})
        parts = {"tables/predictions.csv": data.getvalue().encode(),
                 "identity.json": json.dumps({**HOLD, "recipe": {"training": {"seed": 100}}}).encode()}
        parts["analysis_bundle_manifest.json"] = json.dumps({**HOLD, "mode": "formal", "updates": 210,
            "files": {name: sha256(value).hexdigest() for name, value in parts.items()}}).encode()
        with tarfile.open(path, "w:gz") as archive:
            for name, value in parts.items():
                info = tarfile.TarInfo(name)
                info.size = len(value)
                archive.addfile(info, BytesIO(value))
        table[key] = (arm, "", sha256(path.read_bytes()).hexdigest(), len(parts) - 1)
    monkeypatch.setattr(history, "FROZEN", table)
    result = history.cohort(args, reference)
    assert result["count"] == 274 and ["d0", "u0"] in result["keys"]
    with args.r04_archive.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(history.ReferenceError, match="outer SHA"):
        history.cohort(args, reference)
