from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import tarfile
from uuid import uuid4

import numpy as np
import pytest

from scripts.analysis.models.multidag_cl.e1_analysis import (
    A_FIELDS, B_FIELDS, CLASSES, apply_verdict, export_bundle, verify_bundle,
)
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_group_isolated.evaluation import hard_label_scores
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.training import classification_report
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues


@pytest.fixture
def work_directory():
    parent = (Path(__file__).resolve().parents[4] / "tmp").resolve()
    path = parent / ("e1_analysis_" + uuid4().hex[:10])
    path.mkdir(parents=True, exist_ok=False)
    yield path
    if path.resolve() != path or path.parent != parent or not path.name.startswith("e1_analysis_"):
        raise AssertionError("E1 synthetic cleanup path escaped its workspace")
    shutil.rmtree(path)


@pytest.fixture
def evidence():
    dev = SyntheticDialogues("dev")
    turns = list(turn for index in range(len(dev)) for turn in dialogue_history(dev[index]))
    entries = [(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in turns]
    labels = np.array([label for _, _, label in entries])
    results = {}
    for arm in ("CTRL", "A0", "A", "B0", "B"):
        predictions = []
        logits = np.zeros((len(labels), len(CLASSES)))
        logits[:, 0] = 1
        if arm in {"A", "B"}:
            logits[np.arange(len(labels)), labels] = 2
        probabilities, details = hard_label_scores(logits, labels)
        for raw, logit, probability in zip(turns, logits, probabilities):
            predictions.append({**raw, "logits": logit.tolist(), "probabilities": probability.tolist(),
                                "predicted_label": int(logit.argmax())})
        report = classification_report(labels, logits.argmax(1), loss=float(details["nll"].mean()))
        auxiliary = arm in {"B", "B0"}
        fields = B_FIELDS if auxiliary else A_FIELDS
        diagnostics = [{"utterance_id": uid, **dict.fromkeys(fields, .5)} for uid, *_ in entries]
        endpoint = {**report, "predictions": predictions, "mechanism": diagnostics,
                    "diagnostic_losses": {"text_ce": 1.0, "extra_ce": 2.0} if auxiliary else None}
        steps = [{"step": 1, "valid_targets": len(labels), "hard_ce": 1.0, "objective": 1.4 if auxiliary else 1.0,
                  "text_ce": 1.0 if auxiliary else None, "extra_ce": 2.0 if auxiliary else None,
                  "update_seconds": .2, "gradient_routing_sample": {"paper_encoder.T": {"main_norm": 1.0}}
                  if auxiliary else None}]
        results[arm] = {**HOLD, "history": [{"epoch": 1, "fit": report["metrics"], "dev": report["metrics"],
                                            "steps": steps, "seconds": .3}], "parameter_count": 10,
                        "deployment_parameter_count": 8 if auxiliary else 10, "optimizer_steps": 1,
                        "best_epoch": 1, "Best": endpoint, "E30": deepcopy(endpoint), "experiment": {"arm": arm},
                        "checkpoints": {"best_model.pt": sha256(arm.encode()).hexdigest()}}
    state = {**HOLD, "mode": "synthetic", "expected_epochs": 1}
    return results, entries, dev, state


def test_export_verified_structure_and_recomputable_predictions(work_directory, evidence):
    archive = work_directory / "export.tar.gz"
    published = export_bundle(work_directory / "stage", archive, *evidence)
    assert verify_bundle(archive) == {key: value for key, value in published.items() if key != "verdicts"}
    assert published["mode"] == "synthetic"
    assert [row["decision"] for row in published["verdicts"]] == ["SYNTHETIC_ONLY", "SYNTHETIC_ONLY"]
    assert [row["threshold_fixture"] for row in published["verdicts"]] == ["GO", "GO"]
    corrupted = work_directory / "bad.tar.gz"
    with tarfile.open(archive, "r:gz") as original, tarfile.open(corrupted, "w:gz") as target:
        for member in original.getmembers():
            if member.name == "tables/predictions.csv":
                data = original.extractfile(member).read().replace(b"synthetic_dev_0_0", b"synthetic_dev_x_0")
                target.addfile(member, BytesIO(data))
            else:
                target.addfile(member, original.extractfile(member))
    with pytest.raises(ValueError, match="member SHA-256 mismatch"):
        verify_bundle(corrupted)


@pytest.mark.parametrize("change, match", [
    ("population", "duplicate IDs"), ("loss", "frozen selector|recomputed NLL|Recomputed NLL|metrics differ"),
    ("probabilities", "six-class softmax"), ("mechanism", "mechanism coverage"),
    ("update", "registered CE weights"), ("hold", "Test HOLD"),
])
def test_export_rejects_invalid_evidence(work_directory, evidence, change, match):
    results, entries, dev, state = evidence
    if change == "population":
        entries[-1] = entries[0]
    elif change == "loss":
        results["A"]["history"][0]["dev"]["loss"] += .1
    elif change == "probabilities":
        results["A"]["Best"]["predictions"][0]["probabilities"] = [.5] * 6
    elif change == "mechanism":
        results["A"]["Best"]["mechanism"].pop()
    elif change == "update":
        results["B"]["history"][0]["steps"][0]["objective"] = 1.1
    else:
        state["test_loader_built"] = 1
    archive = work_directory / "export.tar.gz"
    with pytest.raises(ValueError, match=match):
        export_bundle(work_directory / "stage", archive, results, entries, dev, state)
    assert not archive.exists()


@pytest.mark.parametrize("deltas, decision", [((.50, 0, .25), "GO"), ((.50, 0, .249999), "REVIEW"),
                                                ((.499999, 0, .3), "STOP"), ((.6, -.001, .3), "STOP")])
def test_prespecified_thresholds_use_full_precision(deltas, decision):
    assert apply_verdict(*deltas) == decision
