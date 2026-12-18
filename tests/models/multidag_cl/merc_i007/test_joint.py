"""Joint evidence checks use artificial rows and isolated files only."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.analysis.models.multidag_cl import merc_i007_joint as joint


@pytest.fixture
def evidence_dir():
    directory = Path("tmp") / "I007" / f"joint_evidence_{uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    try:
        yield directory
    finally:
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()


def recorded(path, record, *, root):
    raw = json.dumps(record).encode()
    (root / path).write_bytes(raw)
    return {"path": path, "sha256": joint.digest(raw)}


def empty_cohort(root):
    date = "20261217"
    rows = []
    for arm in joint.ARMS:
        batch = f"{joint.COHORT}__{arm}"
        status = {"task": joint.TASK, "group": "I007", "arm": arm, "scope": "formal", "batch_id": batch,
                  "cohort_id": joint.COHORT, "head": "a" * 40,
                  "run_id": batch, "experiment_date": date, "status": "NOT_STARTED", **joint.HOLD}
        receipt = recorded(f"{arm}-status.json", status, root=root)
        rows.append({"arm": arm, "batch_id": batch, "run_id": batch, "head": "a" * 40, "stage": "NOT_STARTED",
                     "reason": "artificial absent-arm fixture", "evidence": {"status": receipt}})
    return {"cohort": joint.COHORT, "experiment_date": date, "arms": rows}


def test_missing_arms_are_not_scored(evidence_dir):
    manifest = empty_cohort(evidence_dir)
    index = recorded("index.json", manifest, root=evidence_dir)
    result = joint.summarize(evidence_dir, index, manifest["experiment_date"])
    assert [x["arm"] for x in result["completeness"]] == list(joint.ARMS)
    assert not result["best"] and all(row["status"] == "NA" for row in result["comparisons"].values())
    assert result["priority"] is None and result["pareto"] is None
    assert result["discussion"] == "ENGINEERING_UNDECIDED"
    assert not (evidence_dir / "outputs").exists()


def test_foreign_reused_and_tampered_receipts_fail(evidence_dir):
    manifest = empty_cohort(evidence_dir)
    date = manifest["experiment_date"]
    tampered = deepcopy(manifest)
    tampered["arms"][0]["evidence"]["status"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="SHA256"):
        joint.summarize(evidence_dir, recorded("bad.json", tampered, root=evidence_dir), date)
    swapped = deepcopy(manifest)
    rec = swapped["arms"][0]["evidence"]["status"]
    swapped["arms"][0]["evidence"]["status"] = swapped["arms"][1]["evidence"]["status"]
    swapped["arms"][1]["evidence"]["status"] = rec
    with pytest.raises(ValueError, match="inconsistent arm"):
        joint.summarize(evidence_dir, recorded("swapped.json", swapped, root=evidence_dir), date)
    reused = deepcopy(manifest)
    reused["arms"][1]["evidence"]["status"] = reused["arms"][0]["evidence"]["status"]
    with pytest.raises(ValueError, match="same path"):
        joint.summarize(evidence_dir, recorded("reused.json", reused, root=evidence_dir), date)


def test_cohort_rejects_b01_and_mixed_heads(evidence_dir):
    manifest = empty_cohort(evidence_dir)
    date = manifest["experiment_date"]
    original = dict(manifest, cohort="I007-S100-B01")
    with pytest.raises(ValueError, match="invalid cohort index identity"):
        joint.summarize(evidence_dir, recorded("original.json", original, root=evidence_dir), date)

    row = manifest["arms"][-1]
    path = row["evidence"]["status"]["path"]
    status = json.loads((evidence_dir / path).read_bytes())
    row["evidence"]["status"] = recorded(path, dict(status, cohort_id="I007-S100-B01"), root=evidence_dir)
    with pytest.raises(ValueError, match="inconsistent cohort_id"):
        joint.summarize(evidence_dir, recorded("old-receipt.json", manifest, root=evidence_dir), date)

    row["head"] = "b" * 40
    row["evidence"]["status"] = recorded(path, dict(status, head=row["head"]), root=evidence_dir)
    with pytest.raises(ValueError, match="one candidate tree"):
        joint.summarize(evidence_dir, recorded("mixed-head.json", manifest, root=evidence_dir), date)

    row["head"] = joint.I007_HEAD
    row["evidence"]["status"] = recorded(path, dict(status, head=row["head"]), root=evidence_dir)
    with pytest.raises(ValueError, match="foreign index row identity"):
        joint.summarize(evidence_dir, recorded("original-head.json", manifest, root=evidence_dir), date)


def test_inner_file_byte_integrity_and_member_names():
    files = {"TASK_STATE.json": b'{"status":"INTERRUPTED"}', "preflight.json": b"{}"}
    manifest = "".join(f"{joint.digest(value)}  {path}\n" for path, value in files.items()).encode()

    def archive(entries):
        stream = BytesIO()
        with ZipFile(stream, "w") as package:
            for name, value in entries.items():
                package.writestr(name, value)
        return stream.getvalue()

    stored = {"SHA256SUMS": manifest, **files}
    assert joint.archive_members(archive(stored), complete=False) == files
    with pytest.raises(ValueError, match="hash mismatch"):
        joint.archive_members(archive(dict(stored, **{"preflight.json": b"edited"})), complete=False)
    with pytest.raises(ValueError, match="inventory"):
        joint.archive_members(archive(dict(stored, **{"../other": b"x"})), complete=False)
    with pytest.raises(ValueError, match="inventory"):
        joint.archive_members(archive(stored), complete=True)


def row(dialogue, uid, truth, predicted):
    logits = [0.] * 6
    logits[predicted] = 2.
    return {"dialogue_id": dialogue, "utterance_id": uid, "position": 0, "speaker": 0, "slot": 0,
            "true_label": truth, "logits": logits}


def test_paired_population_and_common_draws():
    before = [row("a", "x", 0, 1), row("b", "y", 1, 1)]
    after = [row("a", "x", 0, 0), row("b", "y", 1, 1)]
    order = ("a", "b")
    a, meta = joint.common_draws(order, repetitions=200)
    b, second_meta = joint.common_draws(order, repetitions=200)
    assert np.array_equal(a, b)
    assert meta == second_meta
    assert (a.sum(1) == 2).all()
    result = joint.interval(joint.prepared(joint.sufficient(before, order), a),
                            joint.prepared(joint.sufficient(after, order), a), order)
    assert result["accuracy"]["difference"] == .5
    assert result["accuracy"]["leave_one_dialogue"] == {"a": 0., "b": 1.}
    assert result["nll"]["difference"] == pytest.approx(-1.)
    assert joint.movement(before, after)["all"]["repair"] == 1
    with pytest.raises(ValueError, match="six-key population"):
        joint.aligned(before, after[::-1])
    with pytest.raises(ValueError, match="six-key population"):
        joint.aligned(before, [dict(after[0], slot=1), after[1]])
