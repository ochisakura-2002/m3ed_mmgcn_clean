"""Synthetic two-stage gates and R37 end-to-end workflow."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.workflows.benchmarks import run_merc_r37 as review
from utils.output_paths import resolve_output_paths


def test_r32_required_and_r36_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "ROOT", tmp_path)
    archive = tmp_path/"outputs/20261228/merc_meld_refine/analysis/batches/r32_meld/r32_meld.zip"
    archive.parent.mkdir(parents=True)
    plan = review.evidence.recipe(False, refine=True)
    summary = dict(schema="r32_meld_dev_v1", hold=HOLD, head="ok",
                   counts=dict(synthetic=False, fits=38, updates=25080))
    info = review.bundle.seal(archive, {"report.json": review.bundle.as_json(summary),
                                         "plan.json": review.bundle.as_json(plan)})
    assert review.prerequisite("ok") == info["sha256"]
    with pytest.raises(ValueError, match="same revision"):
        review.prerequisite("different")
    archive.with_suffix(".sha256").write_bytes(b"incorrect\n")
    with pytest.raises(ValueError, match="checksum"):
        review.prerequisite("ok")
    review.previous_jobs([tmp_path])
    old = tmp_path/"outputs/20261227/merc_supplement_iemocap/runs/train/np_adjacent/s42"
    old.mkdir(parents=True)
    with pytest.raises(ValueError, match="prior np_adjacent"):
        review.previous_jobs([tmp_path])


def test_reference_rules():
    ref = review.report.reference
    assert ref("np_adjacent", 3, None) == (2, 1)
    assert ref("np_adjacent_matched", 3, None) == (None, 0)
    assert ref("np_adjacent_matched", 3, 0) == (2, 1)
    assert ref("no_prototype", 3, 0) == (0, 1)
    assert ref("np_no_change", 3, 0) == (None, 0)
    assert ref("track_matched", 3, 0) == (None, None)


def test_synthetic_resume_package_and_integrity(tmp_path, monkeypatch):
    paths = resolve_output_paths(output_base=tmp_path, experiment_date="20261228",
                                 experiment_group="merc_review_np", batch_id="r37_supplement")
    monkeypatch.setattr(review, "paths_for", lambda _: paths)
    cpu = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(cpu)

    def call(action, pause=False):
        return review.workflow(SimpleNamespace(action=action, synthetic_dir=tmp_path,
                                               candidate_head=None, stop_after_one=pause))

    try:
        plan = review.recipe()
        assert plan["train"] == ["iemocap"] and plan["max_updates"] == 6300
        assert call("preflight")["performed_updates"] == 0
        assert call("resume", True)["completed"] == 1
        with pytest.raises(ValueError, match="resume"):
            call("collect")
        assert call("resume")["phase"] == "COMPLETE"
        info = call("collect")
        assert info == call("collect") and call("status")["phase"] == "ARCHIVED"
        assert info["historical"] == 44 and info["fits"] == 6 and info["epochs"] == 12
        assert info["updates"] == 24 and info["meld_fits"] == 0 and info["mask_rows"] == 88
        path = Path(info["archive"])
        assert path.with_suffix(".sha256").read_text().split()[0] == sha256(path.read_bytes()).hexdigest()
        with ZipFile(path) as z:
            for name, header in review.report.HEADERS.items():
                assert z.read(name).decode().splitlines()[0].startswith(header)
            for line in z.read("SHA256SUMS.txt").decode().splitlines():
                digest, name = line.split()
                assert sha256(z.read(name)).hexdigest() == digest
            assert json.loads(z.read("report.json"))["hold"] == HOLD
            assert not any(k.endswith((".pt", ".npz", ".pkl")) for k in z.namelist())
            rows = list(csv.DictReader(z.read("predictions.csv").decode().splitlines()))
            assert all(r["split"] == "Dev" and r["dialogue_id"][1:].isdigit() for r in rows)
            assert all(r["dataset"] == "iemocap" for r in rows if r["mode"].startswith("np_"))
        path.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="SHA"):
            call("collect")
    finally:
        checkpoint.restore(rng, cpu)
        torch.set_num_threads(threads)
