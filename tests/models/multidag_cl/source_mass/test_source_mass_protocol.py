"""Budget and reference provenance of the source-mass study."""
from hashlib import sha256
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.runtime.multidag_cl_source_mass import bundle, evidence as e
from scripts.runtime.multidag_cl_source_mass.spec import MELD_MODES, PLAN
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest
from scripts.workflows.benchmarks.run_merc_source_mass import STUDY


def test_read_control_only_after_whole_archive_authentication(tmp_path, monkeypatch):
    path = tmp_path / e.PREVIOUS
    assert e.archived_control(tmp_path) == (None, "REFIT_MISSING")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupt")
    assert e.archived_control(tmp_path) == (None, "REFIT_MISMATCH")
    reference = {"identity": {"initial": "a" * 64}}
    with ZipFile(path, "w") as archive:
        archive.writestr("runs.json", json.dumps({"meld": {"speaker": reference}}))
    monkeypatch.setattr(e, "PREVIOUS_SHA", sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="unexpected archived"):
        e.archived_control(tmp_path)
    monkeypatch.setattr(e, "REFERENCE_SHA", digest(reference))
    assert e.archived_control(tmp_path) == (reference, "REUSE_R07")


@pytest.mark.parametrize("control,match,expected,steps", [
    ("REUSE_R07", True, "REUSE_R07", 2400),
    ("REUSE_R07", False, "REFIT_INITIALIZATION", 3060),
    ("REFIT_MISMATCH", False, "REFIT_MISMATCH", 3060),
    ("REFIT_MISSING", False, "REFIT_MISSING", 3060),
])
def test_preflight_budget(tmp_path, monkeypatch, control, match, expected, steps):
    sample = {"identity": {"initial": ("f" if match else "a") * 64}} if control == "REUSE_R07" else None
    monkeypatch.setattr(e, "archived_control", lambda root: (sample, control))
    monkeypatch.setattr(e.paired, "initial_hash", lambda m: "f" * 64)
    monkeypatch.setattr(e.paired, "data_for", lambda root, tiny: ({"train": []}, bundle._meld_plan(False)))
    _, plan = e.meld_inputs(tmp_path, False)
    state = STUDY.describe(SimpleNamespace(runs_root=tmp_path, output_base=tmp_path),
                           dict(meld=plan, new=PLAN["train"], batches=list(range(210))))
    assert state["meld_control"] == expected
    assert state["planned_updates"] == steps
    assert state["meld_training"] == list(MELD_MODES[1:] if steps == 2400 else MELD_MODES)
    assert not list(tmp_path.iterdir())


def test_collect_never_starts_missing_fit(tmp_path, monkeypatch):
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = {"meld": dict(status="READY", control="REUSE_R07", modes=list(MELD_MODES[1:]))}
    def forbidden(*args):
        pytest.fail("collection attempted a fit")
    monkeypatch.setattr(type(STUDY), "train_meld", forbidden)
    with pytest.raises(ValueError, match="cannot collect"):
        STUDY.additional_runs(paths, receipt, collecting=True)
    assert not list(tmp_path.iterdir())


def test_skip_and_no_fabricated_meld_result(tmp_path):
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = dict(meld=dict(status="SKIPPED_NO_REGULAR_FILE"), synthetic=False, new=PLAN["train"],
                   train_counts={"iemocap": []}, batches=list(range(210)))
    assert STUDY.describe(paths, receipt)["planned_updates"] == 420
    assert STUDY.describe(paths, receipt)["meld_training"] == []
    assert bundle._meld(receipt, {})["updates"] == 0
    with pytest.raises(ValueError):
        bundle._meld(receipt, {"speaker": {}})
    STUDY.folder(paths, "prior").mkdir()
    with pytest.raises(ValueError, match="unexpected MELD run"):
        STUDY.additional_runs(paths, receipt, collecting=False)


def test_reject_forged_archived_control():
    plan = dict(bundle._meld_plan(False), modes=list(MELD_MODES[1:]),
                control="REUSE_R07", initial="a" * 64)
    receipt = dict(meld=plan, synthetic=False, train_counts={"iemocap": [], "meld": e.MELD_COUNTS})
    with pytest.raises(ValueError, match="archived reference changed"):
        bundle._meld(receipt, {"speaker": {"identity": {"initial": "a" * 64}}})


def test_protocol_matches_paired_optimizer():
    for key in ("lr", "gradient_clip", "auxiliary_weight", "batch_size", "epochs"):
        assert PLAN["meld"][key] == e.paired.PLAN["meld"][key]
    assert STUDY.date == "20261221" and STUDY.batch == "source_mass_2026"
