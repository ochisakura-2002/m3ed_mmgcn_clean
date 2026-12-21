"""Bounded inputs, mixed archived bindings, comparative controls and scheduling."""
from types import SimpleNamespace

import pytest

from scripts.runtime.multidag_cl_representation import bundle, evidence as e
from scripts.runtime.multidag_cl_representation.spec import ARMS, MELD_MODES, PLAN
from scripts.workflows.benchmarks.run_merc_representation import STUDY


def test_bad_archive_never_passed_to_zip_parser(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("unverified archive opened")
    monkeypatch.setattr(e, "ZipFile", forbidden)
    assert e.archived_controls(tmp_path) == (None, "REFIT_MISSING")
    path = tmp_path / e.PREVIOUS
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unknown")
    assert e.archived_controls(tmp_path) == (None, "REFIT_MISMATCH")


@pytest.mark.parametrize("source,initial,expected,steps", [
    ("REUSE_R09", "b", "REUSE_R09", 4350),
    ("REUSE_R09", "c", "REFIT_INITIALIZATION", 5670),
    ("REFIT_MISSING", None, "REFIT_MISSING", 5880),
    ("REFIT_MISMATCH", None, "REFIT_MISMATCH", 5880)])
def test_budget_includes_only_fresh_fits(tmp_path, monkeypatch, source, initial, expected, steps):
    controls = None if not initial else {"meld": {
        k: {"identity": {"initial": initial * 64}} for k in ("speaker", "mass")}}
    monkeypatch.setattr(e.paired, "initial_hash", lambda m: "b" * 64)
    monkeypatch.setattr(e.paired, "data_for", lambda root, tiny: ({"train": []}, bundle._meld_plan(False)))
    _, plan = e.meld_inputs(tmp_path, False, controls, source)
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = dict(reference_source=source, meld=plan, new=ARMS[2:] if controls else ARMS[1:],
                   batches=list(range(210)))
    summary = STUDY.describe(paths, receipt)
    assert summary["planned_updates"] == steps
    assert summary["meld_control"] == expected
    assert summary["meld_training"] == list(MELD_MODES[2:] if steps == 4350 else MELD_MODES)
    assert not list(tmp_path.iterdir())


def test_collect_requires_all_fits(tmp_path, monkeypatch):
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = {"meld": dict(status="READY", control="REUSE_R09", modes=list(MELD_MODES[2:]))}
    def forbidden(*args):
        pytest.fail("collection started training")
    monkeypatch.setattr(type(STUDY), "train_meld", forbidden)
    with pytest.raises(ValueError, match="cannot collect"):
        STUDY.additional_runs(paths, receipt, collecting=True)


def test_meld_requires_exact_archived_controls():
    plan = dict(bundle._meld_plan(False), modes=list(MELD_MODES[2:]), control="REUSE_R09", initial="a" * 64)
    receipt = dict(reference_source="REUSE_R09", meld=plan, synthetic=False, train_counts={"meld": e.MELD_COUNTS})
    with pytest.raises(ValueError, match="archived MELD result changed"):
        bundle._meld(receipt, {"speaker": {"identity": {"initial": "a" * 64}}})


def test_corrupted_iemocap_mass_reference():
    receipt = dict(reference_source="REUSE_R09", synthetic=False, train_counts={"iemocap": [1]*6},
                   counts={"train": [2, 6]})
    with pytest.raises(ValueError, match="mass predictions changed"):
        bundle._compute(receipt, {"iemocap": {}, "meld": {}}, {}, [{"arm": "mass"}])


def test_candidates_require_matched_contributions():
    scores = {m: dict(correct=i, accuracy=i / 10, weighted_f1=i / 10, macro_f1=i / 10)
              for i, m in enumerate(ARMS)}
    result = bundle._comparisons(scores)
    assert result["neutral"]["contrast"]["correct"] == 1
    assert result["joint"]["mass"]["correct"] == 5
    assert set(result["joint"]) == {"mass", "prototype", "locked"}
    assert set(result["prototype"]) == {"mass"}


def test_registered_optimizer_and_score():
    for key in ("epochs", "batch_size", "gradient_clip", "lr", "auxiliary_weight"):
        assert PLAN["meld"][key] == e.paired.PLAN["meld"][key]
    assert STUDY.date == "20261221" and STUDY.batch == "representation_2026"
