"""The server entry owns four isolated jobs and must never train during collection."""
from types import SimpleNamespace

import pytest

from scripts.runtime.multidag_cl_parallel_study.spec import MELD_MODES, PLAN
from scripts.workflows.benchmarks import run_merc_parallel_study as entry


@pytest.fixture
def paths(tmp_path):
    return SimpleNamespace(runs_root=tmp_path / "runs", output_base=tmp_path)


@pytest.fixture
def receipt():
    return {"meld": dict(PLAN["meld"], counts={"train": [1038, 9989]}, status="READY"),
            "new": PLAN["train"], "batches": list(range(210)), "synthetic": False}


def test_planned_counts(paths, receipt):
    assert entry.STUDY.describe(paths, receipt) == {
        "planned_updates": 1740, "meld": "READY", "meld_epochs_committed": {"speaker": 0, "turn": 0}}
    assert len({entry.STUDY.folder(paths, mode) for mode in MELD_MODES}) == 2
    receipt["meld"] = {"status": "SKIPPED_NO_REGULAR_FILE"}
    assert entry.STUDY.describe(paths, receipt)["planned_updates"] == 420
    assert entry.STUDY.additional_runs(paths, receipt, collecting=False) == ({"meld": {}}, 0)
    entry.STUDY.folder(paths, "speaker").mkdir(parents=True)
    with pytest.raises(ValueError, match="unexpected MELD run"):
        entry.STUDY.additional_runs(paths, receipt, collecting=True)


def test_collect_without_result_may_not_train(paths, receipt, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("collection attempted training or data access")
    monkeypatch.setattr(entry, "fit", forbidden)
    monkeypatch.setattr(entry, "data_for", forbidden)
    with pytest.raises(ValueError, match="incomplete MELD"):
        entry.STUDY.additional_runs(paths, receipt, collecting=True)
    assert not paths.runs_root.exists()


def test_never_switch_plan_after_iemocap(paths, receipt, monkeypatch):
    monkeypatch.setattr(entry, "data_for", lambda *a: (None, {"status": "SKIPPED_DIGEST_MISMATCH"}))
    with pytest.raises(ValueError, match="MELD data or plan changed"):
        entry.STUDY.additional_runs(paths, receipt, collecting=False)
    assert not paths.runs_root.exists()
