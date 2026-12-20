"""Protocol, display, optional input metadata and archive boundaries."""
import io
from types import SimpleNamespace

import pytest
import yaml

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT
from scripts.runtime.multidag_cl_role_history.runtime import Routing, epoch_line
from scripts.runtime.multidag_cl_speaker_reference.bundle import _compute
from scripts.runtime.multidag_cl_speaker_reference.evidence import (
    CONFIG, ReferenceTrial, supplementary_checks,
)
from scripts.runtime.multidag_cl_speaker_reference.spec import ARMS, PLAN
from scripts.workflows.benchmarks.run_merc_role_history import paths_for
from scripts.workflows.benchmarks.run_merc_speaker_reference import STUDY


def test_one_new_formal_fit_and_distinct_output():
    assert yaml.safe_load((ROOT / CONFIG).read_bytes()) == PLAN
    assert PLAN["train"] == ["reference"] and PLAN["reference"] == "speaker"
    assert PLAN["steps_per_epoch"] * PLAN["epochs"] == 210
    assert ReferenceTrial.protocol == PLAN["schema"] and list(ReferenceTrial.modes) == ARMS
    args = SimpleNamespace(candidate_head=None, synthetic_dir=ROOT / "tmp/speaker_reference_test")
    assert paths_for(args, STUDY).analysis_root.name == STUDY.batch
    with pytest.raises(ValueError):
        paths_for(args)


def test_epoch_line_uses_evaluation_scores():
    row = {"epoch": 8, "fit": {"accuracy": .825}, "dev": {"accuracy": .71, "weighted_f1": .705}}
    assert epoch_line("reference", row, 30) == (
        "[reference] Epoch 08/30 | Train ACC 82.50% | Dev ACC 71.00% | Dev weighted F1 70.50%")


def test_completed_epoch_reports_to_terminal_and_log(monkeypatch, capsys, tmp_path):
    import scripts.runtime.multidag_cl_role_history.runtime as runtime
    order = []
    class Terminal(io.StringIO):
        def write(self, text):
            assert order == ["verified", "committed"]
            return super().write(text)
    terminal = Terminal()
    trial = object.__new__(Routing)
    trial.history = [{"epoch": 3, "fit": {"accuracy": .87}, "dev": {"accuracy": .67, "weighted_f1": .65}}]
    trial.trajectory = "reference"
    trial.steps_per_epoch, trial.progress_stream = 7, terminal
    trial.journal = SimpleNamespace(limit=210, commit=lambda *a, **kw: order.append("committed"))
    monkeypatch.setattr(runtime.PairedRuntime, "save_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(runtime, "load_checkpoint", lambda *a: {})
    trial.validate_last = lambda ck: order.append("verified")
    assert trial.save_epoch(tmp_path, epoch=3, dev={})
    assert terminal.getvalue() == capsys.readouterr().out
    assert "Epoch 03/30 | Train ACC 87.00% | Dev ACC 67.00%" in terminal.getvalue()


def test_no_meld_deserialization_and_optional_prior(tmp_path):
    result = supplementary_checks(tmp_path)
    assert result["previous_archive"]["status"] == "UNAVAILABLE" and not result["meld_in_repo_files"]
    data = tmp_path / "data/MELD"
    data.mkdir(parents=True)
    (data / "MELD_features_raw1.pkl").write_bytes(b"invalid")
    (data / "test_data_roberta_mm.json.feature").write_bytes(b"ignored")
    prior = tmp_path / "outputs/20261220/merc_turn_graph/analysis/batches/turn_graph_2026/turn_graph_2026.zip"
    prior.parent.mkdir(parents=True)
    prior.write_bytes(b"not an archive")
    result = supplementary_checks(tmp_path)
    assert result["previous_archive"]["status"] == "DIFFERENT"
    assert result["meld_in_repo_files"] == [{"path": "data/MELD/MELD_features_raw1.pkl", "bytes": 7}]


def test_formal_never_retrains_archive_or_accepts_wrong_baseline():
    receipt = dict(synthetic=False, plan=PLAN, new=ARMS, epochs=30, steps_per_epoch=7)
    with pytest.raises(ValueError, match="training budget"):
        _compute(receipt, {"speaker": {}, "reference": {}}, {}, [])
    receipt.update(new=["reference"], reference_sha256="e" * 64)
    with pytest.raises(ValueError, match="archived reference"):
        _compute(receipt, {"reference": {}}, {}, [])
