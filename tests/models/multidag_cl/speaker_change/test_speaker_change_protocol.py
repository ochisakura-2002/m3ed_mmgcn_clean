"""Bounded inputs, mixed archived bindings, comparative controls and scheduling."""
from types import SimpleNamespace

import pytest

from scripts.runtime.multidag_cl_speaker_change import bundle, evidence as e
from scripts.runtime.multidag_cl_speaker_change.spec import ARMS, MELD_MODES, PLAN
from scripts.workflows.benchmarks.run_merc_speaker_change import STUDY


@pytest.mark.parametrize("source,initial,expected,steps", [
    ("REUSE_R13", "b", "REUSE_R13", 5220),
    ("REUSE_R13", "c", "REFIT_INITIALIZATION", 7200),
    ("REFIT_MISSING", None, "REFIT_MISSING", 7620),
    ("REFIT_MISMATCH", None, "REFIT_MISMATCH", 7620)])
def test_budget_includes_only_fresh_fits(tmp_path, monkeypatch, source, initial, expected, steps):
    controls = None if not initial else {"meld": {
        k: {"identity": {"initial": initial * 64}} for k in ("speaker", "prototype", "inertia")}}
    monkeypatch.setattr(e.paired, "initial_hash", lambda m: "b" * 64)
    monkeypatch.setattr(e.paired, "data_for", lambda root, tiny: ({"train": []}, bundle._meld_plan(False)))
    _, plan = e.meld_inputs(tmp_path, False, controls, source)
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = dict(reference_source=source, meld=plan, new=ARMS[3:] if controls else ARMS[1:],
                   batches=list(range(210)))
    summary = STUDY.describe(paths, receipt)
    assert summary["planned_updates"] == steps
    assert summary["meld_control"] == expected
    assert summary["meld_training"] == list(MELD_MODES[3:] if steps == 5220 else MELD_MODES)
    assert not list(tmp_path.iterdir())


def test_collect_requires_all_fits(tmp_path, monkeypatch):
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = {"meld": dict(status="READY", control="REUSE_R13", modes=list(MELD_MODES[3:]))}
    def forbidden(*args):
        pytest.fail("collection started training")
    monkeypatch.setattr(type(STUDY), "train_meld", forbidden)
    with pytest.raises(ValueError, match="cannot collect"):
        STUDY.additional_runs(paths, receipt, collecting=True)


def test_meld_requires_exact_archived_controls():
    plan = dict(bundle._meld_plan(False), modes=list(MELD_MODES[3:]), control="REUSE_R13", initial="a" * 64)
    plan["arm_initial"] = {m: c * 64 for m, c in zip(ARMS, "aabbcabdd")}
    receipt = dict(reference_source="REUSE_R13", meld=plan, synthetic=False, train_counts={"meld": e.MELD_COUNTS})
    with pytest.raises(ValueError, match="archived MELD result changed"):
        bundle._meld(receipt, {"speaker": {"identity": {"initial": "a" * 64}}})


def test_corrupted_iemocap_prototype_reference():
    receipt = dict(reference_source="REUSE_R13", synthetic=False, train_counts={"iemocap": [1]*6},
                   counts={"train": [2, 6]})
    with pytest.raises(ValueError, match="prototype predictions changed"):
        bundle._compute(receipt, {"iemocap": {}, "meld": {}}, {}, [{"arm": "prototype"}])


def test_candidates_require_matched_contributions():
    scores = {m: dict(correct=i, accuracy=i / 10, weighted_f1=i / 10, macro_f1=i / 10)
              for i, m in enumerate(ARMS)}
    result = bundle._comparisons(scores)
    assert result["full"]["joint"]["correct"] == 1
    assert result["full"]["prototype"]["correct"] == 7
    assert set(result["full"]) == {"prototype", "inertia", "average", "stable", "change", "joint"}
    assert set(result["plain"]) == set(result["average"]) == {"prototype", "inertia"}
    assert set(result["stable"]) == {"prototype", "inertia", "average"}
    assert set(result["joint"]) == {"prototype", "inertia", "change"}


def test_registered_optimizer_and_score():
    for key in ("epochs", "batch_size", "gradient_clip", "lr", "auxiliary_weight"):
        assert PLAN["meld"][key] == e.paired.PLAN["meld"][key]
    assert STUDY.date == "20261221" and STUDY.batch == "speaker_change_2026"

def test_pairing_and_mode_names_match_real_implementation():
    from scripts.runtime.multidag_cl_speaker_change import model, spec
    assert model.MODES == MELD_MODES == tuple(ARMS)
    assert model.DECODERS == spec.DECODERS
    assert spec.OVERLAP_ARMS == ("inertia", "stable", "joint", "full")
    assert set(spec.DECODERS) - set(spec.OVERLAP_ARMS) == {"plain"}
    assert PLAN["minimum_correct"] == 706
    assert PLAN["minimum_weighted_f1"] == 0.7157684455486505


def test_init_pairing_and_no_shared_hash_permutation():
    hashes = {m: c * 64 for m, c in zip(ARMS, "aabbcabdd")}
    assert bundle._paired_initials(hashes)
    assert not bundle._paired_initials(dict(hashes, full="a" * 64))
    assert not bundle._paired_initials(dict(hashes, change="a" * 64))
    assert not bundle._paired_initials(dict(hashes, inertia="b"))


def test_inertia_must_match_original_predictions(monkeypatch):
    receipt = dict(reference_source="REUSE_R13", synthetic=False, train_counts={"iemocap": [1]*6},
                   counts={"train": [2, 6]})
    monkeypatch.setattr(bundle, "IEM_SHA", {"prototype": bundle.digest([]), "inertia": "z" * 64})
    with pytest.raises(ValueError, match="inertia predictions changed"):
        bundle._compute(receipt, {"iemocap": {}, "meld": {}}, {}, [])


def test_corrupt_or_missing_legacy_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "PREVIOUS", "test.zip")
    assert e.archived_controls(tmp_path) == (None, "REFIT_MISSING")
    (tmp_path / "test.zip").write_bytes(b"wrong")
    assert e.archived_controls(tmp_path) == (None, "REFIT_MISMATCH")



def test_averaging_receipt_requires_actual_checkpoint_counts():
    item = {"best_epoch": 1, "history": [{"steps": [{}]}, {"steps": [{}, {}]}],
            "moving_average_steps": dict(selected=1, last=3)}
    assert bundle._averaging("iemocap", {"average": item})["average"]["last"] == 3
    with pytest.raises(ValueError, match="unexpected averaging"):
        bundle._averaging("iemocap", {"change": item})
    item["moving_average_steps"]["last"] = 2
    with pytest.raises(ValueError, match="wrong moving average"):
        bundle._averaging("iemocap", {"average": item})
