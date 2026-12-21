"""Bounded inputs, mixed archived bindings, comparative controls and scheduling."""
from types import SimpleNamespace

import pytest

from scripts.runtime.multidag_cl_role_decoder import bundle, evidence as e
from scripts.runtime.multidag_cl_role_decoder.spec import ARMS, MELD_MODES, PLAN
from scripts.workflows.benchmarks.run_merc_role_decoder import STUDY


@pytest.mark.parametrize("source,initial,expected,steps", [
    ("REUSE_R10", "b", "REUSE_R10", 4350),
    ("REUSE_R10", "c", "REFIT_INITIALIZATION", 5670),
    ("REFIT_MISSING", None, "REFIT_MISSING", 5880),
    ("REFIT_MISMATCH", None, "REFIT_MISMATCH", 5880)])
def test_budget_includes_only_fresh_fits(tmp_path, monkeypatch, source, initial, expected, steps):
    controls = None if not initial else {"meld": {
        k: {"identity": {"initial": initial * 64}} for k in ("speaker", "prototype")}}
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
    receipt = {"meld": dict(status="READY", control="REUSE_R10", modes=list(MELD_MODES[2:]))}
    def forbidden(*args):
        pytest.fail("collection started training")
    monkeypatch.setattr(type(STUDY), "train_meld", forbidden)
    with pytest.raises(ValueError, match="cannot collect"):
        STUDY.additional_runs(paths, receipt, collecting=True)


def test_meld_requires_exact_archived_controls():
    plan = dict(bundle._meld_plan(False), modes=list(MELD_MODES[2:]), control="REUSE_R10", initial="a" * 64)
    plan["arm_initial"] = {m: ("a" if m in ARMS[:3] else "b") * 64 for m in ARMS}
    receipt = dict(reference_source="REUSE_R10", meld=plan, synthetic=False, train_counts={"meld": e.MELD_COUNTS})
    with pytest.raises(ValueError, match="archived MELD result changed"):
        bundle._meld(receipt, {"speaker": {"identity": {"initial": "a" * 64}}})


def test_corrupted_iemocap_prototype_reference():
    receipt = dict(reference_source="REUSE_R10", synthetic=False, train_counts={"iemocap": [1]*6},
                   counts={"train": [2, 6]})
    with pytest.raises(ValueError, match="prototype predictions changed"):
        bundle._compute(receipt, {"iemocap": {}, "meld": {}}, {}, [{"arm": "prototype"}])


def test_candidates_require_matched_contributions():
    scores = {m: dict(correct=i, accuracy=i / 10, weighted_f1=i / 10, macro_f1=i / 10)
              for i, m in enumerate(ARMS)}
    result = bundle._comparisons(scores)
    assert result["full"]["relational"]["correct"] == 1
    assert result["full"]["prototype"]["correct"] == 5
    assert set(result["full"]) == {"prototype", "overlap", "static", "inertia", "relational"}
    assert set(result["relational"]) == set(result["overlap"]) == {"prototype"}
    assert set(result["static"]) == set(result["inertia"]) == {"prototype", "overlap"}


def test_registered_optimizer_and_score():
    for key in ("epochs", "batch_size", "gradient_clip", "lr", "auxiliary_weight"):
        assert PLAN["meld"][key] == e.paired.PLAN["meld"][key]
    assert STUDY.date == "20261221" and STUDY.batch == "role_decoder_2026"

def test_pairing_and_mode_names_match_real_implementation():
    from scripts.runtime.multidag_cl_role_decoder import model, spec
    assert model.MODES == MELD_MODES == tuple(ARMS)
    assert model.DECODERS == spec.DECODERS
    assert spec.OVERLAP_ARMS == ("overlap", "static", "inertia", "full")
    assert set(spec.DECODERS) - set(spec.OVERLAP_ARMS) == {"relational"}
    assert PLAN["minimum_correct"] == 706
    assert PLAN["minimum_weighted_f1"] == 0.7157684455486505
