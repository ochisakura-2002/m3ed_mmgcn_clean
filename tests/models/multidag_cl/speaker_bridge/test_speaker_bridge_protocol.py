"""Bounded inputs, mixed archived bindings, comparative controls and scheduling."""
from types import SimpleNamespace

import pytest

from scripts.runtime.multidag_cl_speaker_bridge import bundle, evidence as e
from scripts.runtime.multidag_cl_speaker_bridge.spec import ARMS, MELD_MODES, PLAN
from scripts.workflows.benchmarks.run_merc_speaker_bridge import STUDY


@pytest.mark.parametrize("source,initial,expected,steps", [
    ("REUSE_R15", "b", "REUSE_R15", 3240),
    ("REUSE_R15", "c", "REFIT_INITIALIZATION", 6540),
    ("REFIT_MISSING", None, "REFIT_MISSING", 7380),
    ("REFIT_MISMATCH", None, "REFIT_MISMATCH", 7380)])
def test_budget_includes_only_fresh_fits(tmp_path, monkeypatch, source, initial, expected, steps):
    controls = None if not initial else {"meld": {
        k: {"identity": {"initial": initial * 64}} for k in ARMS[:5]}}
    monkeypatch.setattr(e.paired, "initial_hash", lambda m: "b" * 64)
    monkeypatch.setattr(e.paired, "data_for", lambda root, tiny: ({"train": []}, bundle._meld_plan(False)))
    _, plan = e.meld_inputs(tmp_path, False, controls, source)
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = dict(reference_source=source, meld=plan, new=ARMS[5:] if controls else ARMS[1:],
                   batches=list(range(210)))
    summary = STUDY.describe(paths, receipt)
    assert summary["planned_updates"] == steps
    assert summary["meld_control"] == expected
    assert summary["meld_training"] == list(MELD_MODES[5:] if steps == 3240 else MELD_MODES)
    assert not list(tmp_path.iterdir())


def test_collect_requires_all_fits(tmp_path, monkeypatch):
    paths = SimpleNamespace(runs_root=tmp_path, output_base=tmp_path)
    receipt = {"meld": dict(status="READY", control="REUSE_R15", modes=list(MELD_MODES[5:]))}
    def forbidden(*args):
        pytest.fail("collection started training")
    monkeypatch.setattr(type(STUDY), "train_meld", forbidden)
    with pytest.raises(ValueError, match="cannot collect"):
        STUDY.additional_runs(paths, receipt, collecting=True)


def test_meld_requires_exact_archived_controls():
    plan = dict(bundle._meld_plan(False), modes=list(MELD_MODES[5:]), control="REUSE_R15", initial="a" * 64)
    plan["arm_initial"] = {m: c * 64 for m, c in zip(MELD_MODES, "aabaccdd")}
    receipt = dict(reference_source="REUSE_R15", meld=plan, synthetic=False, train_counts={"meld": e.MELD_COUNTS})
    with pytest.raises(ValueError, match="archived MELD result changed"):
        bundle._meld(receipt, {"speaker": {"identity": {"initial": "a" * 64}}})


def test_corrupted_iemocap_prototype_reference():
    receipt = dict(reference_source="REUSE_R15", synthetic=False, train_counts={"iemocap": [1]*6},
                   counts={"train": [2, 6]})
    with pytest.raises(ValueError, match="prototype predictions changed"):
        bundle._compute(receipt, {"iemocap": {}, "meld": {}}, {}, [{"arm": "prototype"}])


def test_candidates_require_matched_contributions():
    scores = {m: dict(correct=i, accuracy=i / 10, weighted_f1=i / 10, macro_f1=i / 10)
              for i, m in enumerate(ARMS)}
    result = bundle._comparisons(scores)
    assert result["full"]["guard"]["correct"] == 1
    assert result["full"]["prototype"]["correct"] == 9
    assert set(result["full"]) == {"prototype", "inertia", "cool", "delta", "merge", "guard", "shared"}
    meld = bundle._comparisons({k: scores[k] for k in MELD_MODES})
    assert set(meld) == {"full", "merge", "shared"}
    assert "guard" not in meld["full"]


def test_registered_optimizer_and_score():
    for key in ("epochs", "batch_size", "gradient_clip", "lr", "auxiliary_weight"):
        assert PLAN["meld"][key] == e.paired.PLAN["meld"][key]
    assert STUDY.date == "20261221" and STUDY.batch == "speaker_bridge_2026"

def test_pairing_and_mode_names_match_real_implementation():
    from scripts.runtime.multidag_cl_speaker_bridge import spec
    assert list(MELD_MODES) == [*spec.CONTROLS, "shared", "merge", "full"]
    for meld in (True, False):
        assert {spec.parameter_counts(m, meld)[1] for m in spec.NEW} == {spec.parameter_counts("delta", meld)[1]}
        assert all(spec.parameter_counts(m, meld)[0] == spec.parameter_counts("cool", meld)[0] +
                   spec.parameter_counts("delta", meld)[0] for m in spec.PAIRED)
    assert PLAN["minimum_correct"] == 706
    assert PLAN["minimum_weighted_f1"] == 0.7157684455486505


def test_init_pairing_and_no_shared_hash_permutation():
    hashes = {m: c * 64 for m, c in zip(ARMS, "aabaccccddd")}
    assert bundle._paired_initials(hashes)
    assert not bundle._paired_initials(dict(hashes, full="a" * 64))
    assert not bundle._paired_initials(dict(hashes, delta="a" * 64))
    assert not bundle._paired_initials(dict(hashes, inertia="b"))


def test_inertia_must_match_original_predictions(monkeypatch):
    receipt = dict(reference_source="REUSE_R15", synthetic=False, train_counts={"iemocap": [1]*6},
                   counts={"train": [2, 6]})
    monkeypatch.setattr(bundle, "IEM_SHA", {"prototype": bundle.digest([]), "inertia": "z" * 64})
    with pytest.raises(ValueError, match="inertia predictions changed"):
        bundle._compute(receipt, {"iemocap": {}, "meld": {}}, {}, [])


def test_corrupt_or_missing_legacy_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "PREVIOUS", "test.zip")
    assert e.archived_controls(tmp_path) == (None, "REFIT_MISSING")
    (tmp_path / "test.zip").write_bytes(b"wrong")
    assert e.archived_controls(tmp_path) == (None, "REFIT_MISMATCH")



def test_rate_receipt_requires_all_steps():
    history = [dict(epoch=i+1, steps=[dict(learning_rate=5e-4 if i < 8 else 5e-5)],
                    dev=dict(accuracy=.73, weighted_f1=.72 if i in (7, 8, 9) else .68)) for i in range(30)]
    group = {"full": {"history": history}}
    scores = bundle._audit_rates("iemocap", group, False)["full"]
    assert scores["longest"] == scores["hits"] == 3
    assert scores["best_three"] == .72
    history[8]["steps"][0]["learning_rate"] = 5e-4
    with pytest.raises(ValueError, match="learning rate differs"):
        bundle._audit_rates("iemocap", group, False)


@pytest.mark.parametrize("field", ["identity", "wrong", "nonfinite", "loss", "missing", "intact"])
def test_independent_pair_identity_and_score(field):
    from scripts.runtime.multidag_cl_speaker_bridge import audit
    z = [1.] + [0.] * 5
    ids = [["d", 0, 0]]
    p = dict(dialogue_id="d", position=0, true_label=0)
    entry = dict(metrics=audit._scores(ids, [0]), decisions=[0], population=bundle.digest(ids),
                 branches=[[z, z]], weights_sha256="a"*64)
    run = {"history": [dict(epoch=1, pair=entry)], "Best": {"predictions": [p]}}
    if field == "identity":
        p["dialogue_id"] = "e"
    elif field == "wrong":
        z[1] = 2.
    elif field == "nonfinite":
        z[1] = float("nan")
    elif field == "loss":
        entry["metrics"]["weighted_f1"] = .5
    elif field == "missing":
        entry.pop("weights_sha256")
    else:
        assert audit.paired_scores(run, True)["ranking"] == "excluded"
        return
    with pytest.raises(ValueError):
        audit.paired_scores(run, True)


def test_pair_weight_verification(tmp_path):
    from scripts.runtime.multidag_cl_speaker_bridge import audit
    from hashlib import sha256
    path = tmp_path / "paired_states" / "epoch_08.pt"
    path.parent.mkdir()
    path.write_bytes(b"pair")
    rows = [dict(epoch=8, pair=dict(weights_sha256=sha256(b"pair").hexdigest()))]
    audit.verify_weights(tmp_path, rows)
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        audit.verify_weights(tmp_path, rows)
