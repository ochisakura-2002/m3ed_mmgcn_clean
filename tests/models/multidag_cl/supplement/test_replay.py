"""Exercise the R18/19 selected-model replay path using only synthetic CPU data."""
import json
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation import training as r18
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_seed_study.models import build
from scripts.runtime.multidag_cl_supplement import probes, replay
from scripts.runtime.multidag_cl_v2_ahr.runtime import synthetic


CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _fixture(ds):
    if ds == "meld":
        data, info = mr.synthetic()
        data["dev"][0]["visual"][1].zero_()
        return data, dict(synthetic=True, meld=dict(info, batch_size=2))
    dev = synthetic("dev", 3)
    ids = [r["dialogue_id"] for r in dev][::-1]
    info = dict(counts={"dev": [len(ids), sum(len(r["labels"]) for r in dev)]})
    return {"dev": dev}, dict(synthetic=True, iemocap=info, tape={"dev": {"1": [{"dialogue_ids": ids}]}})


@pytest.fixture
def fixture_root(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "ROOT", tmp_path)
    monkeypatch.setattr(replay.freeze, "DEST", tmp_path / replay.PRIOR / "frozen_r16")
    return tmp_path


@pytest.mark.parametrize("ds", replay.DATASETS)
@pytest.mark.parametrize("mode", replay.MODES)
def test_selected_logits_match_deployment_and_keep_all_turns(ds, mode):
    data, rec = _fixture(ds)
    train_model = build(mode, ds == "meld", 42).eval()
    stats, scores = r18.evaluate(train_model, ds, data, rec, CPU)
    ref = dict(dev=stats, logits_sha256=mr.digest(scores))
    audit = replay.audit(rec, {}, [ds])
    result = replay.evaluate_one(ds, mode, 42, data, rec, CPU, ref, audit)
    assert result["meta"]["logits_sha256"] == ref["logits_sha256"]
    assert result["meta"]["version"] == "synthetic"
    rows = result["rows"]
    if mode in probes.MODES:
        assert len(rows) == len({(r["policy"], r["channels"], r["pct"], r["repeat"]) for r in rows}) == 88
        assert rows[0]["confusion"] == stats["confusion"]
        assert all(row["n"] == len(scores) == len(row["pred"]) for row in rows)
        assert all(row["weight_sha256"] == result["meta"]["weight_sha256"] for row in rows)
    else:
        assert not rows
    assert bool(result["timing"]) == (mode in replay.timing.MODES)
    assert len(result["proof"]) == (4 if ds == "iemocap" and mode == "shared" else 0)


@pytest.mark.parametrize("ds", replay.DATASETS)
def test_pinned_checkpoint_replays_direct_zero_diagnostics(ds, fixture_root, monkeypatch):
    data, rec = _fixture(ds)
    model = r18.build("shared", ds == "meld").eval()
    with torch.no_grad():
        model.change.weight.fill_(.013)
    stats, scores = r18.evaluate(model, ds, data, rec, CPU)
    key = (ds, "shared", 2026)
    checkpoint = replay.old_path(*key)
    assert checkpoint == fixture_root / replay.PRIOR / "runs" / ds / "shared/best.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(model.state_dict(), checkpoint)
    ref = dict(epoch=1, version="synthetic-fixture", weight_sha256=replay.sha256_file(checkpoint),
               dev=stats, logits_sha256=mr.digest(scores))
    # Exercise the on-disk branch without using historical files or production identities.
    rec.update(synthetic=False, frozen={"files": {"synthetic.pt": replay.sha256_file(checkpoint)}})
    prior = fixture_root / replay.ZIP
    prior.parent.mkdir(parents=True)
    checks = {"frozen_shared": {"scores": scores}}
    for c in probes.CHANNELS:
        checks["zero_" + c] = {"scores": r18.evaluate(model, ds, data, rec, CPU, zero=c)[1]}
    diag = {d: {"interventions": checks if d == ds else {}} for d in replay.DATASETS}
    with ZipFile(prior, "w") as z:
        z.writestr("diagnostics.json", json.dumps(diag))
    monkeypatch.setattr(replay, "PRIOR_SHA", replay.sha256_file(prior))
    audit = replay.audit(rec, {key: ref}, [ds])
    assert not audit["skipped"] and audit["frozen"]["receipt"] == "missing"
    result = replay.evaluate_one(*key, data, rec, CPU, ref, audit)
    assert result["frozen_r16"] == "unavailable"
    assert result["zero_check"] == "6/6" and len(result["rows"]) == 88
    assert all(r["epoch"] == 1 and r["weight_sha256"] == ref["weight_sha256"] for r in result["rows"])
    audit["zeros"][ds]["zero_A"] = mr.digest([])
    with pytest.raises(ValueError, match="direct-zero logits"):
        replay.evaluate_one(*key, data, rec, CPU, ref, audit)
    checkpoint.write_bytes(b"changed fixture after audit")
    with pytest.raises(ValueError, match="after preflight"):
        replay.evaluate_one(*key, data, rec, CPU, ref, audit)


def test_missing_and_corrupt_cells_are_reported_before_load(fixture_root):
    ds, mode = "meld", "track_matched"
    key = ds, mode, 100
    file = replay.old_path(*key)
    assert file == fixture_root / replay.R19 / "runs/s100/meld/track_matched/best.pt"
    with pytest.raises(ValueError, match="unknown replay"):
        replay.old_path(ds, "../bad", 100)
    data, rec = _fixture(ds)
    rec.update(synthetic=False, frozen={"files": {"fake.pt": mr.digest([])}})
    ref = dict(weight_sha256=mr.digest([]))
    for reason in ("missing", "SHA256 differs"):
        audit = replay.audit(rec, {key: ref}, [ds])
        result = replay.evaluate_one(*key, data, rec, CPU, ref, audit)
        assert result["reason"].startswith(reason)
        if reason == "missing":
            assert not file.exists()
            file.parent.mkdir(parents=True)
            file.write_bytes(b"synthetic non-checkpoint")
    assert file.read_bytes() == b"synthetic non-checkpoint"


def test_reject_reference_drift_and_wrong_archive(fixture_root, monkeypatch):
    model = build("shared", True, 42).eval()
    data, rec = _fixture("meld")
    stats, scores = r18.evaluate(model, "meld", data, rec, CPU)
    args = model, "meld", data, rec, CPU
    altered = dict(stats, correct=stats["correct"] + 1)
    for dev, actual in ((stats, scores[::-1]), (altered, scores)):
        with pytest.raises(ValueError, match="full-input replay"):
            replay.validated(*args, dict(dev=dev, logits_sha256=mr.digest(actual)))
    archive = fixture_root / "fixture.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("receipt.json", json.dumps({"seed_list": list(replay.SEEDS), "synthetic": True}))
    with pytest.raises(ValueError, match="missing or changed"):
        replay.references(archive)
    monkeypatch.setattr(replay.paired, "ARCHIVE_SHA256", replay.sha256_file(archive))
    with pytest.raises(ValueError, match="not the paired"):
        replay.references(archive)
