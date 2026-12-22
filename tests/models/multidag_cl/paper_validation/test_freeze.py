"""Synthetic R16 identities, safe loading and tamper checks. No dataset files required."""
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_paper_validation import freeze as f


def test_real_manifest_is_small_and_fixed(tmp_path):
    ref = f.manifest()
    assert ref["head"] == "02743b384f86c82c5429f2b582a4b40821e49544"
    assert ref["archive_sha256"] == "54550a19f398bdf8bf3fcf2ed2a40bd2c8bdb694a85c3ab941e9123f160a4707"
    for name, epoch, correct, arms in (("iemocap", 9, 708, 11), ("meld", 16, 644, 8)):
        best = ref[name]["best"]
        assert len(best) == arms
        assert (best["shared"]["epoch"], best["shared"]["correct"]) == (epoch, correct)
        assert set(ref[name]["population"]) == {"train", "dev"}
    assert all(key not in json.dumps(ref) for key in ("utterance_id", "dialogue_id", "logits", '"predictions"'))
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="SHA256"):
        f.archived(bad)
    with pytest.raises(ValueError, match="Train/Dev"):
        f.verify_replay(tmp_path, {"train": (), "dev": (), "unexpected": ()}, {}, {})


def _save(path, value):
    torch.save(value, path)
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def assets(tmp_path, monkeypatch):
    ref = f.manifest()
    src, dest = tmp_path / "r16", tmp_path / "r18"
    monkeypatch.setattr(f, "ROOT", tmp_path)
    monkeypatch.setattr(f, "R16", src)
    monkeypatch.setattr(f, "DEST", dest)
    monkeypatch.setattr(f, "manifest", lambda: ref)
    i = src / "runs/shared_speaker_bridge_2026/checkpoints"
    m = src / "runs/meld_shared_speaker_bridge_2026"
    i.mkdir(parents=True)
    m.mkdir()
    model = f.candidate(2026, "shared")
    cfg = ref["iemocap"]
    scores = cfg["best"]["shared"]
    history = [dict(epoch=n, dev=scores) for n in range(1, 10)]
    ck = dict(**HOLD, experiment=cfg["identity"], git_head=ref["head"], epoch=9,
              synthetic_only=False, epoch_complete=True, selector={"best": {"epoch": 9}},
              model_state_dict=model.state_dict(), history=history, rng_state=np.random.get_state(),
              best_dev_weighted_f1=scores["weighted_f1"])
    cfg["history_sha256"] = f.paired.digest(history)
    cfg["checkpoints"]["best_model.pt"] = _save(i / "best_model.pt", ck)
    cfg["checkpoints"]["deploy_state_dict.pt"] = _save(i / "deploy_state_dict.pt", model.deployment().state_dict())

    cfg = ref["meld"]
    model = f.meld_model("shared")
    cfg["identity"]["initial"] = f.paired.initial_hash(model)
    last = model.state_dict()
    with torch.no_grad():
        model.change.weight.fill_(0.012)
    best = {name: t.clone() for name, t in model.state_dict().items()}
    model.change.weight.detach().zero_()
    scores = cfg["best"]["shared"]
    history = [dict(epoch=n, dev=dict(scores, loss=1 if n == 16 else 2)) for n in range(1, 21)]
    cfg["history_sha256"] = f.paired.digest(history)
    slot = dict(identity=cfg["identity"], history=history, model=last, best_model=best, best_epoch=16)
    commit = dict(identity=cfg["identity"], epoch=20, history_sha256=cfg["history_sha256"],
                  checkpoint_sha256=_save(m / "slot0.pt", slot))
    (m / "commit.json").write_text(json.dumps(commit), encoding="utf-8")
    return dest, i, m


def test_seal_is_repeatable_and_reads_only_best(assets):
    dest, i, m = assets
    receipt = f.seal(dest)
    mtimes = {p: p.stat().st_mtime_ns for p in dest.iterdir()}
    assert f.seal(dest) == receipt
    assert {p: p.stat().st_mtime_ns for p in dest.iterdir()} == mtimes
    assert (dest / "best_model.pt").read_bytes() == (i / "best_model.pt").read_bytes()
    for name in ("iemocap", "meld"):
        model = f.load_model(dest, name)
        assert not model.training and not model.deploy
        assert f.load_model(dest, name, deploy=True).deploy
        if name == "meld":
            assert torch.all(model.change.weight == .012)
    (dest / f._MELD).write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA256"):
        f.load_model(dest, "meld")
    with pytest.raises(ValueError, match="SHA256"):
        f.seal(dest)
    assert (dest / f._MELD).read_bytes() == b"altered"


def test_refuse_mismatched_slot_and_missing_source(assets):
    dest, i, m = assets
    path = m / "commit.json"
    commit = json.loads(path.read_text(encoding="utf-8"))
    commit["history_sha256"] = "0" * 64
    path.write_text(json.dumps(commit), encoding="utf-8")
    with pytest.raises(ValueError, match="MELD commit"):
        f.seal(dest)
    assert not dest.exists()
    (i / "best_model.pt").unlink()
    with pytest.raises(FileNotFoundError, match="ASSET_UNAVAILABLE"):
        f.seal(dest)
    assert not dest.exists()


def test_changed_logits_even_with_same_class_and_metrics():
    spec = f.manifest()
    scores = spec["meld"]["best"]["shared"]
    rows = [[1, 0, 0, 0, [2., 0., 0., 0., 0., 0., 0.]]]
    scores["predictions_sha256"] = f.paired.digest(rows)
    assert f._check_replay(spec, "meld", scores, rows)["epoch"] == 16
    rows[0][-1][0] += .0001
    with pytest.raises(ValueError, match="logits"):
        f._check_replay(spec, "meld", scores, rows)


def test_original_shared_checkpoint_can_be_safely_replayed(tmp_path, monkeypatch):
    """Exercise the actual R16 checkpoint writer with synthetic CPU data and one epoch."""
    from scripts.runtime.multidag_cl_e1.runtime import train_arm
    from scripts.runtime.multidag_cl_paper_validation import training as current
    from scripts.runtime.multidag_cl_r3_screen.evidence import Journal
    from scripts.runtime.multidag_cl_role_history import evidence as parent
    from scripts.runtime.multidag_cl_speaker_bridge import training as bridge

    # Keep this fixture independent of the checkout and champion publication.
    monkeypatch.setattr(parent, "bound_inventory", lambda *args: ({}, {}))
    monkeypatch.setattr(parent, "git_head", lambda: "a" * 40)
    monkeypatch.setattr(bridge, "iemocap_epoch", lambda *args: None)
    data, opts, receipt, _ = parent.prepare(True, parent.git_head(), tmp_path, qualification=False, synthetic_turns=True)
    journal = Journal(tmp_path / "ledger.json", limit=len(opts["signatures"]),
                      identity=dict(recipe_sha256=opts["binding"], trajectory="shared", seed=2026))
    trial = f.IemoTrial(data, "shared", journal=journal, **opts)
    result = train_arm(trial, tmp_path / "run", epochs=1)
    folder = tmp_path / "run/checkpoints"
    ck = f._load((folder / "best_model.pt").read_bytes(), checkpoint=True)
    trial.validate_checkpoint(ck)
    assert ck["experiment"] == result["experiment"]
    assert ck["history"] == result["history"][:ck["epoch"]]
    replay = f.IemoTrial(data, "shared", data=opts["data"], synthetic=True, head=opts["head"],
                         binding=opts["binding"], tape=opts["tape"])
    assert replay.experiment == ck["experiment"]
    assert replay.pairing["population"] == result["batch_pairing"]["population"]
    replay.model.load_state_dict(ck["model_state_dict"], strict=True)
    deploy = f._load((folder / "deploy_state_dict.pt").read_bytes())
    assert f._state_identity(replay.model.deployment().state_dict()) == f._state_identity(deploy)
    original = result["Best"]
    ref = dict(original["metrics"], epoch=ck["epoch"], predictions_sha256=f.paired.digest(original["predictions"]))
    report = replay.endpoint_report()
    spec = {"iemocap": {"best": {"shared": ref}}}
    assert f._check_replay(spec, "iemocap", report["metrics"], report["predictions"])["epoch"] == 1

    # The new ablation wrapper and hand-built batching must preserve all logits.
    shared = current.build("shared", False)
    shared.load_state_dict(ck["model_state_dict"], strict=True)
    rec = dict(tape=receipt["tape"], iemocap=dict(counts=receipt["counts"]))
    _, scores = current.evaluate(shared, "iemocap", data, rec, torch.device("cpu"))
    assert scores == [row["logits"] for row in original["predictions"]]


def test_meld_loaded_state_matches_r18_readout():
    from scripts.runtime.multidag_cl_paper_validation import training as current

    data, plan = f.paired.data_for(f.ROOT, True)
    old = f.meld_model("shared")
    old.change.weight.detach().fill_(.001)
    device = torch.device("cpu")
    _, ref = f.paired.evaluate(old, data["dev"], plan["batch_size"], device)
    model = current.build("shared", True)
    model.load_state_dict(old.state_dict(), strict=True)
    _, scores = current.evaluate(model, "meld", data, {"meld": plan}, device)
    assert scores == [r[-1] for r in ref]
