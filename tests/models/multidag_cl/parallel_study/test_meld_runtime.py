"""Synthetic CPU checks of MELD epoch commits, replay and optional input handling."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as rt
from scripts.runtime.multidag_cl_parallel_study.meld_data import MELD_SIZE


def _receipt(plan):
    return {"synthetic": True, "meld": plan, "binding_sha256": rt.digest({"synthetic": True, "meld": plan})}


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    # Only the tiny CPU fixture bypasses Git validation. The real data loader,
    # GPU and the remote output roots are outside the scope of these tests.
    data, plan = rt.data_for(tmp_path, tiny=True)
    checks = []

    def check_synthetic(receipt):
        assert receipt["synthetic"] is True
        checks.append(receipt["binding_sha256"])

    monkeypatch.setattr(rt, "check_bound_sources", check_synthetic)
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]), TemporaryDirectory(dir=tmp_path) as work:
            yield data, _receipt(plan), Path(work), checks
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


@pytest.mark.parametrize("mode", rt.MELD_MODES)
def test_pause_resume_matches_uninterrupted_and_reread_is_idempotent(experiment, mode):
    data, receipt, root, checks = experiment
    folder = root / "resume"
    assert rt.fit(mode, data, receipt, folder, pause_at=1) is None
    state = rt.read_json(folder / "commit.json")
    assert state["epoch"] == 1 and state["identity"]["mode"] == mode
    assert state["checkpoint_sha256"] == rt.sha256_file(folder / "slot1.pt")
    assert not (folder / "result.json").exists()
    assert checks == [receipt["binding_sha256"]] * 2

    # A partially written second slot has no commit. It must not be restored.
    (folder / "slot0.pt").write_bytes(b"uncommitted second epoch")
    resumed = rt.fit(mode, data, receipt, folder)
    assert len(checks) == 4
    full = rt.fit(mode, data, receipt, root / "full")
    assert full == resumed == rt.read_json(folder / "result.json")
    assert full["updates"] == 4
    assert full["parameters"] == 2135985 and full["deployed"] == 2134627
    for epoch in full["epochs"]:
        assert sorted(i for step in epoch["steps"] for i in step["ids"]) == list(range(5))
    chosen = max(full["epochs"], key=lambda e: (e["dev"]["weighted_f1"], -e["dev"]["loss"], -e["epoch"]))
    for endpoint, row in (("selected", chosen), ("last", full["epochs"][-1])):
        report = resumed["endpoints"][endpoint]
        assert report["epoch"] == row["epoch"]
        assert report["metrics"] == row["dev"] == rt.score(report["predictions"])
        assert len(report["predictions"]) == 15
    committed = (folder / "commit.json").read_bytes()
    prior_checks = len(checks)
    assert rt.fit(mode, data, receipt, folder) == full
    assert (folder / "commit.json").read_bytes() == committed and len(checks) == prior_checks
    assert len((folder / "epochs.log").read_text(encoding="utf-8").splitlines()) == 2


def test_resume_rejects_another_mode_or_bound_recipe_and_corrupt_checkpoint(experiment):
    data, receipt, folder, _ = experiment
    assert rt.fit("turn", data, receipt, folder, pause_at=1) is None
    committed = (folder / "commit.json").read_bytes()
    changed = _receipt(dict(receipt["meld"], batch_size=1))
    for mode, plan in (("speaker", receipt), ("turn", changed)):
        with pytest.raises(ValueError, match="mismatch"):
            rt.fit(mode, data, plan, folder)
    assert committed == (folder / "commit.json").read_bytes()

    # A corrupt committed checkpoint must not fall back to a fresh fit.
    with (folder / "slot1.pt").open("r+b") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint changed"):
        rt.fit("turn", data, receipt, folder)
    assert committed == (folder / "commit.json").read_bytes()
    assert not (folder / "result.json").exists()


def test_resume_rejects_history_tampering_and_premature_result(experiment):
    data, receipt, folder, _ = experiment
    rt.fit("speaker", data, receipt, folder, pause_at=1)
    commit = folder / "commit.json"
    state = rt.read_json(commit)
    (folder / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="without a matching committed checkpoint"):
        rt.fit("speaker", data, receipt, folder)
    state["history_sha256"] = "0" * 64
    commit.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid MELD checkpoint"):
        rt.fit("speaker", data, receipt, folder)


def test_missing_or_mismatched_optional_features_never_reach_decoder(tmp_path, monkeypatch):
    def should_not_decode(path):
        pytest.fail(f"unverified input reached the decoder: {path}")

    monkeypatch.setattr(rt, "load_meld", should_not_decode)
    assert rt.data_for(tmp_path, tiny=False) == (None, {"status": "SKIPPED_NO_REGULAR_FILE"})
    with TemporaryDirectory(dir=tmp_path) as scratch:
        root = Path(scratch)
        path = root / rt.MELD_PATH
        path.parent.mkdir(parents=True)
        path.write_bytes(b"wrong")
        assert rt.data_for(root, tiny=False) == (None, {"status": "SKIPPED_DIGEST_MISMATCH", "bytes": 5})
        # Match the size but not the pinned digest. The file has no pickle contents.
        with path.open("wb") as f:
            f.truncate(MELD_SIZE)
        assert rt.data_for(root, tiny=False) == (None, {"status": "SKIPPED_DIGEST_MISMATCH", "bytes": MELD_SIZE})


@pytest.mark.parametrize("all_missing", [False, True])
def test_auxiliary_loss_accepts_either_visible_channel_and_excludes_padding(all_missing):
    labels = torch.tensor([[0, 1, 2, -1]])
    args = {"mask": labels.ge(0), "audio": torch.zeros(1, 4, 2), "visual": torch.zeros(1, 4, 2)}
    if not all_missing:
        args["audio"][0, 0, 1] = 1
        args["visual"][0, 1, 0] = 1
    g = torch.Generator().manual_seed(77)
    scores = {name: torch.randn(1, 4, 7, generator=g, requires_grad=True)
              for name in ("logits", "text_logits", "av_logits")}
    loss = rt.objective(scores, labels, args)
    main, text = [F.cross_entropy(scores[k][0, :3], labels[0, :3]) for k in ("logits", "text_logits")]
    extra = 0 if all_missing else F.cross_entropy(scores["av_logits"][0, :2], labels[0, :2])
    torch.testing.assert_close(loss, main + rt.PLAN["meld"]["auxiliary_weight"] * (text + extra))
    loss.backward()
    assert all(not torch.count_nonzero(t.grad[0, 3]) for t in scores.values())
    grad = scores["av_logits"].grad
    assert not torch.count_nonzero(grad[0, 2:])
    assert bool(torch.count_nonzero(grad)) == (not all_missing)
