"""No real outputs, checkpoints, or datasets are read by these tests."""
import math

import pytest
import torch

from scripts.runtime.multidag_cl_role_decoder import champion as c


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    return tmp_path / "outputs/20261221/merc_role_decoder"


def _run(base, mode, meld=False):
    prefix = "meld_" if meld else ""
    return base / "runs" / f"{prefix}{mode}_role_decoder_2026"


def _dev(score, accuracy=0.5):
    return dict(weighted_f1=score, accuracy=accuracy)


def _iem(run, payload):
    path = run / "checkpoints/best_model.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_strict_unrounded_independent_records(workspace, monkeypatch):
    base = c.ROOT / "tmp/role_decoder_trial/20261221/merc_role_decoder"
    folder = base / "best_models"
    index = folder / "leaderboard.json"
    monkeypatch.setattr(c, "_inherit", lambda *_: pytest.fail("synthetic touched R10"))
    assert c.initialize(base, True) == dict(synthetic=True, iemocap=None, meld=None)
    initial = _run(base, "overlap")
    _iem(initial, b"opaque complete checkpoint")
    c.iemocap_epoch(initial, "overlap", 1, _dev(0.73))
    first = c.read_json(index)["iemocap"]
    higher = math.nextafter(0.73, 1.)
    run = _run(base, "full")
    c.iemocap_epoch(run, "full", 1, _dev(0.73, 1.))
    c.iemocap_epoch(run, "full", 2, _dev(0.72))
    assert c.read_json(index)["iemocap"] == first
    _iem(run, b"new complete checkpoint")
    c.iemocap_epoch(run, "full", 3, _dev(higher, 0.1))
    best = {"x": torch.tensor([3])}
    meld = _run(base, "static", meld=True)
    c.meld_epoch(meld, "static", 1, _dev(0.3), best)
    c.meld_epoch(meld, "static", 2, _dev(0.3, 0.9), {"x": torch.tensor([4])})
    state = c.read_json(index)
    iem, selected = state["iemocap"], state["meld"]
    assert iem["mode"] == "full" and iem["epoch"] == 3 and iem["weighted_f1"] == higher
    assert iem["format"] == "checkpoint" and selected["format"] == "state_dict"
    assert (folder / first["weights"]).read_bytes() == b"opaque complete checkpoint"
    assert (folder / iem["weights"]).read_bytes() == b"new complete checkpoint"
    assert torch.load(folder / selected["weights"], map_location="cpu", weights_only=True) == best
    assert all(c.sha256_file(folder / row["weights"]) == row["sha256"] for row in (first, iem, selected))
    assert c.initialize(base, True) == state and len(list(folder.glob("*.pt"))) == 3
    assert not workspace.exists()


def test_tied_score_tracks_selected_epoch_only_within_run(workspace):
    base = c.ROOT / "tmp/role_decoder_trial/20261221/merc_role_decoder"
    c.initialize(base, True)
    run = _run(base, "full")
    for epoch, loss in enumerate((1.4, 1.2, 1.2, 1.3), 1):
        _iem(run, bytes([epoch]))
        c.iemocap_epoch(run, "full", epoch, dict(_dev(.73), loss=loss))
    c.iemocap_epoch(_run(base, "static"), "static", 1, dict(_dev(.73), loss=.8))
    winner = c.initialize(base, True)["iemocap"]
    assert winner["mode"] == "full" and winner["epoch"] == 2 and winner["selection_loss"] == 1.2
    assert (base / "best_models" / winner["weights"]).read_bytes() == bytes([2])


def _legacy(monkeypatch):
    runs = c.ROOT / "outputs/20261221/merc_representation/runs"
    deploy = runs / "prototype_representation_2026/checkpoints/deploy_state_dict.pt"
    deploy.parent.mkdir(parents=True)
    deploy.write_bytes(b"R10 IEMOCAP deployed")
    monkeypatch.setattr(c, "_DEPLOY_SHA", c.sha256_file(deploy))
    folder = runs / "meld_prototype_representation_2026"
    folder.mkdir()
    history = [dict(epoch=i, dev=dict(loss=1., **_dev(0.2))) for i in range(1, 21)]
    history[12]["dev"].update(_dev(0.5628379776022583, 646 / 1109))
    monkeypatch.setattr(c, "_HISTORY_SHA", c.digest(history))
    slot = folder / "slot0.pt"
    data = dict(identity=c._MELD_ID, history=history, best_epoch=13,
                best_model={"w": torch.tensor([13])}, model={"w": torch.tensor([20])})
    torch.save(data, slot)
    state = dict(identity=c._MELD_ID, epoch=20, history_sha256=c.digest(history),
                 checkpoint_sha256=c.sha256_file(slot))
    c.durable_json(folder / "commit.json", state)
    return deploy, slot, state, data


def test_missing_then_verified_r10_then_r13(workspace, monkeypatch):
    state = c.initialize(workspace, False)
    assert state["iemocap"]["weighted_f1"] == 0.7157684455486505
    assert state["iemocap"]["accuracy"] == 705 / 980 and state["iemocap"]["epoch"] == 8
    assert state["meld"]["weighted_f1"] == 0.5628379776022583
    assert state["meld"]["accuracy"] == 646 / 1109 and state["meld"]["epoch"] == 13
    assert all(state[k]["weights"] is None and state[k]["status"] == "ASSET_UNAVAILABLE" for k in c._R10)
    c.iemocap_epoch(_run(workspace, "overlap"), "overlap", 1, _dev(0.71))
    c.meld_epoch(_run(workspace, "relational", True), "relational", 1, _dev(0.5628379776022583), None)
    folder = workspace / "best_models"
    assert c.read_json(folder / "leaderboard.json") == state
    deploy, slot, _, _ = _legacy(monkeypatch)
    original_load = torch.load
    calls = []

    def checked_load(path, *, map_location, weights_only):
        assert path == slot and map_location == "cpu" and weights_only is True
        calls.append(path)
        return original_load(path, map_location=map_location, weights_only=True)

    monkeypatch.setattr(torch, "load", checked_load)
    state = c.initialize(workspace, False)
    assert calls == [slot]
    assert (folder / state["iemocap"]["weights"]).read_bytes() == deploy.read_bytes()
    selected = original_load(folder / state["meld"]["weights"], weights_only=True)
    assert set(selected) == {"w"} and selected["w"].item() == 13
    old = slot.read_bytes()
    c.meld_epoch(_run(workspace, "speaker", True), "speaker", 2, _dev(0.6), {"w": torch.tensor([2])})
    current = c.initialize(workspace, False)
    assert current["iemocap"] == state["iemocap"] and current["meld"]["round"] == "R13"
    assert slot.read_bytes() == old and calls == [slot]
    assert (folder / state["meld"]["weights"]).is_file()


@pytest.mark.parametrize("change", ["identity", "digest", "epoch", "broken"])
def test_untrusted_r10_never_supplies_weights(workspace, monkeypatch, change):
    deploy, slot, state, data = _legacy(monkeypatch)
    deploy.write_bytes(b"wrong")
    if change == "identity":
        state["identity"] = dict(c._MELD_ID, binding="0" * 64)
    elif change == "digest":
        state["checkpoint_sha256"] = "1" * 64
    else:
        if change == "epoch":
            torch.save(dict(data, best_epoch=20), slot)
        else:
            slot.write_bytes(b"corrupt")
        state["checkpoint_sha256"] = c.sha256_file(slot)
    if change in ("identity", "digest"):
        monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("unchecked load"))
    c.durable_json(slot.parent / "commit.json", state)
    result = c.initialize(workspace, False)
    assert all(result[k]["round"] == "R10" and result[k]["weights"] is None for k in c._R10)
    assert result["iemocap"]["status"] == "IDENTITY_MISMATCH"
    assert not list((workspace / "best_models").glob("*.pt"))


def test_interrupted_index_publication_and_replay(workspace, monkeypatch):
    folder = workspace / "best_models"
    index = folder / "leaderboard.json"
    original = c.initialize(workspace, False)
    run = _run(workspace, "prototype")
    _iem(run, b"unrounded winner")
    write = c.durable_json

    def interrupt(path, row):
        if path == index:
            raise OSError("simulated interruption")
        write(path, row)

    with monkeypatch.context() as patch:
        patch.setattr(c, "durable_json", interrupt)
        with pytest.raises(OSError, match="simulated"):
            c.iemocap_epoch(run, "prototype", 4, _dev(0.75))
    assert c.read_json(index) == original
    state = c.initialize(workspace, False)
    assert state["iemocap"]["epoch"] == 4 and state["iemocap"]["round"] == "R13"
    model = folder / state["iemocap"]["weights"]
    model.unlink()
    missing = c.initialize(workspace, False)
    assert missing["iemocap"]["weights"] is None and missing["iemocap"]["weighted_f1"] == 0.75
    c.iemocap_epoch(run, "prototype", 4, _dev(0.75))
    assert c.read_json(index) == state and model.read_bytes() == b"unrounded winner"
    model.write_bytes(b"truncated")
    assert c.initialize(workspace, False)["iemocap"]["status"] == "IDENTITY_MISMATCH"


def test_reject_wrong_scope_and_nonfinite(workspace):
    with pytest.raises(ValueError):
        c.initialize(workspace, True)
    with pytest.raises(ValueError):
        c.initialize(c.ROOT / "tmp/a", False)
    c.initialize(workspace, False)
    with pytest.raises(ValueError, match="different run"):
        c.meld_epoch(_run(workspace, "overlap", True), "static", 1, _dev(0.6), {})
    with pytest.raises(ValueError, match="Dev metrics"):
        c.iemocap_epoch(_run(workspace, "static"), "static", 1, _dev(float("nan")))
    with pytest.raises(ValueError, match="CPU model"):
        c.meld_epoch(_run(workspace, "static", True), "static", 1, _dev(0.6), {"model": {}})


def test_changed_promotion_receipt_is_not_replayed(workspace):
    c.initialize(workspace, False)
    run = _run(workspace, "relational")
    _iem(run, b"winner")
    c.iemocap_epoch(run, "relational", 4, _dev(0.74))
    receipt, = (workspace / "best_models").glob("iemocap_*.json")
    c.durable_json(receipt, dict(c.read_json(receipt), weighted_f1=1.))
    with pytest.raises(ValueError, match="promotion receipt"):
        c.initialize(workspace, False)

def test_first_publication_rejects_truncation_and_unmatched_leaders(workspace):
    c.initialize(workspace, False)
    mode = "full"
    run = _run(workspace, mode)
    _iem(run, b"leader")
    dev = dict(_dev(.75), loss=1.25)
    c.iemocap_epoch(run, mode, 1, dev)
    runs = {mode: dict(best_epoch=1, history=[dict(dev=dev)])}
    c.verify_leaders(workspace, False, runs, {})
    with pytest.raises(ValueError, match="differs"):
        c.verify_leaders(workspace, False, {"inertia": runs[mode]}, {})
    folder = workspace / "best_models"
    weight = folder / c.read_json(folder / "leaderboard.json")["iemocap"]["weights"]
    weight.write_bytes(b"cut")
    for _ in range(2):
        with pytest.raises(ValueError, match="damaged"):
            c.verify_leaders(workspace, False, runs, {})
        c.initialize(workspace, False)


def test_verified_reference_scores_survive_absent_assets(workspace):
    c.initialize(workspace, False)
    dev = _dev(.5)
    runs = {"overlap": dict(best_epoch=1, history=[dict(dev=dev)])}
    meld = {"full": dict(endpoints=dict(selected=dict(epoch=1)), epochs=[dict(dev=dev)])}
    c.verify_leaders(workspace, False, runs, meld)
