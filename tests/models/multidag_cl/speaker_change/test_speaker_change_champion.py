"""No real outputs, checkpoints, or datasets are read by these tests."""
import math

import pytest
import torch

from scripts.runtime.multidag_cl_speaker_change import champion as c


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    return tmp_path / "outputs/20261221/merc_speaker_change"


def _run(base, mode, meld=False):
    prefix = "meld_" if meld else ""
    return base / "runs" / f"{prefix}{mode}_speaker_change_2026"


def _dev(score, accuracy=0.5):
    return dict(weighted_f1=score, accuracy=accuracy)


def _iem(run, payload):
    path = run / "checkpoints/best_model.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_strict_unrounded_independent_records(workspace, monkeypatch):
    base = c.ROOT / "tmp/speaker_change_trial/20261221/merc_speaker_change"
    folder = base / "best_models"
    index = folder / "leaderboard.json"
    monkeypatch.setattr(c, "_inherit", lambda *_: pytest.fail("synthetic touched a historical run"))
    assert c.initialize(base, True) == dict(synthetic=True, iemocap=None, meld=None)
    initial = _run(base, "plain")
    _iem(initial, b"opaque complete checkpoint")
    c.iemocap_epoch(initial, "plain", 1, _dev(0.73))
    first = c.read_json(index)["iemocap"]
    higher = math.nextafter(0.73, 1.)
    run = _run(base, "full")
    c.iemocap_epoch(run, "full", 1, _dev(0.73, 1.))
    c.iemocap_epoch(run, "full", 2, _dev(0.72))
    assert c.read_json(index)["iemocap"] == first
    _iem(run, b"new complete checkpoint")
    c.iemocap_epoch(run, "full", 3, _dev(higher, 0.1))
    best = {"x": torch.tensor([3])}
    meld = _run(base, "stable", meld=True)
    c.meld_epoch(meld, "stable", 1, _dev(0.3), best)
    c.meld_epoch(meld, "stable", 2, _dev(0.3, 0.9), {"x": torch.tensor([4])})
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
    base = c.ROOT / "tmp/speaker_change_trial/20261221/merc_speaker_change"
    c.initialize(base, True)
    run = _run(base, "full")
    for epoch, loss in enumerate((1.4, 1.2, 1.2, 1.3), 1):
        _iem(run, bytes([epoch]))
        c.iemocap_epoch(run, "full", epoch, dict(_dev(.73), loss=loss))
    c.iemocap_epoch(_run(base, "stable"), "stable", 1, dict(_dev(.73), loss=.8))
    winner = c.initialize(base, True)["iemocap"]
    assert winner["mode"] == "full" and winner["epoch"] == 2 and winner["selection_loss"] == 1.2
    assert (base / "best_models" / winner["weights"]).read_bytes() == bytes([2])


def _legacy(monkeypatch):
    runs = c.ROOT / "outputs/20261221/merc_representation/runs"
    deploy = runs / "prototype_representation_2026/checkpoints/deploy_state_dict.pt"
    deploy.parent.mkdir(parents=True)
    deploy.write_bytes(b"R10 IEMOCAP deployed")
    monkeypatch.setattr(c, "_DEPLOY_SHA", c.sha256_file(deploy))
    folder = runs.parents[1] / "merc_role_decoder/runs/meld_inertia_role_decoder_2026"
    folder.mkdir(parents=True)
    history = [dict(epoch=i, dev=dict(loss=1., **_dev(0.2))) for i in range(1, 21)]
    history[17]["dev"].update(_dev(0.5704651777145243, 650 / 1109))
    monkeypatch.setattr(c, "_HISTORY_SHA", c.digest(history))
    slot = folder / "slot0.pt"
    data = dict(identity=c._MELD_ID, history=history, best_epoch=18,
                best_model={"w": torch.tensor([18])}, model={"w": torch.tensor([20])})
    monkeypatch.setattr(c, "_MELD_SCHEMA_SHA", c.digest({"w": ["torch.int64", [1]]}))
    torch.save(data, slot)
    state = dict(identity=c._MELD_ID, epoch=20, history_sha256=c.digest(history),
                 checkpoint_sha256=c.sha256_file(slot))
    c.durable_json(folder / "commit.json", state)
    return deploy, slot, state, data


def test_missing_then_verified_r10_r13_then_r14(workspace, monkeypatch):
    state = c.initialize(workspace, False)
    assert state["iemocap"]["weighted_f1"] == 0.7157684455486505
    assert state["iemocap"]["accuracy"] == 705 / 980 and state["iemocap"]["epoch"] == 8
    assert state["meld"]["weighted_f1"] == 0.5704651777145243
    assert state["meld"]["accuracy"] == 650 / 1109 and state["meld"]["epoch"] == 18
    assert (state["iemocap"]["round"], state["iemocap"]["mode"]) == ("R10", "prototype")
    assert (state["meld"]["round"], state["meld"]["mode"]) == ("R13", "inertia")
    assert all(state[k]["weights"] is None and state[k]["status"] == "ASSET_UNAVAILABLE" for k in c._LEADERS)
    c.iemocap_epoch(_run(workspace, "plain"), "plain", 1, _dev(0.71))
    c.meld_epoch(_run(workspace, "change", True), "change", 1, _dev(0.5704651777145243), None)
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
    assert set(selected) == {"w"} and selected["w"].item() == 18
    old = slot.read_bytes()
    c.meld_epoch(_run(workspace, "speaker", True), "speaker", 2, _dev(0.6), {"w": torch.tensor([2])})
    current = c.initialize(workspace, False)
    assert current["iemocap"] == state["iemocap"] and current["meld"]["round"] == "R14"
    assert slot.read_bytes() == old and calls == [slot]
    assert (folder / state["meld"]["weights"]).is_file()


@pytest.mark.parametrize("change", ["identity", "digest", "epoch", "broken", "schema", "history", "commit"])
def test_untrusted_history_never_supplies_weights(workspace, monkeypatch, change):
    deploy, slot, state, data = _legacy(monkeypatch)
    deploy.write_bytes(b"wrong")
    if change == "identity":
        state["identity"] = dict(c._MELD_ID, binding="0" * 64)
    elif change == "digest":
        state["checkpoint_sha256"] = "1" * 64
    elif change == "commit":
        state["epoch"] = 18
    else:
        if change == "epoch":
            torch.save(dict(data, best_epoch=20), slot)
        elif change == "history":
            data["history"][4]["dev"]["loss"] += 1
            torch.save(data, slot)
        elif change == "schema":
            torch.save(dict(data, best_model={"other": torch.tensor([18])}), slot)
        else:
            slot.write_bytes(b"corrupt")
        state["checkpoint_sha256"] = c.sha256_file(slot)
    if change in ("identity", "digest", "commit"):
        monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("unchecked load"))
    c.durable_json(slot.parent / "commit.json", state)
    result = c.initialize(workspace, False)
    assert result["iemocap"]["round"] == "R10" and result["meld"]["round"] == "R13"
    assert all(result[k]["weights"] is None for k in c._LEADERS)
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
    assert state["iemocap"]["epoch"] == 4 and state["iemocap"]["round"] == "R14"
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
        c.meld_epoch(_run(workspace, "plain", True), "stable", 1, _dev(0.6), {})
    with pytest.raises(ValueError, match="Dev metrics"):
        c.iemocap_epoch(_run(workspace, "stable"), "stable", 1, _dev(float("nan")))
    with pytest.raises(ValueError, match="CPU model"):
        c.meld_epoch(_run(workspace, "stable", True), "stable", 1, _dev(0.6), {"model": {}})


def test_changed_promotion_receipt_is_not_replayed(workspace):
    c.initialize(workspace, False)
    run = _run(workspace, "change")
    _iem(run, b"winner")
    c.iemocap_epoch(run, "change", 4, _dev(0.74))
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
    runs = {"plain": dict(best_epoch=1, history=[dict(dev=dev)])}
    meld = {"full": dict(endpoints=dict(selected=dict(epoch=1)), epochs=[dict(dev=dev)])}
    c.verify_leaders(workspace, False, runs, meld)


def test_both_floors_require_strict_gain_even_on_a_refit(workspace):
    board = c.initialize(workspace, False)
    iem, meld = board["iemocap"], board["meld"]
    irun = _run(workspace, "prototype")
    mrun = _run(workspace, "inertia", True)
    c.iemocap_epoch(irun, "prototype", 1, dict(_dev(iem["weighted_f1"], 1.), loss=0.))
    c.meld_epoch(mrun, "inertia", 1, dict(_dev(meld["weighted_f1"], 1.), loss=0.), None)
    assert c.initialize(workspace, False) == board
    _iem(irun, b"best")
    c.iemocap_epoch(irun, "prototype", 2, _dev(math.nextafter(iem["weighted_f1"], 1.)))
    assert c.initialize(workspace, False)["meld"] == meld
    c.meld_epoch(mrun, "inertia", 2, _dev(math.nextafter(meld["weighted_f1"], 1.)), {"v": torch.tensor(2)})
    promoted = c.initialize(workspace, False)
    assert all(promoted[k]["round"] == "R14" and promoted[k]["epoch"] == 2 for k in c._LEADERS)


def test_verify_meld_loss_tiebreak_and_winning_mode(workspace):
    c.initialize(workspace, False)
    run = _run(workspace, "full", True)
    history = []
    for i, loss in enumerate((1.4, 1.2, 1.2), 1):
        dev = dict(_dev(.60), loss=loss)
        history.append(dict(epoch=i, dev=dev))
        c.meld_epoch(run, "full", i, dev, {"w": torch.tensor(i)})
    leader = c.initialize(workspace, False)["meld"]
    assert leader["epoch"] == 2
    result = dict(endpoints=dict(selected=dict(epoch=2)), epochs=history)
    c.verify_leaders(workspace, False, {}, {"full": result})
    with pytest.raises(ValueError, match="differs"):
        c.verify_leaders(workspace, False, {}, {"inertia": result})
    for wrong_epoch in (0, 1, 3, 4):
        result["endpoints"]["selected"]["epoch"] = wrong_epoch
        with pytest.raises(ValueError, match="selected epoch"):
            c.verify_leaders(workspace, False, {}, {"full": result})


def test_legacy_recovery_preserves_other_dataset_and_original_files(workspace, monkeypatch):
    deploy, slot, _, _ = _legacy(monkeypatch)
    board = c.initialize(workspace, False)
    folder = workspace / "best_models"
    iem, meld = board["iemocap"], board["meld"]
    (folder / iem["weights"]).unlink()
    (folder / "leaderboard.json").unlink()
    assert c.initialize(workspace, False) == board
    (folder / meld["weights"]).write_bytes(b"truncated")
    run = dict(endpoints=dict(selected=dict(epoch=1)), epochs=[dict(dev=_dev(.52))])
    with pytest.raises(ValueError, match="damaged"):
        c.verify_leaders(workspace, False, {}, {"inertia": run})
    damaged = c.initialize(workspace, False)
    assert damaged["meld"]["status"] == "IDENTITY_MISMATCH" and damaged["iemocap"] == iem
    assert (folder / meld["weights"]).read_bytes() == b"truncated"
    assert deploy.read_bytes() == b"R10 IEMOCAP deployed"
    assert c.sha256_file(slot) == c.read_json(slot.parent / "commit.json")["checkpoint_sha256"]


def test_no_receipt_can_move_a_historical_winner_to_another_round(workspace, monkeypatch):
    _legacy(monkeypatch)
    leader = c.initialize(workspace, False)["meld"]
    forged = dict(leader, mode="prototype", round="R10")
    c.durable_json(workspace / "best_models" / f"meld_{c.digest(forged)}.json", forged)
    with pytest.raises(ValueError, match="historical leader"):
        c.initialize(workspace, False)
