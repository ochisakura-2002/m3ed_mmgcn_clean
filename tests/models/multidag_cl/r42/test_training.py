"""R42 CPU-only regression checks on synthetic data."""
from copy import deepcopy
import json

import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r42 import training
from scripts.runtime.multidag_cl_seed_study import evidence, models, training as study
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything

CPU = torch.device("cpu")
SEED = 42


@pytest.fixture(scope="module", autouse=True)
def isolated():
    state, threads = checkpoint.rng(CPU), torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        checkpoint.restore(state, CPU)
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    raw, data, _, _, _ = evidence.inputs_for(True, tmp_path_factory.mktemp("r42_np"), False, seeds=(SEED,))
    # The old IEMOCAP Train batches and step signatures must never be needed.
    raw.pop("binding_sha256")
    raw["tape"].pop("train")
    raw["streams"] = {str(SEED): {"signatures": []}}
    raw["binding_sha256"] = mr.digest(raw)
    rec = training.bind(raw)
    seed_everything(CPU, SEED)
    return raw, rec, data, checkpoint.rng(CPU)


def test_scope_initialization_and_probes(panel, tmp_path):
    raw, rec, data, stream = panel
    assert "r42_training" not in raw and rec["r42_training"]["parent_binding"] == raw["binding_sha256"]
    assert rec["r42_training"]["max_fits"] == 5 and rec["r42_training"]["max_updates"] == 20
    assert training.MODES == {"iemocap": ("no_prototype", "np_adjacent_matched"),
                              "meld": ("np_adjacent_matched", "np_adjacent", "np_no_change")}
    for ds, modes in training.MODES.items():
        before = torch.get_rng_state()
        result = training.probe(ds, data[ds], rec, CPU)
        assert result["backward"] == len(modes) and result["updates"] == 0
        assert torch.equal(before, torch.get_rng_state())
        for mode in modes:
            model = training.build(mode, ds == "meld", SEED)
            assert mr.initial_hash(model) == raw[ds]["initial"]["42"]["no_prototype"]
            assert sum(p.numel() for p in model.parameters()) == rec[ds]["sizes"][mode]
            assert model.deployment_parameter_count() == rec[ds]["deployed_sizes"][mode]
    with pytest.raises(ValueError, match="unregistered"):
        training.build("no_prototype", True, SEED)
    with pytest.raises(ValueError, match="unregistered"):
        training.fit(tmp_path, "iemocap", "np_adjacent", data["iemocap"], rec, CPU, stream, SEED)
    with pytest.raises(ValueError, match="split"):
        training.probe("meld", dict(data["meld"], unexpected=[]), rec, CPU)
    bad = deepcopy(rec)
    bad["iemocap"]["epochs"] += 1
    with pytest.raises(ValueError, match="receipt"):
        training.probe("iemocap", data["iemocap"], bad, CPU)
    rows = list(data["iemocap"]["train"])
    rows[0] = dict(rows[0], dialogue_id="Ses04F_forbidden")
    with pytest.raises(ValueError, match="Ses04"):
        training.probe("iemocap", dict(data["iemocap"], train=rows), rec, CPU)


def _tape(result):
    return [[(s["batch"], s["targets"], s["rng_in"], s["rng_out"]) for s in r["steps"]]
            for r in result["history"]]


def test_fixed_epoch_no_early_dev_and_resume(panel, tmp_path, monkeypatch):
    _, rec, data, stream = panel
    ds, mode = "iemocap", "no_prototype"
    folder = tmp_path/"resume"
    args = ds, mode, data[ds], rec, CPU, stream, SEED
    calls, losses = [], []
    evaluate, objective = validation.evaluate, models.objective

    def counted(*args, **kwargs):
        calls.append((args[1], kwargs.get("split", "dev")))
        return evaluate(*args, **kwargs)

    def tracked(model, loss, x, y, mel, index):
        losses.append((loss, mel, index))
        return objective(model, loss, x, y, mel, index)

    def forbidden(*args, **kwargs):
        pytest.fail("IEMOCAP must not use a development checkpoint selector or evaluate early")

    monkeypatch.setattr(validation, "evaluate", counted)
    monkeypatch.setattr(models, "objective", tracked)
    monkeypatch.setattr(mr, "selection", forbidden)
    monkeypatch.setattr(study, "train_epoch", forbidden)
    monkeypatch.setattr(checkpoint, "profile", forbidden)
    # The first epoch cannot even iterate over Dev.
    guarded = dict(data[ds], dev=None)
    assert training.fit(folder, ds, mode, guarded, rec, CPU, stream, SEED, pause=1) is None
    assert not calls and not (folder/"best.pt").exists()
    with pytest.raises(ValueError, match="identity"):
        training.fit(folder, ds, "np_adjacent_matched", data[ds], rec, CPU, stream, SEED)
    assert training.fit(folder, *args, pause=2) is None
    assert calls == [(ds, "dev")]
    resumed = training.fit(folder, *args)
    assert losses == [("no_prototype", False, i) for i in range(4)]
    assert resumed == training.read_result(folder, rec, ds, mode, SEED) == training.fit(folder, *args)
    assert resumed["selected"] == rec[ds]["epochs"] == 2 and resumed["best"] == resumed["last"]
    assert resumed["history"][0]["dev"] is None and resumed["history"][0]["predicted"] is None
    assert calls == [(ds, "dev")]
    direct = training.fit(tmp_path/"direct", *args)
    paired = training.fit(tmp_path/"paired", ds, "np_adjacent_matched", data[ds], rec, CPU, stream, SEED)
    assert _tape(resumed) == _tape(direct) == _tape(paired)
    assert all(direct[k] == resumed[k] for k in ("best", "best_sha256"))
    assert all(a["steps"] == b["steps"] for a, b in zip(resumed["history"], direct["history"]))
    for epoch, row in enumerate(resumed["history"], 1):
        train = data[ds]["train"]
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED+10000+epoch))
        ids = [train[i.item()]["dialogue_id"] for i in order]
        assert [s["batch"] for s in row["steps"]] == [mr.digest(ids[:16]), mr.digest(ids[16:])]
    bad = deepcopy(resumed["history"])
    bad[0]["dev"] = bad[-1]["dev"]
    with pytest.raises(ValueError, match="premature"):
        training._validate_history(rec, resumed["identity"], bad, 2, resumed["best"], resumed["last"])
    commit = json.loads((folder/"commit.json").read_bytes())
    commit["history_sha256"] = "0"*64
    (folder/"commit.json").write_text(json.dumps(commit), encoding="utf8")
    with pytest.raises(ValueError, match="history"):
        training.read_result(folder, rec, ds, mode, SEED)


def test_meld_original_epoch_selection_and_hashes(panel, tmp_path, monkeypatch):
    _, rec, data, stream = panel
    ds, mode = "meld", "np_adjacent_matched"
    args = ds, mode, data[ds], rec, CPU, stream, SEED
    folder = tmp_path/"resume"
    calls, original = [], study.train_epoch

    def checked(*args):
        calls.append((args[2], args[3], args[6]))
        return original(*args)

    monkeypatch.setattr(study, "train_epoch", checked)
    assert training.fit(folder, *args, pause=1) is None
    resumed = training.fit(folder, *args)
    assert calls == [(ds, "no_prototype", 1), (ds, "no_prototype", 2)]
    assert resumed == training.read_result(folder, rec, ds, mode, SEED)
    assert resumed["selected"] == max(resumed["history"], key=mr.selection)["epoch"]
    direct = training.fit(tmp_path/"direct", *args)
    assert all(direct[k] == resumed[k] for k in ("best", "last", "selected", "best_sha256"))
    for control in ("np_adjacent", "np_no_change"):
        paired = training.fit(tmp_path/control, ds, control, data[ds], rec, CPU, stream, SEED)
        assert _tape(resumed) == _tape(paired)
    (folder/"best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="committed run"):
        training.read_result(folder, rec, ds, mode, SEED)
    (folder/"slot0.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        training.fit(folder, *args)
