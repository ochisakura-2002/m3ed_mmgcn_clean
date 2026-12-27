"""CPU-only R30 checks. The synthetic panel uses no historical datasets or checkpoints."""

from copy import deepcopy

import pytest
import torch

from scripts.runtime.multidag_cl_meld_tuning import training
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_seed_study import engine, evidence, models, training as study
from scripts.runtime.multidag_cl_seed_study.spec import PLAN

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    state = checkpoint.rng(CPU)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root = tmp_path_factory.mktemp("synthetic_inputs")
        rec, data, opts, _, _ = evidence.inputs_for(True, root, False, seeds=(42, 2026))
        base = dict(lr=.0005, tail=.00005, dropout=.4, decay_after=8, weight_decay=0.)
        rec["r30"] = {"arms": {"baseline": base,
                              "trial": dict(base, lr=.0003, tail=.0001, decay_after=1,
                                            dropout=.3, weight_decay=.01)}}
        rec.pop("binding_sha256")
        rec["binding_sha256"] = mr.digest(rec)
        streams = {s: study.initial_stream(data, opts, s) for s in rec["seed_list"]}
        yield rec, data["meld"], streams
    finally:
        checkpoint.restore(state, CPU)
        torch.set_num_threads(threads)


def _same_epochs(a, b):
    assert len(a) == len(b)
    for left, right in zip(a, b):
        for key in ("steps", "fit", "dev", "predicted", "epoch", "lr"):
            assert left[key] == right[key]


def test_equal_r19_shared_fit(panel, tmp_path):
    rec, data, streams = panel
    stream = streams[2026]
    previous = engine.fit(tmp_path / "r19", "meld", "shared", data, rec, CPU, stream, 2026, None)
    new = training.fit(tmp_path / "r30", "baseline", 2026, data, rec, CPU, stream)
    _same_epochs(previous["history"], new["history"])
    for key in ("selected", "best", "last", "best_sha256"):
        assert previous[key] == new[key]
    assert new == training.read_result(tmp_path / "r30", rec, "baseline", 2026)


def test_original_learning_rate_boundary(panel):
    rec, data, _ = panel
    old = models.build("shared", True, 42)
    new = training.build(rec, "baseline", 42)
    optimizers = [torch.optim.AdamW(net.parameters(), lr=PLAN["lr"], weight_decay=0.,
                                    eps=PLAN["eps"], foreach=False) for net in (old, new)]
    # Synthetic epochs stand in for E8 and E9 without running a full training trajectory.
    rec = dict(rec, meld=dict(rec["meld"], epochs=9))
    for epoch in (8, 9):
        row, scores = study.train_epoch(old, optimizers[0], "meld", "shared", data, rec, epoch, CPU, 42)
        new_row, new_scores = training._epoch(new, optimizers[1], data, rec, epoch, CPU, 42,
                                              rec["r30"]["arms"]["baseline"])
        _same_epochs([row], [new_row])
        assert scores == new_scores


def test_paired_trial_and_epoch_recovery(panel, tmp_path):
    rec, data, streams = panel
    stream = streams[42]
    a, b = (training.build(rec, name, 42) for name in ("baseline", "trial"))
    assert mr.initial_hash(a) == mr.initial_hash(b)
    assert a.classifier[4].p == .4 and b.classifier[4].p == .3
    args = "trial", 42, data, rec, CPU, stream
    folder = tmp_path / "resumed"
    assert training.fit(folder, *args, pause=1) is None
    with pytest.raises(ValueError, match="mismatch"):
        training.fit(folder, "baseline", 42, data, rec, CPU, stream)
    resumed = training.fit(folder, *args)
    direct = training.fit(tmp_path / "direct", *args)
    _same_epochs(resumed["history"], direct["history"])
    assert resumed["selected"] == max(resumed["history"], key=mr.selection)["epoch"]
    assert [r["lr"] for r in resumed["history"]] == [.0003, .0001]
    for key in ("best", "last", "selected", "best_sha256"):
        assert resumed[key] == direct[key]
    group = mr._committed(folder, resumed["identity"])["optimizer"]["param_groups"][0]
    assert group["weight_decay"] == .01 and group["lr"] == .0001
    assert training.fit(folder, *args) == resumed
    reference = torch.optim.AdamW(a.parameters(), lr=.0005, weight_decay=0., eps=1e-6, foreach=False)
    row, _ = study.train_epoch(a, reference, "meld", "shared", data, rec, 1, CPU, 42)
    left, right = resumed["history"][0]["steps"], row["steps"]
    assert left[0]["loss"] != right[0]["loss"]
    for key in ("batch", "targets", "rng_in", "rng_out"):
        assert [s[key] for s in left] == [s[key] for s in right]
    with (folder / "best.pt").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="differs from committed"):
        training.read_result(folder, rec, "trial", 42)


def test_scope_and_identity_guards(panel, tmp_path):
    rec, data, streams = panel
    with pytest.raises(ValueError, match="invalid MELD splits"):
        training.fit(tmp_path / "bad", "baseline", 42, dict(data, other=[]), rec, CPU, streams[42])
    with pytest.raises(ValueError, match="unregistered"):
        training.build(rec, "shared", 42)
    with pytest.raises(ValueError, match="unregistered"):
        training.build(rec, "baseline", 100)
    changed = deepcopy(rec)
    changed["r30"]["arms"]["baseline"]["lr"] *= 2
    with pytest.raises(ValueError, match="receipt changed"):
        training.build(changed, "baseline", 42)
    changed.pop("binding_sha256")
    changed["binding_sha256"] = mr.digest(changed)
    with pytest.raises(ValueError, match="baseline drift"):
        training.build(changed, "baseline", 42)
