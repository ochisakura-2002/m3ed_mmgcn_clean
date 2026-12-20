"""Paired training, candidate-specific gates, and single-file publication."""
from copy import deepcopy
import math
from pathlib import Path

import pytest
import torch

from scripts.runtime.multidag_cl_parallel_study import bundle, meld_runtime
from scripts.runtime.multidag_cl_parallel_study.spec import ARMS, MELD_MODES, PLAN, SEED
from scripts.runtime.multidag_cl_role_history.bundle import COUNTERS


def _meld_fixture():
    splits, plan = meld_runtime.data_for(None, True)
    receipt = dict(meld=plan, synthetic=True, binding_sha256="a" * 64)

    def rows(key):
        return [[d["id"], j, who, y, [0.] * 7] for d in splits[key]
                for j, (who, y) in enumerate(zip(d["speakers"].tolist(), d["labels"].tolist()))]

    train, dev = rows("train"), rows("dev")
    history = []
    for epoch in (1, 2):
        steps = [dict(ids=[d["id"] for d in chunk], gradient_norm=0.5, loss=2.) for chunk, _, _ in
                 meld_runtime.batches(splits["train"], plan["batch_size"], torch.device("cpu"), epoch)]
        history.append(dict(epoch=epoch, steps=steps, fit=meld_runtime.score(train), dev=meld_runtime.score(dev)))
    endpoints = {name: dict(epoch=i, predictions=deepcopy(dev), metrics=meld_runtime.score(dev))
                 for i, name in enumerate(("selected", "last"), 1)}
    runs = {mode: dict(identity=dict(mode=mode, seed=SEED, binding=receipt["binding_sha256"], initial="b" * 64),
                       parameters=2135985, deployed=2134627, epochs=deepcopy(history), updates=4,
                       endpoints=deepcopy(endpoints)) for mode in MELD_MODES}
    return receipt, runs


def _payload():
    receipt, meld = _meld_fixture()
    hold = {"test_policy": "HOLD", **dict.fromkeys(COUNTERS, 0)}
    receipt.update(plan=PLAN, arms=ARMS, new=ARMS, seed=SEED, epochs=2, steps_per_epoch=2,
                   hold=hold, head="e" * 40)
    runs, ledgers, rows = {}, {}, []
    for arm in ARMS:
        p = dict(utterance_id="u", dialogue_id="d", speaker=0, position=0, true_label=0,
                 predicted_label=0, logits=[0.] * 6, probabilities=[1/6] * 6)
        metric = dict(loss=math.log(6), valid_target_count=1, accuracy=1., weighted_f1=1.,
                      macro_f1=1/6, uar=1/6)
        matrix = [[0] * 6 for _ in range(6)]
        matrix[0][0] = 1
        report = dict(metrics=metric, predictions=[p], confusion_matrix=matrix)
        steps = [dict(step=i, valid_targets=1) for i in range(1,5)]
        commits = [dict(epoch=i, step=i*2, last_sha256="f"*64) for i in (1,2)]
        history = [dict(epoch=i, dev=metric, fit=dict(metric, valid_target_count=2), steps=steps[2*i-2:2*i])
                   for i in (1,2)]
        runs[arm] = dict(hold, initialization={}, batch_pairing={}, history=history, Best=report, E30=report,
                         synthetic_only=True, parameter_count=2326402, deployment_parameter_count=2325238,
                         optimizer_steps=4, endpoint_epoch=2, best_epoch=1, checkpoints={"last_model.pt":"f"*64},
                         experiment=dict(routing=arm, binding=receipt["binding_sha256"], seed=SEED,
                                         protocol=PLAN["schema"]))
        ledgers[arm] = dict(trajectory=arm, recipe_sha256=receipt["binding_sha256"], seed=SEED, rows=steps,
                            commits=commits, intent=None, phase="EPOCH_COMMITTED")
        rows.extend(dict(p, arm=arm, endpoint=e, epoch=i, seed=SEED) for i,e in enumerate(("Best","E30"),1))
    return dict(receipt=receipt, runs=runs, ledgers=ledgers, rows=rows, meld=meld)


def test_combined_archive(tmp_path):
    payload = _payload()
    summary = bundle.collect(tmp_path, **payload)
    path = Path(summary["archive"])
    assert path.name == "parallel_study_2026.zip" and list(tmp_path.iterdir()) == [path]
    assert summary["updates"] == 20
    assert summary["iemocap"]["updates"] == 12 and summary["meld"]["updates"] == 8
    assert set(summary["meld"]["modes"]) == set(MELD_MODES)
    assert summary["decision"] == "SYNTHETIC_ONLY"
    assert summary == bundle.verify(path, summary["sha256"])
    with pytest.raises(ValueError):
        bundle.verify(path, "0" * 64)


@pytest.mark.parametrize("winner", ARMS[1:])
@pytest.mark.parametrize("fail", [(702, .72), (704, .70)])
def test_both_thresholds_per_iemocap_candidate(winner, fail):
    def stats(count, f1):
        return {"by_seed":{str(SEED):dict(correct=count, weighted_f1=f1, epoch=8)}}
    best = {arm:stats(*fail) for arm in ARMS[1:]}
    best["speaker"] = stats(697,.7069825506567467)
    best[winner] = stats(703, PLAN["minimum_weighted_f1"])
    result = bundle._candidates(best, False)["candidates"]
    assert result[winner]["delta_correct"] == 6
    assert result[winner]["delta_weighted_f1"] == pytest.approx(.005)
    assert result[winner]["decision"] == "ADVANCE_TO_CONFIRMATION"
    assert [k for k,v in result.items() if v["decision"]!="STOP"] == [winner]


@pytest.mark.parametrize("problem", ["binding", "initial", "plan", "missing", "epoch", "steps",
                                    "duplicate", "order", "selection", "scores", "labels", "id", "fit"])
def test_meld_rejects_changed_evidence(problem):
    receipt, runs = _meld_fixture()
    arm = runs["turn"]
    first = arm["epochs"][0]
    chosen = arm["endpoints"]["selected"]
    if problem in ("binding", "initial"):
        arm["identity"][problem] = "d" * 64
    elif problem == "plan":
        receipt["meld"]["population"]["train"] = "f" * 64
    elif problem == "missing":
        del runs["speaker"]
    elif problem == "epoch":
        first["epoch"] = 2
    elif problem == "steps":
        first["steps"].pop()
    elif problem == "duplicate":
        first["steps"][0]["ids"][1] = first["steps"][0]["ids"][0]
    elif problem == "order":
        for r in runs.values():
            r["epochs"][0]["steps"][0]["ids"].reverse()
    elif problem == "selection":
        chosen["epoch"] = 2
    elif problem == "scores":
        chosen["predictions"][0][-1][2] = 4.
    elif problem == "labels":
        chosen["predictions"][0][3] = (chosen["predictions"][0][3]+1) % 7
    elif problem == "id":
        chosen["predictions"][1][1] = 0
    elif problem == "fit":
        first["fit"]["correct"] += 1
    with pytest.raises(ValueError):
        bundle._meld(receipt, runs)


@pytest.mark.parametrize("plan", [dict(status="SKIPPED_NO_REGULAR_FILE"),
                                   dict(status="SKIPPED_DIGEST_MISMATCH", bytes=123)])
def test_skip_only_formal_explicit_empty(plan):
    receipt = dict(synthetic=False, meld=plan)
    assert bundle._meld(receipt, {}) == dict(plan, updates=0, modes={})
    with pytest.raises(ValueError):
        bundle._meld(receipt, {"speaker":{}})
    with pytest.raises(ValueError):
        bundle._meld(dict(receipt, synthetic=True), {})
    with pytest.raises(ValueError):
        bundle._meld(dict(receipt, meld={"status":"SKIPPED"}), {})
