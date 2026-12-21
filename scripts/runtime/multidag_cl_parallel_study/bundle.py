"""One bounded evidence archive. Only the two IEMOCAP proposals have screening gates."""
import math
import re

import torch

from scripts.runtime.multidag_cl_role_history.bundle import (
    _check, _same, paired_analysis, publish_archive, verify_archive,
)
from scripts.runtime.multidag_cl_speaker_reference.spec import BASELINE_SHA256
from .meld_data import LABELS, MELD_SHA256
from .meld_runtime import data_for, digest, score, selection
from .spec import ARMS, BATCH_SIZE, MELD_EPOCHS, MELD_META, MELD_MODES, PLAN, SEED


def _candidates(best, tiny, *, arms=ARMS, plan=PLAN):
    base = best["speaker"]["by_seed"][str(SEED)]
    candidates = {}
    for name in arms[1:]:
        row = best[name]["by_seed"][str(SEED)]
        passed = (row["correct"] >= plan["minimum_correct"]
                  and row["weighted_f1"] >= plan["minimum_weighted_f1"])
        candidates[name] = dict(
            epoch=row["epoch"], correct=row["correct"], weighted_f1=row["weighted_f1"],
            delta_correct=row["correct"] - base["correct"],
            delta_weighted_f1=row["weighted_f1"] - base["weighted_f1"],
            decision="SYNTHETIC_ONLY" if tiny else "ADVANCE_TO_CONFIRMATION" if passed else "STOP")
    return dict(speaker_correct=base["correct"], speaker_weighted_f1=base["weighted_f1"],
                candidates=candidates)


def _iemocap(receipt, runs, ledgers, rows, *, arms=ARMS, plan=PLAN, archived=(), sizes=None):
    tiny = receipt["synthetic"]
    trained = arms if tiny else [arm for arm in plan["train"] if arm not in archived]
    _check(_same(receipt["plan"], plan) and receipt["new"] == trained
           and set(runs) == set(ledgers) == set(trained)
           and (receipt["epochs"], receipt["steps_per_epoch"]) == ((2, 2) if tiny else (30, 7)),
           "invalid IEMOCAP plan or training budget")
    if not tiny:
        git = receipt["git_identity"]
        _check(receipt["reference_sha256"] == BASELINE_SHA256
               and git["commit"] == receipt["head"] and git["candidate_verified"] is True
               and set(git["blobs"]) == set(receipt["sources"])
               and receipt["counts"] == {"train": [100, 4830], "dev": [20, 980]},
               "incorrect archived reference, population or source")
    for mode, run in runs.items():
        expected_sizes = (2326402, 2325238) if sizes is None else sizes(mode)
        _check(run["experiment"]["protocol"] == plan["schema"]
               and (run["parameter_count"], run["deployment_parameter_count"]) == expected_sizes,
               "IEMOCAP experiment or parameter count mismatch")
    analysis = paired_analysis(receipt, runs, ledgers, rows, arms=arms, archived=archived)
    # The older helper's summary covers only arms[1]. Replace it in full.
    result = _candidates(analysis["endpoints"]["Best"]["arms"], tiny, arms=arms, plan=plan)
    result["updates"] = analysis.pop("summary")["updates"]
    return analysis, result


def _meld_plan(tiny):
    if tiny:
        return data_for(None, True)[1]
    return dict(status="READY", sha256=MELD_SHA256, counts={"train": [1038, 9989], "dev": [114, 1109]},
                labels=list(LABELS), modes=list(MELD_MODES), epochs=MELD_EPOCHS,
                batch_size=BATCH_SIZE, population=MELD_META,
                zero_rows={"train": {"text": 0, "audio": 1, "visual": 3407},
                           "dev": {"text": 0, "audio": 0, "visual": 95}})


def _curve(metric, count):
    matrix = metric["confusion_matrix"]
    _check(len(matrix) == 7 and all(len(r) == 7 and all(type(v) is int and v >= 0 for v in r)
                                     for r in matrix), "invalid MELD confusion matrix")
    support = list(map(sum, matrix))
    correct = sum(r[i] for i, r in enumerate(matrix))
    f1 = [2 * r[i] / max(1, support[i] + sum(row[i] for row in matrix)) for i, r in enumerate(matrix)]
    expected = dict(confusion_matrix=matrix, correct=correct, accuracy=correct / count,
                    weighted_f1=sum(v * n for v, n in zip(f1, support)) / count,
                    macro_f1=sum(f1) / 7, loss=metric["loss"])
    _check(sum(support) == count and _same(metric, expected)
           and math.isfinite(metric["loss"]) and metric["loss"] >= 0, "invalid MELD epoch metrics")
    return support


def _schedule(tiny, plan):
    # Reconstruct the epoch permutations instead of just comparing the two reported orders.
    ids = list(range(5)) if tiny else [i for i in range(1039) if i != 60]
    size = plan["batch_size"]
    schedule = []
    for epoch in range(1, plan["epochs"] + 1):
        g = torch.Generator().manual_seed(SEED + 10000 + epoch)
        ordered = [ids[i] for i in torch.randperm(len(ids), generator=g).tolist()]
        schedule.append([ordered[i:i + size] for i in range(0, len(ids), size)])
    return schedule


def _meld(receipt, runs):
    tiny, plan = receipt["synthetic"], receipt["meld"]
    if plan["status"] != "READY":
        missing = plan == {"status": "SKIPPED_NO_REGULAR_FILE"}
        mismatch = (set(plan) == {"status", "bytes"} and plan["status"] == "SKIPPED_DIGEST_MISMATCH"
                    and type(plan["bytes"]) is int and plan["bytes"] >= 0)
        _check(not tiny and (missing or mismatch) and runs == {}, "invalid MELD skip")
        return dict(plan, updates=0, modes={})
    _check(_same(plan, _meld_plan(tiny)) and set(runs) == set(MELD_MODES), "MELD plan or modes differ")
    return check_meld_runs(receipt, runs, MELD_MODES)


def check_meld_runs(receipt, runs, modes_to_check, *, archived_binding=None, sizes=None, initials=None):
    """Recompute scores and the full paired schedule, including reused controls."""
    tiny, plan = receipt["synthetic"], receipt["meld"]
    _check(set(runs) == set(modes_to_check), "MELD run set differs")
    bindings = (archived_binding if isinstance(archived_binding, dict) else
                {"speaker": archived_binding} if archived_binding else {})
    initial = runs["speaker"]["identity"]["initial"]
    _check(re.fullmatch("[0-9a-f]{64}", initial), "invalid MELD initial parameter digest")
    schedule = _schedule(tiny, plan)
    updates = sum(map(len, schedule))
    modes, supports = {}, {}
    for mode in modes_to_check:
        run = runs[mode]
        binding = bindings.get(mode, receipt["binding_sha256"])
        expected_sizes = (2135985, 2134627) if sizes is None else sizes(mode, meld=True)
        expected = dict(seed=SEED, binding=binding, initial=initial if initials is None else initials[mode], mode=mode)
        history, reports = run["epochs"], run["endpoints"]
        _check(_same(run["identity"], expected) and (run["parameters"], run["deployed"]) == expected_sizes
               and len(history) == len(schedule) and run["updates"] == updates
               and set(reports) == {"selected", "last"}, "invalid MELD identity, budget or endpoints")
        for i, (row, batches) in enumerate(zip(history, schedule), 1):
            _check(row["epoch"] == i and _same([s["ids"] for s in row["steps"]], batches),
                   "MELD epoch order or batch IDs differ")
            _check(all(math.isfinite(s[k]) and s[k] >= 0 for s in row["steps"]
                       for k in ("loss", "gradient_norm")), "invalid MELD update")
            for field, split in (("fit", "train"), ("dev", "dev")):
                support = _curve(row[field], plan["counts"][split][1])
                _check(supports.setdefault(split, support) == support, "MELD class supports differ")
        best = max(history, key=selection)
        metrics = {}
        for name, row in (("selected", best), ("last", history[-1])):
            report = reports[name]
            predictions = report["predictions"]
            keys = [p[:4] for p in predictions]
            _check(len(keys) == len({(d, j) for d, j, _, _ in keys}) == plan["counts"]["dev"][1]
                   and digest(keys) == plan["population"]["dev"], "MELD validation identities differ")
            result = score(predictions)
            _check(report["epoch"] == row["epoch"] and _same(result, row["dev"])
                   and _same(result, report["metrics"]), "MELD selection or recomputed scores differ")
            metrics[name] = dict(epoch=row["epoch"], **{k: result[k] for k in (
                "correct", "accuracy", "weighted_f1", "macro_f1", "loss")})
        if best["epoch"] == len(history):
            _check(reports["selected"] == reports["last"], "same MELD checkpoint differs")
        modes[mode] = metrics
    return dict(status="READY", updates=updates * len(modes), modes=modes)


def _compute(receipt, runs, ledgers, rows):
    try:
        _check(set(runs) == {"iemocap", "meld"}, "invalid parallel study sections")
        analysis, iemocap = _iemocap(receipt, runs["iemocap"], ledgers, rows)
        meld = _meld(receipt, runs["meld"])
        analysis["summary"] = dict(
            updates=iemocap["updates"] + meld["updates"], iemocap=iemocap, meld=meld,
            test_policy="HOLD", decision="SYNTHETIC_ONLY" if receipt["synthetic"] else "PER_CANDIDATE")
        return analysis
    except (KeyError, IndexError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed parallel study evidence") from exc


def verify(path, sha256):
    return verify_archive(path, sha256, compute=_compute)


def collect(directory, *, receipt, runs, ledgers, rows, meld):
    return publish_archive(directory, "parallel_study_2026.zip", receipt=receipt,
                           runs={"iemocap": runs, "meld": meld}, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)
