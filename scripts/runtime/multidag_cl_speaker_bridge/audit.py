"""Side-by-side IEMOCAP ensemble audit. Two branches are never ranked as one model."""
from math import exp, fsum, isfinite
import re

import torch

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file


def _scores(ids, predictions):
    matrix = [[0] * 6 for _ in range(6)]
    require(len(ids) == len(predictions) > 0, "pair count mismatch")
    for (_, _, y), guess in zip(ids, predictions):
        require(type(guess) is int and 0 <= guess < 6, "invalid pair class")
        matrix[y][guess] += 1
    n = len(ids)
    correct = sum(matrix[i][i] for i in range(6))
    weighted = sum(sum(row) * 2 * row[i] / max(1, sum(row) + sum(r[i] for r in matrix))
                   for i, row in enumerate(matrix)) / n
    return dict(correct=correct, accuracy=correct / n, weighted_f1=weighted)


def _choose(left, right):
    def probabilities(z):
        require(len(z) == 6 and all(isfinite(v) for v in z), "invalid pair logits")
        unscaled = [exp(x - max(z)) for x in z]
        return [x / fsum(unscaled) for x in unscaled]

    scores = [a+b for a, b in zip(probabilities(left), probabilities(right))]
    return scores.index(max(scores))


def _save_epoch(epoch, best, value, tiny):
    return tiny or epoch in (8, 9, 10, 11) or value > best


def _window(epoch, tiny):
    return tiny or epoch in (8, 9, 10, 11)


def _weight_path(run, epoch):
    return inside(run / "paired_states" / f"epoch_{epoch:02d}.pt", run)


@torch.no_grad()
def record_pair(trial, directory, epoch):
    ids, predictions, scores = [], [], []
    model = trial.model.eval()
    with torch.random.fork_rng(devices=[trial.device] if trial.device.type == "cuda" else []):
        for batch in trial.loader("dev"):
            mask = batch["attention_mask"]
            left, right = model.raw_pair(**checked_input(batch, trial.device))
            for i, j in mask.nonzero().tolist():
                ids.append([batch["dialogue_ids"][i], j, int(batch["labels"][i, j])])
            for a, b in zip(left[mask.to(left.device)].cpu().tolist(), right[mask.to(right.device)].cpu().tolist()):
                predictions.append(_choose(a, b))
                if _window(epoch, trial.synthetic_only):
                    scores.append([a, b])
    result = dict(population=paired.digest(ids), decisions=predictions, metrics=_scores(ids, predictions))
    if scores:
        result["branches"] = scores
    best = max((e["pair"]["metrics"]["weighted_f1"] for e in trial.history[:-1]), default=-1)
    if _save_epoch(epoch, best, result["metrics"]["weighted_f1"], trial.synthetic_only):
        path = _weight_path(directory.parent, epoch)
        path.parent.mkdir(parents=True, exist_ok=True)
        result["weights_sha256"] = paired._save(path, model.state_dict())
    trial.history[-1]["pair"] = result
    score = result["metrics"]
    print(f"[PAIR ONLY/{trial.trajectory}] Epoch {epoch:02d} | Dev ACC {score['accuracy']:.2%} | "
          f"Dev weighted F1 {score['weighted_f1']:.2%}", flush=True)


def verify_weights(run, history):
    for row in history:
        sha = row["pair"].get("weights_sha256")
        if sha:
            path = _weight_path(run, row["epoch"])
            require(path.is_file() and not path.is_symlink() and sha256_file(path) == sha,
                    "missing or damaged independent pair snapshot")


def paired_scores(run, tiny):
    ids = [[x["dialogue_id"], x["position"], x["true_label"]] for x in run["Best"]["predictions"]]
    population = paired.digest(ids)
    best, selected, scores = -1, 0, []
    for row in run["history"]:
        epoch, record = row["epoch"], row["pair"]
        metrics = _scores(ids, record["decisions"])
        require(record["population"] == population and metrics == record["metrics"], "pair evidence mismatch")
        value = metrics["weighted_f1"]
        if _save_epoch(epoch, best, value, tiny):
            require(re.fullmatch("[0-9a-f]{64}", record.get("weights_sha256", "")), "missing pair weights")
        else:
            require("weights_sha256" not in record, "unexpected pair snapshot")
        if _window(epoch, tiny):
            require([_choose(a,b) for a,b in record["branches"]] == record["decisions"],
                    "pair not equal probabilities")
        else:
            require("branches" not in record, "unexpected pair window")
        if value > best:
            best, selected = value, epoch
        scores.append(metrics)
    return dict(epochs=scores, best_epoch=selected, deployment_parameters=4670956,
                source="two_independent_graphs", ranking="excluded")
