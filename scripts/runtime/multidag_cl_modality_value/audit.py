"""Paired Dev-only diagnostic at the already selected checkpoint. No optimizer reads it."""
from math import isfinite, log, tanh, exp

import torch

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from .model import meld_model
from .spec import SEED, VALUE_ARMS


def _records(ids, parts, mask):
    support, scores, logits = (parts[k][mask].cpu().tolist() for k in ("support", "scores", "reference"))
    keys = [(ids[b], t) for b, t in mask.nonzero().cpu().tolist()]
    return [[d, t, ok, pred, ref] for (d, t), ok, pred, ref in zip(keys, support, scores, logits)]


@torch.no_grad()
def iemocap(trial):
    records = []
    trial.model.eval()
    with torch.random.fork_rng(devices=[trial.device] if trial.device.type == "cuda" else []):
        for batch in trial.loader("dev"):
            out = trial.model(**checked_input(batch, trial.device), collect_mechanism=True)
            records.extend(_records(batch["dialogue_ids"], out.interactions, out.mask))
    return records


@torch.no_grad()
def meld(ck, mode, data, plan, tiny):
    device = torch.device("cpu" if tiny else "cuda:0")
    model = meld_model(mode, seed=SEED).to(device).eval()
    model.load_state_dict(ck["best_model"], strict=True)
    records = []
    for chunk, args, _ in paired.batches(data["dev"], plan["batch_size"], device):
        out = model(**args, return_current=True)
        records.extend(_records([row["id"] for row in chunk], out, args["mask"]))
    return records


def _logp(z, y, classes):
    require(len(z) == classes and all(isfinite(x) for x in z), "invalid reference logits")
    peak = max(z)
    return z[y] - peak - log(sum(exp(x - peak) for x in z))


def summary(dataset, run, mode):
    if mode not in VALUE_ARMS:
        require("value_dev" not in run, "unexpected diagnostic for control")
        return None
    if dataset == "iemocap":
        truth = {(x["dialogue_id"], x["position"]): x["true_label"] for x in run["Best"]["predictions"]}
        classes = 6
    else:
        truth = {(x[0], x[1]): x[3] for x in run["endpoints"]["selected"]["predictions"]}
        classes = 7
    output = {"audio": [], "visual": []}
    for d, t, support, scores, logits in run["value_dev"]:
        label = truth.pop((d, t))
        require(len(support) == len(scores) == 2 and len(logits) == 3, "invalid omission views")
        logp = [_logp(z, label, classes) for z in logits]
        for m, items in enumerate(output.values()):
            s = scores[m]
            require(type(support[m]) is bool and isfinite(s) and abs(s) <= 1
                    and (support[m] or s == 0), "invalid source value")
            if support[m]:
                items.append((s, tanh(logp[0] - logp[m + 1])))
    require(not truth, "missing Dev source diagnostic")
    # Sort only by predicted utility. Break ties by original order, never by label.
    result = {}
    for m, items in output.items():
        n = len(items)
        stats = {"available": n}
        if n:
            items.sort(key=lambda x: x[0])
            k = max(n // 4, 1)
            stats.update(mse=sum((x - y)**2 for x, y in items) / n, zero_mse=sum(y*y for x, y in items) / n,
                         mean_scale=1 + 0.5 * sum(x for x, _ in items) / n,
                         low_quartile=sum(y for _, y in items[:k]) / k,
                         high_quartile=sum(y for _, y in items[-k:]) / k)
        result[m] = stats
    return result


def verify_support(receipt, groups, diagnostics):
    """Both supervised arms see the same pairs. Count against the bound populations."""
    for ds, group in groups.items():
        if not group:
            continue
        meta = receipt if ds == "iemocap" else receipt["meld"]
        zeros = meta.get("zero_rows", {}) if ds == "meld" else {}
        channels = ("audio", "visual")

        def expected(split):
            return [meta["counts"][split][1] - zeros.get(split, {}).get(m, 0) for m in channels]

        previous = None
        for mode in VALUE_ARMS:
            run = group[mode]
            dev = diagnostics[ds][mode]
            require([dev[m]["available"] for m in channels] == expected("dev"),
                    "omission evidence differs from Dev availability")
            history = run["history" if ds == "iemocap" else "epochs"]
            steps = []
            for epoch in history:
                counts = [row["calibration"]["pairs"] for row in epoch["steps"]]
                require([sum(x) for x in zip(*counts)] == expected("train"),
                        "supervised pairs differ from Train availability")
                steps.extend(counts)
            current = (steps, {(d, t): ok for d, t, ok, _, _ in run["value_dev"]})
            require(previous is None or previous == current, "paired source availability changed")
            previous = current
