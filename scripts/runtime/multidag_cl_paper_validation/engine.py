"""One resumable training trajectory per (dataset, arm); no writes to the sealed model."""
from copy import deepcopy
import gc
import json
import random
from statistics import median
from time import perf_counter

import numpy as np
import torch

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_role_history.runtime import Routing, epoch_line
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from .spec import PLAN, SEED
from .training import batches, build, evaluate, metrics, train_epoch


def rng(device):
    name, words, pos, gauss, cached = np.random.get_state()
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                numpy=(name, words.tolist(), pos, gauss, cached), python=random.getstate())


def restore(state, device):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    name, words, pos, gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(words, dtype="uint32"), pos, gauss, cached))
    random.setstate(state["python"])


def initial_stream(data, opts):
    trial = Routing(data, "speaker", **opts)
    return rng(trial.device)


def identity(rec, ds, mode):
    return dict(dataset=ds, mode=mode, binding=rec["binding_sha256"], initial=rec[ds]["initial"][mode], seed=SEED)


def best_state(model):
    return {k: v.detach().cpu().clone() if torch.is_tensor(v) else deepcopy(v)
            for k, v in model.state_dict().items()}


def progress(folder, ds, mode, epoch, history, rec, selected):
    line = epoch_line(ds + "/" + mode, history[-1], rec[ds]["epochs"])
    peak = history[-1]["reserved_bytes"] / 2**30
    best = history[selected-1]["dev"]["weighted_f1"]
    line += f" | Best E{selected:02d} {100*best:.2f}% | VRAM {peak:.2f} GiB"
    print(line, flush=True)
    alerts = []
    n = PLAN["monitor"]["epochs"]
    def dropped(row):
        return 100 * (best - row["dev"]["weighted_f1"]) >= PLAN["monitor"]["dev_f1_drop_points"]

    if len(history) > n and all(map(dropped, history[-n:])) and not dropped(history[-n-1]):
        alerts.append("SUSTAINED_DEV_DROP")
    if not rec["synthetic"] and selected == epoch and mode != "shared":
        ref = rec["parent_manifest"][ds]["best"]["shared"]["weighted_f1"]
        if best >= ref and all(x["dev"]["weighted_f1"] < ref for x in history[:-1]):
            alerts.append("CONTROL_MATCHES_OR_BEATS_FROZEN")
    if epoch == rec[ds]["epochs"] and not rec["synthetic"]:
        selected_dev = history[selected-1]["dev"]
        ref = rec["parent_manifest"][ds]["best"]["shared"]
        if mode == "shared" and (selected != ref["epoch"] or
                                 abs(selected_dev["weighted_f1"] - ref["weighted_f1"]) > 1e-9):
            alerts.append("SHARED_RETRAIN_DIFFERS_FROM_FROZEN")
    with inside(folder / "epochs.log", folder).open("a", encoding="utf8") as f:
        print(line, file=f)
        if alerts:
            message = f"[REVIEW] {ds}/{mode} E{epoch}: " + ", ".join(alerts)
            print(message, flush=True)
            print(message, file=f)
    return alerts


@torch.no_grad()
def profile(model, ds, data, rec, device):
    """Measure whole development batches already on the device, including model-side checks."""
    model.eval()
    warm, repeats = (1, 2) if rec["synthetic"] else (3, 10)
    elapsed = []
    total = 0
    for _, args, labels in batches(ds, data, rec, device, "dev"):
        total += int(labels.ge(0).sum())
        for i in range(warm + repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            model(**args)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= warm:
                elapsed.append(1000 * (perf_counter()-start))
    return dict(ms_per_utterance=sum(elapsed)/repeats/total, median_batch_ms=median(elapsed),
                batch_ms=elapsed, warmup_per_batch=warm, repeats=repeats,
                parameters=sum(p.numel() for p in model.parameters()))


def commit(folder, key, ck):
    epoch = len(ck["history"])
    target = inside(folder / ("slot%d.pt" % (epoch % 2)), folder)
    sha = mr._save(target, ck)
    durable_json(inside(folder / "commit.json", folder),
                 dict(identity=key, epoch=epoch, checkpoint_sha256=sha, history_sha256=mr.digest(ck["history"])))


def validate(result, rec, ds, mode):
    info = rec[ds]
    hist = result["history"]
    require(result["identity"] == identity(rec, ds, mode) and len(hist) == info["epochs"]
            and result["selected"] == max(hist, key=mr.selection)["epoch"], "incomplete or mismatched run")
    targets = [r[3] for r in info["dev_keys"]]
    classes = PLAN[ds]["classes"]
    for j, row in enumerate(hist, 1):
        pred = row["predicted"]
        require(row["epoch"] == j and len(row["steps"]) == info["steps"] and len(pred) == len(targets)
                and row["lr"] == (PLAN["lr"] if j <= 8 else PLAN["lr_after_epoch8"])
                and row["fit"]["n"] == info["counts"]["train"][1], "invalid epoch summary")
        conf = np.zeros((classes, classes), dtype=np.int64)
        for y, p in zip(targets, pred):
            require(type(p) is int and 0 <= p < classes, "bad prediction")
            conf[y, p] += 1
        require(conf.tolist() == row["dev"]["confusion"] and int(np.trace(conf)) == row["dev"]["correct"],
                "development confusion changed")
    for ep, name in ((result["selected"], "best"), (len(hist), "last")):
        require(metrics(targets, result[name], classes) == hist[ep-1]["dev"], "endpoint score mismatch")
    return result


def read_result(folder, rec, ds, mode):
    key = identity(rec, ds, mode)
    ck = mr._committed(folder, key)
    require(ck is not None and len(ck["history"]) == rec[ds]["epochs"], "missing committed checkpoint")
    best_path = inside(folder / "best.pt", folder)
    result = json.loads(inside(folder / "result.json", folder).read_bytes())
    require(ck["history"] == result["history"] and result["selected"] == ck["best_epoch"]
            and result["best"] == ck["best_scores"] and result["last"] == ck["last_scores"]
            and result["best_sha256"] == mr.sha256_file(best_path), "result differs from committed run")
    return validate(result, rec, ds, mode)


def fit(folder, ds, mode, data, rec, device, stream, *, pause=None):
    folder.mkdir(parents=True, exist_ok=True)
    tiny = rec["synthetic"]
    require(not pause or tiny, "synthetic interruption only")
    if inside(folder / "result.json", folder).exists():
        return read_result(folder, rec, ds, mode)
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    key = identity(rec, ds, mode)
    seed_everything(device, SEED)
    model = build(mode, ds == "meld")
    require(mr.initial_hash(model) == key["initial"], "unpaired model")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["lr"], weight_decay=0, eps=1e-6, foreach=False)
    restore(stream, device)
    history, selected, best, warnings = [], 0, None, {}
    ck = mr._committed(folder, key)
    if ck:
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        history, selected, warnings = ck["history"], ck["best_epoch"], ck["warnings"]
        best, chosen, scores = ck["best_model"], ck["best_scores"], ck["last_scores"]
        restore(ck["rng"], device)
        del ck
    check_bound_sources(rec)
    for epoch in range(len(history)+1, rec[ds]["epochs"]+1):
        row, scores = train_epoch(model, optimizer, ds, mode, data, rec, epoch, device)
        history.append(row)
        if not selected or mr.selection(row) > mr.selection(history[selected-1]):
            selected, best, chosen = epoch, best_state(model), scores
        alerts = progress(folder, ds, mode, epoch, history, rec, selected)
        if alerts:
            warnings[str(epoch)] = alerts
        ck = dict(identity=key, history=history, optimizer=optimizer.state_dict(), model=model.state_dict(),
                  best_epoch=selected, best_model=best, best_scores=chosen, last_scores=scores, warnings=warnings,
                  rng=rng(device))
        commit(folder, key, ck)
        del ck
        if pause == epoch:
            return None
    check_bound_sources(rec)
    best_path = inside(folder / "best.pt", folder)
    sha = mr._save(best_path, best)
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    deploy = model.deployment() if hasattr(model, "deployment") else model
    deploy = deploy.to(device).eval()
    _, replay = evaluate(deploy, ds, data, rec, device)
    require(replay == chosen, f"{ds}/{mode} selected checkpoint predictions differ")
    perf = profile(deploy, ds, data, rec, device)
    result = dict(identity=key, history=history, selected=selected, best=chosen, last=scores,
                  best_sha256=sha, warnings=warnings, profile=perf)
    validate(result, rec, ds, mode)
    durable_json(folder / "result.json", result)
    return result
