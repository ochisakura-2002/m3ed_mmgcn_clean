"""Epoch-safe commits for new fits only. The previous validation directory is read-only."""
import gc
import json

import numpy as np
import torch

from scripts.runtime.multidag_cl_paper_validation.engine import best_state, commit, profile, restore, rng
from scripts.runtime.multidag_cl_paper_validation.training import evaluate, metrics
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_role_history.runtime import epoch_line
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from .models import build
from .spec import PLAN
from .training import train_epoch


def identity(rec, ds, mode, seed):
    return dict(dataset=ds, mode=mode, binding=rec["binding_sha256"],
                initial=rec[ds]["initial"][str(seed)][mode], seed=seed)


def progress(folder, ds, mode, epoch, history, rec, selected, seed, ref):
    line = epoch_line(f"{seed}/{ds}/{mode}", history[-1], rec[ds]["epochs"])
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
    if ref is not None and selected == epoch and best >= ref:
        if all(x["dev"]["weighted_f1"] < ref for x in history[:-1]):
            alerts.append("CONTROL_MATCHES_OR_BEATS_SAME_SEED_SHARED")
    with inside(folder / "epochs.log", folder).open("a", encoding="utf8") as f:
        print(line, file=f)
        if alerts:
            message = f"[REVIEW] {seed}/{ds}/{mode} E{epoch}: " + ", ".join(alerts)
            print(message, flush=True)
            print(message, file=f)
    return alerts


def validate(result, rec, ds, mode, seed):
    info = rec[ds]
    hist = result["history"]
    require(result["identity"] == identity(rec, ds, mode, seed) and len(hist) == info["epochs"]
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


def read_result(folder, rec, ds, mode, seed):
    key = identity(rec, ds, mode, seed)
    ck = mr._committed(folder, key)
    require(ck is not None and len(ck["history"]) == rec[ds]["epochs"], "missing committed checkpoint")
    best_path = inside(folder / "best.pt", folder)
    result = json.loads(inside(folder / "result.json", folder).read_bytes())
    require(ck["history"] == result["history"] and result["selected"] == ck["best_epoch"]
            and result["best"] == ck["best_scores"] and result["last"] == ck["last_scores"]
            and result["best_sha256"] == mr.sha256_file(best_path), "result differs from committed run")
    return validate(result, rec, ds, mode, seed)


def fit(folder, ds, mode, data, rec, device, stream, seed, ref, *, pause=None):
    folder.mkdir(parents=True, exist_ok=True)
    tiny = rec["synthetic"]
    require(not pause or tiny, "synthetic interruption only")
    if inside(folder / "result.json", folder).exists():
        return read_result(folder, rec, ds, mode, seed)
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    key = identity(rec, ds, mode, seed)
    seed_everything(device, seed)
    model = build(mode, ds == "meld", seed)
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
        row, scores = train_epoch(model, optimizer, ds, mode, data, rec, epoch, device, seed)
        history.append(row)
        if not selected or mr.selection(row) > mr.selection(history[selected-1]):
            selected, best, chosen = epoch, best_state(model), scores
        alerts = progress(folder, ds, mode, epoch, history, rec, selected, seed, ref)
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
    validate(result, rec, ds, mode, seed)
    durable_json(folder / "result.json", result)
    return result
