"""MELD-only RoBERTa training. Checkpoints stay on the machine that trains them."""
import gc
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from scripts.runtime.multidag_cl_paper_validation.training import metrics
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import text


def save(path, payload):
    require(not path.is_symlink(), "unexpected R35 checkpoint alias")
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        part = Path(tmp.name)
        try:
            torch.save(payload, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            part.unlink(missing_ok=True)
            raise
    try:
        digest = sha256_file(part)
        os.replace(part, path)
        return digest
    finally:
        part.unlink(missing_ok=True)


def endpoint(scores, labels):
    scores = torch.as_tensor(scores, dtype=torch.float64)
    values = metrics(labels, scores, 7)
    return dict(correct=values["correct"], n=values["n"], dev_ce=values["loss"],
                weighted_f1_pct=100*values["weighted_f1"], accuracy_pct=100*values["correct"]/values["n"],
                macro_f1_pct=100*values["macro_f1"], uar_pct=100*sum(values["recall"])/7)


def select(rows):
    return max(rows, key=lambda r: (r["weighted_f1_pct"], -r["dev_ce"], -r["epoch"]))["epoch"]


def validate(item, identity, labels, cfg, complete):
    rows = item["history"]
    require(item["identity"] == identity and 0 < len(rows) <= cfg["epochs"]
            and (not complete or len(rows) == cfg["epochs"]), "R35 run identity or budget changed")
    for j, row in enumerate(rows, 1):
        require(row["epoch"] == j and row["steps"] == cfg["updates_per_epoch"]
                and all(math.isfinite(v) for v in row.values()) and row["n"] == len(labels)
                and 0 <= row["correct"] <= len(labels), "invalid R35 history")
    require(item["selected"] == select(rows), "R35 selection changed")
    for name, epoch in (("best", item["selected"]), ("last", len(rows))):
        actual = endpoint(item[name], labels)
        require(all(math.isclose(v, rows[epoch-1][k], abs_tol=1e-12) for k,v in actual.items()),
                "R35 endpoint mismatch")


def read(folder, identity, labels, cfg):
    record = json.loads(inside(folder/"result.json", folder).read_bytes())
    validate(record, identity, labels, cfg, True)
    require(sha256_file(inside(folder/"best.pt", folder)) == record["best_sha256"], "R35 selected weight changed")
    return record


def fit(folder, slots, identity, cfg, root, data, device, *, pause=None):
    """Only the active job owns rolling slots. Each job retains a separate validated best.pt."""
    mode, seed = identity["mode"], identity["seed"]
    require(mode in text.MODES and seed in cfg["seeds"] and (pause is None or identity["synthetic"]),
            "unexpected R35 job")
    tr, dv, yt, yd, _ = data
    folder.mkdir(parents=True, exist_ok=True)
    slots.mkdir(parents=True, exist_ok=True)
    path = inside(folder/"result.json", folder)
    if path.exists():
        return read(folder, identity, yd, cfg)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    tok, model, opt = text.build(root/"roberta", seed, device)
    batches = [text.encode(tok, rows, mode) for rows in (tr, dv)]
    nparams = sum(p.numel() for p in model.parameters())
    require(identity["synthetic"] or nparams == 124651015, "text model size changed")
    marker = inside(folder/"committed.json", folder)
    item = dict(identity=identity, history=[], parameters=nparams)
    if marker.exists():
        log = json.loads(marker.read_bytes())
        e = log["epoch"]
        require(log["identity"] == identity and type(e) is int and 1 <= e <= cfg["epochs"],
                "invalid R35 continuation")
        slot = inside(slots/f"slot{e%2}.pt", slots)
        require(sha256_file(slot) == log["sha256"], "R35 continuation digest mismatch")
        ck = torch.load(slot, map_location="cpu", weights_only=True)
        item = ck["item"]
        validate(item, identity, yd, cfg, False)
        require(len(item["history"]) == e and item["parameters"] == nparams, "R35 slot identity drift")
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        best = ck["best"]
        del ck
    for e in range(len(item["history"])+1, cfg["epochs"]+1):
        # text.epoch resets both the dropout stream and sampler from the seed and epoch.
        log = text.epoch(model, opt, batches[0], yt, seed, e, device, mode, cfg["epochs"])
        scores = text.logits(model, batches[1], device)
        row = dict(epoch=e, **log, **endpoint(scores, yd))
        item["history"].append(row)
        item.update(selected=select(item["history"]), last=scores.tolist())
        if item["selected"] == e:
            item["best"] = item["last"]
            best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        validate(item, identity, yd, cfg, False)
        slot = inside(slots/f"slot{e%2}.pt", slots)
        digest = save(slot, dict(item=item, model=model.state_dict(), optimizer=opt.state_dict(), best=best))
        durable_json(marker, dict(epoch=e, identity=identity, sha256=digest))
        print(f"[R35 {mode}/s{seed} E{e}/{cfg['epochs']}] Dev W-F1={row['weighted_f1_pct']:.3f} "
              f"Acc={row['accuracy_pct']:.3f} best=E{item['selected']} steps={log['steps']}", flush=True)
        if pause == e:
            return None
    del opt
    chosen = inside(folder/"best.pt", folder)
    item["best_sha256"] = save(chosen, best)
    del best
    model.load_state_dict(torch.load(chosen, map_location="cpu", weights_only=True), strict=True)
    require(text.logits(model, batches[1], device).tolist() == item["best"], "R35 replay changed")
    item["peak_reserved"] = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    validate(item, identity, yd, cfg, True)
    durable_json(path, item)
    return item
