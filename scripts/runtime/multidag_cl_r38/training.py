"""R38 single-text jobs. Retain per-run best weights and two rolling epoch slots."""
import gc
import json

import torch

from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_r35.training import endpoint, read, save, select, validate
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import text


def fit(folder, slots, identity, cfg, root, data, device, *, pause=None):
    """Restore only a committed epoch of this run. The runner serializes access to slots."""
    mode, seed = identity["mode"], identity["seed"]
    require(mode in text.MODES and mode in cfg["modes"] and seed in cfg["seeds"]
            and (pause is None or identity["synthetic"]), "unexpected R38 job")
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
    tokenizer, model, optimizer = text.build(root/"roberta", seed, device)
    train, dev = (text.encode(tokenizer, rows, mode) for rows in (tr, dv))
    nparams = sum(p.numel() for p in model.parameters())
    require(identity["synthetic"] or nparams == 124651015, "R38 text model size changed")
    marker = inside(folder/"committed.json", folder)
    item = dict(identity=identity, history=[], parameters=nparams)
    if marker.exists():
        log = json.loads(marker.read_bytes())
        e = log["epoch"]
        require(log["identity"] == identity and type(e) is int and 1 <= e <= cfg["epochs"],
                "invalid R38 continuation")
        slot = inside(slots/f"slot{e%2}.pt", slots)
        require(sha256_file(slot) == log["sha256"], "R38 continuation digest mismatch")
        ck = torch.load(slot, map_location="cpu", weights_only=True)
        item = ck["item"]
        validate(item, identity, yd, cfg, False)
        require(len(item["history"]) == e and item["parameters"] == nparams, "R38 slot identity drift")
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        best = ck["best"]
        # Keep only the selected state on CPU after restoring the optimizer and model.
        del ck
    for e in range(len(item["history"])+1, cfg["epochs"]+1):
        log = text.epoch(model, optimizer, train, yt, seed, e, device, mode, cfg["epochs"])
        scores = text.logits(model, dev, device)
        row = dict(epoch=e, **log, **endpoint(scores, yd))
        item["history"].append(row)
        item.update(selected=select(item["history"]), last=scores.tolist())
        if item["selected"] == e:
            item["best"] = item["last"]
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        validate(item, identity, yd, cfg, False)
        slot = inside(slots/f"slot{e%2}.pt", slots)
        digest = save(slot, dict(item=item, model=model.state_dict(), optimizer=optimizer.state_dict(), best=best))
        durable_json(marker, dict(epoch=e, identity=identity, sha256=digest))
        print(f"[R38 {mode}/s{seed} E{e}/{cfg['epochs']}] Dev W-F1={row['weighted_f1_pct']:.3f} "
              f"Acc={row['accuracy_pct']:.3f} best=E{item['selected']} steps={log['steps']}", flush=True)
        if pause == e:
            return None
    del optimizer
    chosen = inside(folder/"best.pt", folder)
    item["best_sha256"] = save(chosen, best)
    del best
    model.load_state_dict(torch.load(chosen, map_location="cpu", weights_only=True), strict=True)
    require(text.logits(model, dev, device).tolist() == item["best"], "R38 best-weight replay changed")
    item["peak_reserved"] = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    validate(item, identity, yd, cfg, True)
    durable_json(path, item)
    return item
