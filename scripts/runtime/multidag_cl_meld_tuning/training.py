"""MELD-only paired fits from the R19 shared initialization. Frozen weights are never training inputs."""

import gc
import json
from math import isfinite
from time import perf_counter

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_seed_study import engine, models, training as study
from scripts.runtime.multidag_cl_seed_study.spec import PLAN, SEEDS
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything

from . import r31, r32, r33, r33_variants, r34, r34_ema, r34_variants, variants

BASELINE = dict(lr=PLAN["lr"], tail=PLAN["lr_after_epoch8"], decay_after=8,
                dropout=0.4, weight_decay=PLAN["weight_decay"])


def _job(rec, mode, seed):
    validate_hold(rec["hold"])
    require(rec["binding_sha256"] == mr.digest({k: v for k, v in rec.items() if k != "binding_sha256"}),
            "tuning receipt changed")
    info = rec["meld"]
    arms = r31.plan_of(rec)["arms"]
    base = BASELINE
    if "r34" in rec:
        w30 = dict(BASELINE, lr=.00035, beta=.30, mix=0.)
        base = dict(w30, **r34.spec()["defaults"])
        require(arms == r34.arms_for(w30, rec["synthetic"]), "R34 intervention drift")
    elif "r33" in rec:
        w30 = dict(BASELINE, lr=.00035, beta=.30, mix=0.)
        base = dict(w30, **r33.spec()["defaults"])
        require(arms == r33.arms_for(w30, rec["synthetic"]), "R33 intervention drift")
    elif "r32" in rec:
        w30 = dict(BASELINE, lr=.00035, beta=.30, mix=0.)
        base = dict(w30, delay=0, late_beta=.30)
        require(arms == r32.arms_for(w30, rec["synthetic"]), "R32 intervention drift")
    elif "r31" in rec:
        base = dict(BASELINE, lr=.00035, beta=0., mix=0.)
        require(arms == r31.arms_for(dict(BASELINE, lr=.00035)), "R31 intervention drift")
    require(rec["plan"] == PLAN and arms["baseline"] == base and mode in arms
            and type(seed) is int and seed in SEEDS and seed in rec["seed_list"]
            and str(seed) in rec["streams"], "unregistered MELD job or baseline drift")
    hp = arms[mode]
    require(hp.keys() == base.keys() and all(type(v) in (int, float) and isfinite(v) for v in hp.values())
            and 0 < hp["lr"] and 0 < hp["tail"] and 0 <= hp["dropout"] < 1 and hp["weight_decay"] >= 0
            and type(hp["decay_after"]) is int and 1 <= hp["decay_after"] <= PLAN["meld"]["epochs"],
            "invalid tuning parameters")
    require(rec["synthetic"] is True or
            (rec["synthetic"] is False and rec["supplement_inputs"]["stage"] == "meld"
             and rec["supplement_inputs"]["meld"]["status"] == "PROJECTION"
             and info["batch_size"] == PLAN["meld"]["batch_size"] and info["epochs"] == PLAN["meld"]["epochs"]
             and info["steps"] * info["epochs"] == PLAN["meld"]["updates"]),
            "expected a verified MELD projection and paired training budget")
    key = dict(dataset="meld", mode=mode, binding=rec["binding_sha256"],
               initial=info["initial"][str(seed)]["shared"], seed=seed)
    return key, hp


def build(rec, mode, seed):
    """Require the original initialization and parameter count in every arm."""
    key, hp = _job(rec, mode, seed)
    if "r34" in rec:
        model = r34_variants.build(seed, hp)
    elif "r33" in rec:
        model = r33_variants.build(seed, hp)
    else:
        model = variants.build(seed, hp["mix"]) if "mix" in hp else models.build("shared", True, seed)
    dropout = model.classifier[4]
    require(isinstance(dropout, torch.nn.Dropout) and dropout.p == BASELINE["dropout"],
            "unexpected shared classifier")
    dropout.p = hp["dropout"]
    require(mr.initial_hash(model) == key["initial"] and
            sum(p.numel() for p in model.parameters()) == rec["meld"]["sizes"]["shared"],
            "shared initialization or size changed")
    return model


def objective_for(rec, hp, model, args, labels, index):
    if "r34" in rec:
        return r34_variants.objective(model, args, labels, index, hp, rec["meld_train_counts"])
    if "r33" in rec:
        return r33_variants.objective(model, args, labels, index, hp, rec["meld_train_counts"])
    if "r32" in rec:
        return r32.objective(rec, hp, model, args, labels, index)
    if "r31" in rec:
        return variants.objective(model, args, labels, index, hp["beta"], rec["meld_train_counts"])
    return models.objective(model, "shared", args, labels, True, index)


def _rate(hp, epoch):
    return hp["lr"] if epoch <= hp["decay_after"] else hp["tail"]


def _epoch(model, optimizer, data, rec, epoch, device, seed, hp, *, ema=None):
    # Keep the R19 sampler, per-epoch seeds and independent Dev pass.
    # R19's train_epoch itself unconditionally resets lr to the historical schedule.
    require((ema is not None) == bool(hp.get("ema")), "missing or unexpected EMA")
    seed_everything(device, seed + epoch)
    lr = _rate(hp, epoch)
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    info = rec["meld"]
    steps = []
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    for ids, args, labels in study._training_batches("meld", data, rec, device, epoch, seed):
        index = (epoch - 1) * info["steps"] + len(steps)
        before = rng_digest(device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective_for(rec, hp, model, args, labels, index)
        require(torch.isfinite(loss), "nonfinite MELD objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PLAN["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        after = rng_digest(device)
        steps.append(dict(batch=mr.digest(ids), targets=int(labels.ge(0).sum()), loss=float(loss.detach()),
                          grad_norm=float(norm), rng_in=before, rng_out=after))
    require(len(steps) == info["steps"] and sum(x["targets"] for x in steps) == info["counts"]["train"][1],
            "MELD training coverage mismatch")
    if gpu:
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    # Exactly one evaluation path is fixed in advance for the entire trajectory.
    if ema is not None:
        require(ema.steps == epoch * info["steps"], "EMA update count mismatch")
    evaluation = model if ema is None else ema.model
    fit, _ = validation.evaluate(evaluation, "meld", data, rec, device, "train")
    dev, scores = validation.evaluate(evaluation, "meld", data, rec, device)
    peak = torch.cuda.max_memory_reserved(device) if gpu else 0
    return dict(epoch=epoch, lr=lr, steps=steps, seconds=seconds, reserved_bytes=peak,
                fit=fit, dev=dev, predicted=torch.tensor(scores).argmax(1).tolist()), scores


def _validate(result, info, key, hp):
    history = result["history"]
    require(result["identity"] == key and len(history) == info["epochs"] and
            result["selected"] == max(history, key=mr.selection)["epoch"], "incomplete or mismatched run")
    targets = [row[3] for row in info["dev_keys"]]
    classes = PLAN["meld"]["classes"]
    n = info["counts"]["train"][1]
    for epoch, row in enumerate(history, 1):
        pred = row["predicted"]
        require(row["epoch"] == epoch and row["lr"] == _rate(hp, epoch) and len(row["steps"]) == info["steps"]
                and sum(step["targets"] for step in row["steps"]) == n == row["fit"]["n"]
                and len(pred) == len(targets) == row["dev"]["n"] == info["counts"]["dev"][1],
                "invalid MELD epoch coverage or learning rate")
        require(all(type(p) is int and 0 <= p < classes for p in pred), "invalid predicted class")
        conf = torch.bincount(torch.tensor(targets) * classes + torch.tensor(pred),
                              minlength=classes**2).view(classes, classes)
        require(conf.tolist() == row["dev"]["confusion"] and int(conf.trace()) == row["dev"]["correct"],
                "MELD confusion mismatch")
    for epoch, name in ((result["selected"], "best"), (len(history), "last")):
        row = history[epoch-1]
        require(validation.metrics(targets, result[name], classes) == row["dev"]
                and [x.index(max(x)) for x in result[name]] == row["predicted"], "MELD endpoint mismatch")
    return result


def read_result(folder, rec, mode, seed):
    key, hp = _job(rec, mode, seed)
    ck = mr._committed(folder, key)
    require(ck is not None and len(ck["history"]) == rec["meld"]["epochs"], "missing final checkpoint")
    require(("ema" in ck) == bool(hp.get("ema")), "unexpected checkpoint weight policy")
    if hp.get("ema"):
        r34_ema.validate(ck["ema"], hp["ema"], rec["meld"]["epochs"] * rec["meld"]["steps"], ck["model"])
    result = json.loads(inside(folder / "result.json", folder).read_bytes())
    path = inside(folder / "best.pt", folder)
    require(ck["history"] == result["history"] and ck["best_epoch"] == result["selected"]
            and ck["best_scores"] == result["best"] and ck["last_scores"] == result["last"]
            and ck["warnings"] == result["warnings"] and result["best_sha256"] == sha256_file(path),
            "result differs from committed run")
    actual = torch.load(path, map_location="cpu", weights_only=True)
    require(actual.keys() == ck["best_model"].keys()
            and all(torch.equal(v, ck["best_model"][k]) for k, v in actual.items()), "best model changed")
    return _validate(result, rec["meld"], key, hp)


def fit(folder, mode, seed, data, rec, device, stream, *, pause=None):
    """Resume only within a matching arm, seed and receipt, at its last committed epoch."""
    key, hp = _job(rec, mode, seed)
    tiny = rec["synthetic"]
    require(set(data) == {"train", "dev"} and (tiny or (device.type == "cuda" and pause is None)),
            "invalid MELD splits, device or pause")
    check_bound_sources(rec)
    folder.mkdir(parents=True, exist_ok=True)
    if inside(folder / "result.json", folder).exists():
        return read_result(folder, rec, mode, seed)
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    seed_everything(device, seed)
    model = build(rec, mode, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"],
                                  eps=PLAN["eps"], foreach=False)
    ema = r34_ema.EMA(model, hp["ema"]) if hp.get("ema") else None
    checkpoint.restore(stream, device)
    history, selected, best, warnings = [], 0, None, {}
    ck = mr._committed(folder, key)
    if ck:
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        history, selected, warnings = ck["history"], ck["best_epoch"], ck["warnings"]
        best, chosen, scores = ck["best_model"], ck["best_scores"], ck["last_scores"]
        require(0 < len(history) <= rec["meld"]["epochs"] and all(
            g["lr"] == _rate(hp, len(history)) and g["weight_decay"] == hp["weight_decay"]
            and g["eps"] == PLAN["eps"] and g["foreach"] is False for g in optimizer.param_groups),
            "checkpoint budget or optimizer mismatch")
        require(("ema" in ck) == (ema is not None), "mismatched EMA checkpoint")
        if ema is not None:
            ema.load_state_dict(ck["ema"], len(history) * rec["meld"]["steps"])
        checkpoint.restore(ck["rng"], device)
        del ck
    for epoch in range(len(history)+1, rec["meld"]["epochs"]+1):
        row, scores = _epoch(model, optimizer, data, rec, epoch, device, seed, hp, ema=ema)
        history.append(row)
        if not selected or mr.selection(row) > mr.selection(history[selected-1]):
            selected, best, chosen = epoch, checkpoint.best_state(model if ema is None else ema.model), scores
        alerts = engine.progress(folder, "meld", mode, epoch, history, rec, selected, seed, None)
        if alerts:
            warnings[str(epoch)] = alerts
        ck = dict(identity=key, history=history, optimizer=optimizer.state_dict(), model=model.state_dict(),
                  best_epoch=selected, best_model=best, best_scores=chosen, last_scores=scores, warnings=warnings,
                  rng=checkpoint.rng(device))
        if ema is not None:
            ck["ema"] = ema.state_dict()
        checkpoint.commit(folder, key, ck)
        del ck
        if pause == epoch:
            return None
    check_bound_sources(rec)
    path = inside(folder / "best.pt", folder)
    sha = mr._save(path, best)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    deploy = model.eval().deployment().to(device).eval()
    _, replay = validation.evaluate(deploy, "meld", data, rec, device)
    require(replay == chosen, "selected MELD deployment does not reproduce Dev logits")
    result = dict(identity=key, history=history, selected=selected, best=chosen, last=scores,
                  best_sha256=sha, warnings=warnings)
    _validate(result, rec["meld"], key, hp)
    durable_json(inside(folder / "result.json", folder), result)
    return result
