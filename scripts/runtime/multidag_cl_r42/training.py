"""R42 paired no_prototype fits. IEMOCAP uses only the fixed final checkpoint."""
from copy import deepcopy
import gc
import json
import math
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_seed_study import engine, models, training as study
from scripts.runtime.multidag_cl_seed_study.spec import PLAN, SEEDS
from scripts.runtime.multidag_cl_speaker_bridge.spec import parameter_counts
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything

MODES = {"iemocap": ("no_prototype", "np_adjacent_matched"),
         "meld": ("np_adjacent_matched", "np_adjacent", "np_no_change")}
LOSS = "no_prototype"


def build(mode, meld, seed):
    """Keep the R19 parameterization. The loss name is independent of the reference lookup."""
    require(type(meld) is bool and mode in MODES["meld" if meld else "iemocap"],
            "unregistered R42 control")
    arm = LOSS if mode == LOSS else mode[3:]
    model = models.build(arm, meld, seed)
    require(model.strength == .5 and model.mode == "shared" and model.ablation == arm,
            "R42 strength, view or lookup changed")
    return model


def _receipt(rec):
    validate_hold(rec["hold"])
    require(rec["binding_sha256"] == mr.digest({k: v for k, v in rec.items() if k != "binding_sha256"}),
            "R42 receipt changed")


def _budget(rec, ds):
    info = rec[ds]
    train, dev = info["counts"]["train"], info["counts"]["dev"]
    require(all(type(info[k]) is int and info[k] > 0 for k in ("epochs", "batch_size", "steps"))
            and math.ceil(train[0] / info["batch_size"]) == info["steps"],
            "invalid R42 step budget")
    if not rec["synthetic"]:
        require(rec["supplement_inputs"][ds]["status"] == "PROJECTION"
                and info["epochs"] == PLAN[ds]["epochs"] and info["batch_size"] == PLAN[ds]["batch_size"]
                and ((list(train) == [90, 4298] and list(dev) == [20, 980]) if ds == "iemocap" else
                     (list(train) == [1038, 9989] and list(dev) == [114, 1109])),
                "R42 projection or training budget mismatch")
    return info["epochs"] * info["steps"]


def bind(rec):
    """Append the five controls to a copy of the already restricted input receipt."""
    _receipt(rec)
    seeds, tiny = rec["seed_list"], rec["synthetic"]
    require(rec["plan"] == PLAN and "r42_training" not in rec and type(tiny) is bool
            and seeds and len(seeds) == len(set(seeds)) and (tiny or seeds == list(SEEDS))
            and all(type(s) is int and s in SEEDS and str(s) in rec["streams"] for s in seeds),
            "invalid R42 registration")
    out = deepcopy(rec)
    parent = out.pop("binding_sha256")
    updates = 0
    for ds, modes in MODES.items():
        info = out[ds]
        updates += _budget(out, ds) * len(modes)
        mel = ds == "meld"
        counts = parameter_counts("shared", mel)
        require(info["sizes"][LOSS] == counts[0], "R19 training parameter count changed")
        deployed = info.setdefault("deployed_sizes", {})
        for mode in modes:
            for seed in seeds:
                state = info["initial"][str(seed)]
                model = build(mode, mel, seed)
                size = sum(p.numel() for p in model.parameters())
                require((mode == LOSS or mode not in state) and (size, model.deployment_parameter_count()) == counts
                        and mr.initial_hash(model) == state[LOSS] == state["shared"],
                        f"unpaired R42 initialization or size: {ds}/{mode}/s{seed}")
                state[mode] = state[LOSS]
                del model
            info["sizes"][mode], deployed[mode] = counts
            require(len({info["initial"][str(s)][mode] for s in seeds}) == len(seeds),
                    "identical R42 initializations across seeds")
    out["r42_training"] = dict(schema="r42_no_prototype_v1", parent_binding=parent,
                               modes={ds: list(modes) for ds, modes in MODES.items()},
                               loss=LOSS, prototype_weight=0, inference_alpha=.5,
                               selection={"iemocap": "fixed_last", "meld": list(PLAN["selection"])},
                               sampler="torch.randperm, CPU generator seed + 10000 + epoch",
                               max_fits=len(seeds)*sum(map(len, MODES.values())), max_updates=len(seeds)*updates)
    out["binding_sha256"] = mr.digest(out)
    return out


def _job(rec, ds, mode, seed):
    _receipt(rec)
    plan = rec["r42_training"]
    require(rec["plan"] == PLAN and ds in MODES and mode in MODES[ds]
            and plan["modes"][ds] == list(MODES[ds]) and type(seed) is int and seed in rec["seed_list"]
            and plan["loss"] == LOSS and plan["prototype_weight"] == 0 and plan["inference_alpha"] == .5
            and plan["selection"] == {"iemocap": "fixed_last", "meld": PLAN["selection"]},
            "unregistered R42 training job")
    _budget(rec, ds)


def _train_rows(ds, data, info):
    require(set(data) == {"train", "dev"}, "invalid R42 split")
    rows = data["train"]
    ids = [r["id" if ds == "meld" else "dialogue_id"] for r in rows]
    require(len(ids) == len(set(ids)) == info["counts"]["train"][0]
            and sum(len(r["labels"]) for r in rows) == info["counts"]["train"][1],
            "R42 training population mismatch")
    if ds == "iemocap":
        require(not any(k.startswith("Ses04") for k in ids), "Ses04 present in R42 training data")
    return rows


def probe(ds, data, rec, device):
    """Random values at the longest Train length. No Dev access or optimizer update."""
    require(ds in MODES, "invalid R42 probe scope")
    seed = rec["seed_list"][0]
    _job(rec, ds, MODES[ds][0], seed)
    rows = _train_rows(ds, data, rec[ds])
    gpu, mel = device.type == "cuda", ds == "meld"
    b = 2 if rec["synthetic"] else rec[ds]["batch_size"]
    n = max(len(row["labels"]) for row in rows)
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[device] if gpu else []):
        torch.manual_seed(2026)
        mask = torch.ones((b, n), device=device, dtype=torch.bool)
        speakers = torch.arange(n, device=device)[None].expand(b, -1).contiguous() % (9 if mel else 2)
        y = torch.arange(b*n, device=device).reshape(b, n) % PLAN[ds]["classes"]
        dims = (600, 300, 342) if mel else (1024, 1582, 342)
        x = {k if mel else k+"_features": torch.randn(b, n, w, device=device)
             for k, w in zip(("text", "audio", "visual"), dims)}
        if mel:
            x.update(mask=mask, speakers=speakers)
        else:
            x.update(attention_mask=mask, lengths=mask.long().sum(-1), speaker_ids_int=speakers)
        for mode in MODES[ds]:
            model = build(mode, mel, seed).train().to(device)
            moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            loss = models.objective(model, LOSS, x, y, mel, 0)
            loss.backward()
            norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            require(norms and torch.isfinite(loss) and torch.isfinite(torch.stack(norms)).all(),
                    f"R42 invalid backward probe: {ds}/{mode}")
            del model, loss, moments, norms
    peak = torch.cuda.max_memory_reserved(device) if gpu else 0
    require(rec["synthetic"] or (gpu and peak <= torch.cuda.get_device_properties(device).total_memory * .8),
            "R42 memory budget exceeded")
    return dict(reserved_bytes=peak, shape=[b, n], backward=len(MODES[ds]), updates=0)


def _lr(epoch):
    return PLAN["lr"] if epoch <= 8 else PLAN["lr_after_epoch8"]


def _iemocap_epoch(model, optimizer, rows, info, epoch, device, seed):
    """The sampler has no access to the original Train tape or the Dev split."""
    lr = _lr(epoch)
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    generator = torch.Generator().manual_seed(seed + 10000 + epoch)
    order = torch.randperm(len(rows), generator=generator).tolist()
    steps, size = [], info["batch_size"]
    for i in range(0, len(order), size):
        chunk = [rows[j] for j in order[i:i+size]]
        ids = [row["dialogue_id"] for row in chunk]
        batch = collate(chunk)
        args, labels = checked_input(batch, device), batch["labels"].to(device)
        before = rng_digest(device)
        optimizer.zero_grad(set_to_none=True)
        index = (epoch - 1) * info["steps"] + len(steps)
        loss = models.objective(model, LOSS, args, labels, False, index)
        require(torch.isfinite(loss), "nonfinite R42 IEMOCAP objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PLAN["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        steps.append(dict(batch=mr.digest(ids), targets=int(labels.ge(0).sum()), loss=float(loss.detach()),
                          grad_norm=float(norm), rng_in=before, rng_out=rng_digest(device)))
    if gpu:
        torch.cuda.synchronize(device)
    n = sum(s["targets"] for s in steps)
    require(len(steps) == info["steps"] and n == info["counts"]["train"][1], "R42 coverage mismatch")
    fit = dict(n=n, loss=sum(s["loss"]*s["targets"] for s in steps)/n)
    return dict(epoch=epoch, lr=lr, steps=steps, seconds=perf_counter()-start,
                reserved_bytes=torch.cuda.max_memory_reserved(device) if gpu else 0,
                fit=fit, dev=None, predicted=None)


def _validate_history(rec, key, history, selected, best, last):
    """Validate either a committed prefix or a complete run without evaluating a model."""
    ds = key["dataset"]
    info = rec[ds]
    n = info["counts"]["train"][1]
    require(0 < len(history) <= info["epochs"], "R42 checkpoint budget mismatch")
    previous = None
    for epoch, row in enumerate(history, 1):
        steps = row["steps"]
        require(row["epoch"] == epoch and row["lr"] == _lr(epoch) and len(steps) == info["steps"]
                and sum(s["targets"] for s in steps) == n and row["fit"]["n"] == n
                and math.isfinite(row["fit"]["loss"]), "R42 epoch accounting mismatch")
        if ds == "meld":
            previous = None  # R19 resets all RNGs at the beginning of each MELD epoch.
        for step in steps:
            require(step["targets"] > 0 and math.isfinite(step["loss"]) and math.isfinite(step["grad_norm"])
                    and all(isinstance(step[k], str) and len(step[k]) == 64 for k in ("batch", "rng_in", "rng_out"))
                    and (previous is None or previous == step["rng_in"]), "R42 invalid update or RNG sequence")
            previous = step["rng_out"]
        if ds == "iemocap":
            require(row["fit"]["loss"] == sum(s["loss"]*s["targets"] for s in steps)/n,
                    "R42 training loss mismatch")
            if epoch < info["epochs"]:
                require(row["dev"] is None and row["predicted"] is None, "premature R42 Dev evaluation")
    if ds == "meld":
        partial = dict(rec, meld=dict(info, epochs=len(history)))
        run = dict(identity=key, history=history, selected=selected, best=best, last=last)
        engine.validate(run, partial, ds, key["mode"], key["seed"])
    elif len(history) < info["epochs"]:
        require(selected == 0 and best is None and last is None, "premature R42 checkpoint selection")
    else:
        targets = [r[3] for r in info["dev_keys"]]
        require(selected == info["epochs"] and best == last
                and validation.metrics(targets, best, PLAN[ds]["classes"]) == history[-1]["dev"]
                and history[-1]["predicted"] == torch.as_tensor(best).argmax(1).tolist(),
                "R42 fixed endpoint mismatch")


def _committed(folder, key, rec):
    # mr._committed always selects by Dev. A fixed-epoch run cannot use it.
    path = inside(folder / "commit.json", folder)
    if not path.exists():
        return None
    commit = json.loads(path.read_bytes())
    epoch = commit["epoch"]
    require(commit["identity"] == key and type(epoch) is int and 1 <= epoch <= rec[key["dataset"]]["epochs"],
            "R42 checkpoint identity or epoch mismatch")
    path = inside(folder / f"slot{epoch % 2}.pt", folder)
    require(sha256_file(path) == commit["checkpoint_sha256"], "R42 checkpoint changed")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require(ck["identity"] == key and len(ck["history"]) == epoch
            and mr.digest(ck["history"]) == commit["history_sha256"]
            and (ck["best_model"] is None) == (ck["best_epoch"] == 0), "R42 checkpoint history mismatch")
    _validate_history(rec, key, ck["history"], ck["best_epoch"], ck["best_scores"], ck["last_scores"])
    return ck


def _verify_weights(path, state):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved.keys() == state.keys() and all(
        torch.equal(v, saved[k]) if torch.is_tensor(v) else v == saved[k] for k, v in state.items()),
        "R42 exported weights differ from checkpoint")
    return saved


def read_result(folder, rec, ds, mode, seed):
    _job(rec, ds, mode, seed)
    key = engine.identity(rec, ds, mode, seed)
    ck = _committed(folder, key, rec)
    require(ck is not None and len(ck["history"]) == rec[ds]["epochs"], "missing completed R42 checkpoint")
    result = json.loads(inside(folder / "result.json", folder).read_bytes())
    path = inside(folder / "best.pt", folder)
    require(result["identity"] == key and result["history"] == ck["history"]
            and result["selected"] == ck["best_epoch"] and result["warnings"] == ck["warnings"]
            and result["best"] == ck["best_scores"] and result["last"] == ck["last_scores"]
            and result["profile"]["parameters"] == rec[ds]["deployed_sizes"][mode]
            and result["best_sha256"] == sha256_file(path), "R42 result differs from committed run")
    _verify_weights(path, ck["best_model"])
    return result


def _fixed_progress(folder, mode, row, seed, epochs):
    line = (f"{seed}/iemocap/{mode} E{row['epoch']:02d}/{epochs} "
            f"train objective={row['fit']['loss']:.6f} updates={len(row['steps'])} "
            f"VRAM={row['reserved_bytes']/2**30:.2f} GiB")
    if row["dev"] is not None:
        line += f" fixed Dev W-F1={100*row['dev']['weighted_f1']:.3f}%"
    print(line, flush=True)
    with inside(folder / "epochs.log", folder).open("a", encoding="utf8") as f:
        print(line, file=f)


def fit(folder, ds, mode, data, rec, device, stream, seed, *, pause=None):
    """Recover from the most recent epoch commit. Only synthetic runs may pause intentionally."""
    _job(rec, ds, mode, seed)
    tiny, info = rec["synthetic"], rec[ds]
    require(tiny or (pause is None and device.type == "cuda"), "invalid R42 device or pause")
    rows = _train_rows(ds, data, info)
    check_bound_sources(rec)
    folder.mkdir(parents=True, exist_ok=True)
    if inside(folder / "result.json", folder).exists():
        return read_result(folder, rec, ds, mode, seed)
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    key = engine.identity(rec, ds, mode, seed)
    seed_everything(device, seed)
    model = build(mode, ds == "meld", seed)
    require(mr.initial_hash(model) == key["initial"], "unpaired R42 initialization")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"],
                                  eps=PLAN["eps"], foreach=False)
    checkpoint.restore(stream, device)
    history, selected, best, chosen, scores, warnings = [], 0, None, None, None, {}
    ck = _committed(folder, key, rec)
    if ck:
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        history, selected, warnings = ck["history"], ck["best_epoch"], ck["warnings"]
        best, chosen, scores = ck["best_model"], ck["best_scores"], ck["last_scores"]
        require(all(g["lr"] == history[-1]["lr"] and g["weight_decay"] == PLAN["weight_decay"]
                    and g["eps"] == PLAN["eps"] and g["foreach"] is False for g in optimizer.param_groups),
                "R42 optimizer mismatch")
        checkpoint.restore(ck["rng"], device)
        del ck
    for epoch in range(len(history)+1, info["epochs"]+1):
        if ds == "meld":
            row, scores = study.train_epoch(model, optimizer, ds, LOSS, data, rec, epoch, device, seed)
            history.append(row)
            if not selected or mr.selection(row) > mr.selection(history[selected-1]):
                selected, best, chosen = epoch, checkpoint.best_state(model), scores
            alerts = engine.progress(folder, ds, mode, epoch, history, rec, selected, seed, None)
            if alerts:
                warnings[str(epoch)] = alerts
        else:
            row = _iemocap_epoch(model, optimizer, rows, info, epoch, device, seed)
            if epoch == info["epochs"]:
                selected, best = epoch, checkpoint.best_state(model)
                deploy = model.eval().deployment().to(device).eval()
                row["dev"], scores = validation.evaluate(deploy, ds, data, rec, device)
                row["predicted"] = torch.as_tensor(scores).argmax(1).tolist()
                chosen = scores
                del deploy
            history.append(row)
            _fixed_progress(folder, mode, row, seed, info["epochs"])
        ck = dict(identity=key, history=history, optimizer=optimizer.state_dict(), model=model.state_dict(),
                  best_epoch=selected, best_model=best, best_scores=chosen, last_scores=scores,
                  warnings=warnings, rng=checkpoint.rng(device))
        checkpoint.commit(folder, key, ck)
        del ck
        if pause == epoch:
            return None
    check_bound_sources(rec)
    _validate_history(rec, key, history, selected, chosen, scores)
    path = inside(folder / "best.pt", folder)
    sha = mr._save(path, best)
    model.load_state_dict(_verify_weights(path, best), strict=True)
    deploy = model.eval().deployment().to(device).eval()
    profile = dict(parameters=sum(p.numel() for p in deploy.parameters()))
    require(profile["parameters"] == info["deployed_sizes"][mode], "R42 deployment size mismatch")
    if ds == "meld":
        _, replayed = validation.evaluate(deploy, ds, data, rec, device)
        require(replayed == chosen, f"R42 selected deployment differs: {ds}/{mode}")
        profile = checkpoint.profile(deploy, ds, data, rec, device)
    result = dict(identity=key, history=history, selected=selected, best=chosen, last=scores,
                  best_sha256=sha, warnings=warnings, profile=profile)
    durable_json(inside(folder / "result.json", folder), result)
    return result
