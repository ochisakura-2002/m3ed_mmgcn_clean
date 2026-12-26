"""Additional fits only. R19 owns the sampler, RNG contract, losses and selection."""

from copy import deepcopy
import gc

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_seed_study import engine, training as study
from scripts.runtime.multidag_cl_seed_study.spec import DATASETS, MODES as HISTORICAL, PLAN, SEEDS
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from .controls import MODES as PAIRED
from .graph import MODES, build


def _receipt(rec):
    validate_hold(rec["hold"])
    require(rec["binding_sha256"] == mr.digest({k: v for k, v in rec.items() if k != "binding_sha256"}),
            "supplement receipt changed")


def _loss_mode(mode):
    # R19's mode argument in train_epoch selects a loss and RNG contract.
    # The actual architecture is selected independently by our own factory.
    return "shared" if mode in PAIRED else "utterance_mlp"


def bind(rec, modes=MODES, factory=build):
    """Extend an intact R19 runtime receipt, never the sealed historical files."""
    _receipt(rec)
    modes = list(modes)
    seeds = rec["seed_list"]
    require(rec["plan"] == PLAN and "supplement" not in rec and modes
            and len(set(modes)) == len(modes) and set(modes) <= set(MODES)
            and not set(modes).intersection(HISTORICAL),
            "invalid supplemental plan or reused model name")
    require(type(rec["synthetic"]) is bool and seeds and len(set(seeds)) == len(seeds)
            and all(type(s) is int and s in SEEDS for s in seeds)
            and (rec["synthetic"] or seeds == list(SEEDS)), "incorrect seed coverage")
    result = deepcopy(rec)
    parent = result.pop("binding_sha256")
    updates = 0
    stage = rec.get("supplement_inputs", {}).get("stage")
    require(rec["synthetic"] or stage in DATASETS, "missing formal dataset stage")
    datasets = (stage,) if stage in DATASETS else DATASETS
    for ds in datasets:
        info = result[ds]
        if not rec["synthetic"]:
            require(info["epochs"] == PLAN[ds]["epochs"] and info["batch_size"] == PLAN[ds]["batch_size"]
                    and info["epochs"] * info["steps"] == PLAN[ds]["updates"], "budget changed")
        for mode in modes:
            for seed in seeds:
                initial = info["initial"][str(seed)]
                model = factory(mode, ds == "meld", seed)
                size = sum(p.numel() for p in model.parameters())
                require(info["sizes"].setdefault(mode, size) == size and mode not in initial,
                        "unregistered size change or duplicate candidate")
                initial[mode] = mr.initial_hash(model)
                if mode in PAIRED:
                    require(initial[mode] == initial["shared"] and size == info["sizes"]["shared"],
                            "P3 parameters differ from paired initialization")
                updates += info["epochs"] * info["steps"]
                del model
            require(len({info["initial"][str(s)][mode] for s in seeds}) == len(seeds),
                    "same initialization across different seeds")
    result["supplement"] = dict(schema="r29_controls_v1", modes=modes, parent_binding=parent,
                                datasets=list(datasets), new_fits=len(datasets) * len(seeds) * len(modes),
                                new_updates=updates,
                                loss_recipe={m: "shared" if m in PAIRED else "plain_ce" for m in modes})
    result["binding_sha256"] = mr.digest(result)
    return result


def probe(ds, data, rec, device, factory=build):
    """Shape and memory preflight. No real inputs or parameter updates."""
    _receipt(rec)
    require(ds in rec["supplement"]["datasets"] and set(data) == {"train", "dev"}, "invalid split scope")
    mel = ds == "meld"
    modes = rec["supplement"]["modes"]
    tiny = rec["synthetic"]
    size = 2 if tiny else rec[ds]["batch_size"]
    n = max(len(row["labels"]) for row in data["train"])
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[0] if gpu else []):
        torch.manual_seed(2026)
        mask = torch.ones((size, n), device=device, dtype=torch.bool)
        speakers = torch.arange(n, device=device)[None].expand(size, -1).contiguous() % (9 if mel else 2)
        y = torch.arange(size*n, device=device).reshape(size, n) % PLAN[ds]["classes"]
        dims = (600, 300, 342) if mel else (1024, 1582, 342)
        x = {k if mel else k + "_features": torch.randn(size, n, w, device=device)
             for k, w in zip(("text", "audio", "visual"), dims)}
        if mel:
            x.update(mask=mask, speakers=speakers)
        else:
            x.update(attention_mask=mask, lengths=mask.long().sum(-1), speaker_ids_int=speakers)
        for mode in modes:
            model = factory(mode, mel, rec["seed_list"][0]).train().to(device)
            moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            loss = validation.objective(model, _loss_mode(mode), x, y, mel, 0)
            loss.backward()
            norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            require(norms and torch.isfinite(loss) and torch.isfinite(torch.stack(norms)).all(),
                    f"{ds}/{mode} invalid backward probe")
            del model, loss, moments, norms
    peak = torch.cuda.max_memory_reserved(device) if gpu else 0
    if not tiny:
        require(gpu and peak <= torch.cuda.get_device_properties(device).total_memory * .8,
                "supplement memory budget exceeded")
    return dict(reserved_bytes=peak, shape=[size, n], backward=len(modes), updates=0)


def _job(rec, ds, mode, seed):
    _receipt(rec)
    require(mode in rec["supplement"]["modes"] and mode in MODES and mode not in HISTORICAL
            and ds in rec["supplement"]["datasets"] and type(seed) is int and seed in rec["seed_list"],
            "invalid supplemental job")


def read_result(folder, rec, ds, mode, seed):
    _job(rec, ds, mode, seed)
    return engine.read_result(folder, rec, ds, mode, seed)


def fit(folder, ds, mode, data, rec, device, stream, seed, ref=None, *, pause=None, factory=build):
    """One independent fit, resumable from the last fully committed epoch."""
    _job(rec, ds, mode, seed)
    tiny = rec["synthetic"]
    require(set(data) == {"train", "dev"} and (tiny or (pause is None and device.type == "cuda")),
            "invalid input split, device or interruption request")
    folder.mkdir(parents=True, exist_ok=True)
    if inside(folder / "result.json", folder).exists():
        return read_result(folder, rec, ds, mode, seed)
    check_bound_sources(rec)
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    key = engine.identity(rec, ds, mode, seed)
    seed_everything(device, seed)
    model = factory(mode, ds == "meld", seed)
    require(mr.initial_hash(model) == key["initial"], "wrong initial parameters")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"],
                                  eps=PLAN["eps"], foreach=False)
    checkpoint.restore(stream, device)
    history, selected, best, warnings = [], 0, None, {}
    ck = mr._committed(folder, key)
    if ck:
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        history, selected, warnings = ck["history"], ck["best_epoch"], ck["warnings"]
        best, chosen, scores = ck["best_model"], ck["best_scores"], ck["last_scores"]
        checkpoint.restore(ck["rng"], device)
        del ck
    for epoch in range(len(history)+1, rec[ds]["epochs"]+1):
        row, scores = study.train_epoch(model, optimizer, ds, _loss_mode(mode), data, rec, epoch, device, seed)
        history.append(row)
        if not selected or mr.selection(row) > mr.selection(history[selected-1]):
            selected, best, chosen = epoch, checkpoint.best_state(model), scores
        alerts = engine.progress(folder, ds, mode, epoch, history, rec, selected, seed, ref)
        if alerts:
            warnings[str(epoch)] = alerts
        ck = dict(identity=key, history=history, optimizer=optimizer.state_dict(), model=model.state_dict(),
                  best_epoch=selected, best_model=best, best_scores=chosen, last_scores=scores,
                  warnings=warnings, rng=checkpoint.rng(device))
        checkpoint.commit(folder, key, ck)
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
    _, replay = validation.evaluate(deploy, ds, data, rec, device)
    require(replay == chosen, f"{ds}/{mode} selected checkpoint predictions differ")
    result = dict(identity=key, history=history, selected=selected, best=chosen, last=scores,
                  best_sha256=sha, warnings=warnings, profile=checkpoint.profile(deploy, ds, data, rec, device))
    engine.validate(result, rec, ds, mode, seed)
    durable_json(folder / "result.json", result)
    return result
