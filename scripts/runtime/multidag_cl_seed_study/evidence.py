"""Validate the accepted R18 archive and bind all inputs before the first update."""
import gc
import json
import math
import shutil
from zipfile import ZipFile

import torch

from scripts.runtime.multidag_cl_paper_validation.training import population
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, git_head, inside, require,
)
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, prepare as inputs
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import models
from .spec import BASE_MODES, CONFIG, DATASETS, ENTRY, MODES, PARENT, PLAN, PRIOR, PRIOR_SHA, SEEDS, ZIP, jobs
from .training import plans


def read_prior(tiny, path=None):
    """The R18 ZIP is pinned to the already validated bytes. Never execute archive content."""
    if tiny:
        return None, {d: {} for d in DATASETS}
    if path is None:
        path = inside(ROOT / ZIP, ROOT)
    require(path.is_file() and sha256_file(path) == PRIOR_SHA, "missing or changed R18 paper_validation_2026.zip")
    with ZipFile(path) as pack:
        receipt = json.loads(pack.read("receipt.json"))
        runs = json.loads(pack.read("runs.json"))
    require(receipt["head"] == PARENT and receipt["seed"] == 2026 and receipt["synthetic"] is False
            and set(runs) == set(DATASETS) and all(set(runs[d]) == set(BASE_MODES) for d in DATASETS),
            "incorrect R18 archive")
    return receipt, runs


def confirm_parent(old, rec, runs):
    for field in ("data", "tape", "signatures", "hold"):
        require(old[field] == rec[field], "changed R18 "+field)
    require(old["meld"]["population"] == rec["meld"]["population"], "changed MELD data")
    for ds in DATASETS:
        for field in ("dev_keys", "counts", "steps", "batch_size", "epochs"):
            require(old[ds][field] == rec[ds][field], "different validation population or sampling: "+ds)
        for mode in BASE_MODES:
            run = runs[ds][mode]
            require(run["identity"]["binding"] == old["binding_sha256"]
                    and old[ds]["initial"][mode] == rec[ds]["initial"]["2026"][mode]
                    and rec["reused"][ds][mode] == mr.digest(run), "R18 reuse mismatch: "+ds+"/"+mode)
    require(rec["streams"]["2026"]["tape"]["train"] == old["tape"]["train"], "2026 batches changed")


def retained_files(old, runs):
    """Check existing artifacts if present. Missing nonessential copies are reported, never regenerated."""
    root = inside(ROOT / PRIOR, ROOT)
    files = {f"frozen_r16/{k}": v for k, v in old["frozen"]["files"].items()}
    files.update({f"runs/{ds}/{m}/best.pt": run["best_sha256"] for ds in DATASETS for m, run in runs[ds].items()})
    absent = []
    for name, sha in files.items():
        path = inside(root / name, root)
        if path.exists():
            require(sha256_file(path) == sha, "previous checkpoint changed: "+name)
        else:
            absent.append(name)
            print(f"[REVIEW] retained weight not found: {name}. R18 predictions remain sealed.", flush=True)
    return dict(verified=len(files)-len(absent), missing=absent)


def probe(ds, data, rec, device):
    """Exercise every registered backward with the longest real padded shape, random values only."""
    mel = ds == "meld"
    tiny = rec["synthetic"]
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    bs = 2 if tiny else rec[ds]["batch_size"]
    n = max(len(d["labels"]) for d in data["train"])
    mask = torch.ones((bs, n), device=device, dtype=torch.bool)
    speakers = torch.arange(n, device=device)[None].expand(bs, -1).contiguous() % (9 if mel else 2)
    targets = torch.arange(bs*n, device=device).reshape(bs, n) % PLAN[ds]["classes"]
    dims = (600, 300, 342) if mel else (1024, 1582, 342)
    with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
        torch.manual_seed(2026)
        x = {k if mel else k+"_features": torch.randn(bs, n, w, device=device)
             for k, w in zip(("text", "audio", "visual"), dims)}
        if mel:
            x.update(mask=mask, speakers=speakers)
        else:
            x.update(attention_mask=mask, speaker_ids_int=speakers, lengths=mask.long().sum(-1))
        for mode in MODES:
            model = models.build(mode, mel, 42).train().to(device)
            moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            loss = models.objective(model, mode, x, targets, mel, 0)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            require(grads and torch.isfinite(loss) and torch.isfinite(torch.stack(
                [g.detach().norm() for g in grads])).all(), f"{ds}/{mode} preflight backward failed")
            del model, loss, moments, grads
    peak = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    if not tiny:
        require(peak <= torch.cuda.get_device_properties(device).total_memory * .8, "memory budget exceeded")
    return dict(reserved_bytes=peak, shape=[bs, n], backward=len(MODES), updates=0)


def inputs_for(tiny, location, preflight, seeds=SEEDS):
    require(json.loads((ROOT / CONFIG).read_bytes()) == PLAN, "seed study configuration changed")
    require(tuple(seeds) == SEEDS or tiny, "formal run requires all registered seeds")
    old, prior = read_prior(tiny)
    head = git_head()
    device = torch.device("cpu" if tiny else "cuda:0")
    iemo, opts, parent, _ = inputs(tiny, head, location, qualification=False, synthetic_turns=True)
    meld, mp = mr.data_for(ROOT, tiny)
    require(meld is not None and set(meld) == {"train", "dev"}, f"MELD unavailable: {mp}")
    data = {"iemocap": iemo, "meld": meld}
    rec = {k: parent[k] for k in ("head", "synthetic", "environment", "hold", "signatures",
                                 "tape", "data", "initialization", "history_sha256")}
    streams = plans(data, opts, parent, tiny)
    rec.update(plan=PLAN, seed_list=list(seeds), modes=list(MODES), paired=sorted(models.PAIRED),
               streams={str(seed): streams[str(seed)] for seed in seeds},
               iemocap=dict(counts=parent["counts"], epochs=parent["epochs"], batch_size=16,
                            steps=parent["steps_per_epoch"]),
               meld=dict(mp, modes=list(MODES), steps=math.ceil(len(meld["train"])/mp["batch_size"])),
               reused={ds: {m: mr.digest(r) for m, r in prior[ds].items()} for ds in DATASETS},
               frozen={} if tiny else old["frozen"])
    checks = dict(disk_free=shutil.disk_usage(location).free)
    for ds in DATASETS:
        info = rec[ds]
        require(tiny or (info["epochs"] == PLAN[ds]["epochs"] and
                         info["steps"] * info["epochs"] == PLAN[ds]["updates"]), "unexpected step budget")
        info["dev_keys"] = population(ds, data[ds], rec)
        info["initial"], info["sizes"] = {}, {}
        for seed in seeds:
            initial = info["initial"][str(seed)] = {}
            for mode in MODES:
                model = models.build(mode, ds == "meld", seed)
                initial[mode] = mr.initial_hash(model)
                size = sum(p.numel() for p in model.parameters())
                require(info["sizes"].setdefault(mode, size) == size, "seed changed parameter count")
                if mode in models.PAIRED:
                    require(initial[mode] == initial["shared"], f"unmatched initial state {ds}/{seed}/{mode}")
                del model
        for mode in MODES:
            require(len({row[mode] for row in info["initial"].values()}) == len(seeds),
                    "identical initial parameters across seeds: "+ds+"/"+mode)
        gc.collect()
    rec = json.loads(json.dumps(rec, allow_nan=False))
    if not tiny:
        confirm_parent(old, rec, prior)
    if preflight:
        if not tiny:
            checks["retained"] = retained_files(old, prior)
        # Two Adam slots (model, best, two moments), one selected checkpoint and overhead.
        estimate = sum(36 * rec[d]["sizes"][m] for _, d, m in jobs(tiny, seeds))
        checks["disk_budget"] = int(estimate * 1.10) + (2 << 30)
        require(checks["disk_free"] >= checks["disk_budget"], "insufficient disk for checkpoint slots")
        for ds in DATASETS:
            checks[ds] = probe(ds, data[ds], rec, device)
    paths = list(dict.fromkeys([*parent["historical_source_paths"], CONFIG, ENTRY]))
    sources, generated = bound_inventory(tiny, paths)
    rec.update(historical_source_paths=paths, sources=sources, generated_modules=generated,
               git_identity={} if tiny else candidate_source_binding(head, sources))
    rec = json.loads(json.dumps(rec, allow_nan=False))
    rec["binding_sha256"] = mr.digest(rec)
    return rec, data, opts, prior, checks
