"""Certify the two original development populations before any R18 optimizer step."""
import gc
import json
import math
import shutil

import torch

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, candidate_source_binding, git_head, require
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, prepare as inputs
from . import ablation, freeze
from .spec import CONFIG, DATASETS, ENTRY, FROZEN, MODES, PLAN
from .training import build, evaluate, objective, population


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
            model = build(mode, mel).train().to(device)
            moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            loss = objective(model, mode, x, targets, mel, 0)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            require(grads and torch.isfinite(loss) and torch.isfinite(torch.stack(
                [g.detach().norm() for g in grads])).all(), f"{ds}/{mode} preflight backward failed")
            del model, loss, moments, grads
    peak = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    if not tiny:
        require(peak <= torch.cuda.get_device_properties(device).total_memory * .8, "memory budget exceeded")
    return dict(reserved_bytes=peak, shape=[bs, n], backward=len(MODES), updates=0)


def inputs_for(tiny, location, preflight):
    require(json.loads((ROOT / CONFIG).read_bytes()) == PLAN, "validation plan changed")
    head = git_head()
    device = torch.device("cpu" if tiny else "cuda:0")
    iemo, opts, parent, _ = inputs(tiny, head, location, qualification=False, synthetic_turns=True)
    meld, mp = mr.data_for(ROOT, tiny)
    require(meld is not None and set(meld) == {"train", "dev"}, f"MELD must be available: {mp}")
    seal, verification = {}, {}
    archive = None
    if not tiny:
        archive = freeze.archived()
        seal = freeze.seal(location / "frozen_r16")
        if preflight:
            verification = freeze.verify_replay(location / "frozen_r16", iemo, opts, meld, device=device)
    data = {"iemocap": iemo, "meld": meld}
    rec = {k: parent[k] for k in ("head", "seed", "synthetic", "environment", "hold", "signatures",
                                 "tape", "data", "initialization", "history_sha256")}
    rec.update(plan=PLAN, frozen=seal, parent_manifest=freeze.manifest(),
               iemocap=dict(counts=parent["counts"], epochs=parent["epochs"], batch_size=16,
                            steps=parent["steps_per_epoch"]),
               meld=dict(mp, modes=list(MODES), steps=math.ceil(len(meld["train"])/mp["batch_size"])))
    checks = dict(frozen_replay=verification, disk_free=shutil.disk_usage(location).free)
    if preflight:
        require(tiny or checks["disk_free"] >= 8 * 1024**3, "need 8 GiB free for checkpoint slots")
    for ds in DATASETS:
        info = rec[ds]
        require(tiny or (info["epochs"] == PLAN[ds]["epochs"] and
                         info["steps"] * info["epochs"] == PLAN[ds]["updates"]), "unexpected step budget")
        info["dev_keys"] = population(ds, data[ds], rec)
        info["initial"] = {}
        info["sizes"] = {}
        for mode in MODES:
            model = build(mode, ds == "meld")
            info["initial"][mode] = mr.initial_hash(model)
            info["sizes"][mode] = sum(p.numel() for p in model.parameters())
            if mode in ablation.MODES or mode in ("single_delta", "hard_ce"):
                require(info["initial"][mode] == info["initial"]["shared"], "unmatched ablation initial state")
            del model
        if not tiny:
            original = archive["receipt"]
            digest = (original["architecture"]["shared"]["initial"] if ds == "iemocap"
                      else original["meld"]["arm_initial"]["shared"])
            require(info["initial"]["shared"] == digest,
                    f"R16 {ds} initialization differs: expected {digest}, got {info['initial']['shared']}")
            require(list(info["counts"]["dev"]) == freeze.manifest()[ds]["counts"]["dev"], "Dev size changed")
        if preflight:
            checks[ds] = probe(ds, data[ds], rec, device)
        gc.collect()
    paths = list(dict.fromkeys([*parent["historical_source_paths"], CONFIG, FROZEN, ENTRY]))
    sources, generated = bound_inventory(tiny, paths)
    rec.update(historical_source_paths=paths, sources=sources, generated_modules=generated,
               git_identity={} if tiny else candidate_source_binding(head, sources))
    rec = json.loads(json.dumps(rec, allow_nan=False))
    rec["binding_sha256"] = mr.digest(rec)
    return rec, data, opts, archive, checks


def frozen_scores(ds, directory, data, rec, device):
    """Never optimize a sealed object. Interventions run only on an independent copy."""
    model = build("shared", ds == "meld")
    if not rec["synthetic"]:
        selected = freeze.load_model(directory / "frozen_r16", ds)
        model.load_state_dict(selected.state_dict(), strict=True)
        del selected
    model = model.to(device).eval()
    out = {}
    for alpha, name in [(0., "alpha_zero"), (1., "alpha_one"), (.5, "frozen_shared")]:
        ablation.set_strength(model, alpha)
        stats, scores = evaluate(model, ds, data, rec, device)
        out[name] = dict(dev=stats, scores=scores)
    if not rec["synthetic"]:
        best = rec["parent_manifest"][ds]["best"]["shared"]
        require(stats["correct"] == best["correct"] and abs(stats["weighted_f1"]-best["weighted_f1"]) < 1e-10,
                "R18 readout disagrees with frozen R16 reference")
    for key in PLAN["zero_inputs"]:
        stats, scores = evaluate(model, ds, data, rec, device, zero=key)
        out["zero_" + key] = dict(dev=stats, scores=scores)
    deploy = model.deployment().eval()
    stats, scores = evaluate(deploy, ds, data, rec, device)
    require(scores == out["frozen_shared"]["scores"], "projected deployment logits differ from frozen model")
    return out
