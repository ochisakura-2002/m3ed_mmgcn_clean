"""R37 IEMOCAP single-factor controls. R19 no_prototype supplies both views and all training steps."""
from copy import deepcopy
import gc
import json
from zipfile import ZipFile

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_seed_study import engine, models, training as study
from scripts.runtime.multidag_cl_seed_study.spec import PLAN, SEEDS
from scripts.runtime.multidag_cl_speaker_bridge.spec import parameter_counts
from scripts.runtime.multidag_cl_supplement import controls, inputs, replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything

MODES = ("np_adjacent", "np_adjacent_matched", "np_no_tracks", "np_last_hop", "np_no_balance", "np_no_change")
DATASET = "iemocap"
LOSS = "no_prototype"


def build(mode, meld, seed):
    """Change only the architecture. The loss identifier is independent of this switch."""
    require(mode in MODES and meld is False, "R37 training requires an IEMOCAP control")
    factory = controls.build if mode == "np_last_hop" else models.build
    net = factory(mode[3:], meld, seed)
    require(net.strength == .5 and net.mode == "shared" and net.ablation == mode[3:],
            "R37 inference strength, view or control changed")
    return net


def _receipt(rec):
    validate_hold(rec["hold"])
    require(rec["binding_sha256"] == mr.digest({k: v for k, v in rec.items() if k != "binding_sha256"}),
            "R37 receipt changed")


def _tape(row):
    return mr.digest([[s["batch"], s["targets"], s["rng_in"], s["rng_out"]] for s in row["steps"]])


def _control_tapes(archive, rec):
    """Read only verified R19 Train/Dev outputs. The original weights are not needed to fit."""
    require(archive.resolve() == archive and archive.is_file() and sha256_file(archive) == inputs.ARCHIVE_SHA256,
            "missing or changed R19 archive")
    out = {}
    info = rec[DATASET]
    with ZipFile(archive) as z:
        for seed in SEEDS:
            run = json.loads(z.read(f"runs/{seed}.json"))[DATASET][LOSS]
            identity = run["identity"]
            require((identity["mode"], identity["dataset"], identity["seed"]) == (LOSS, DATASET, seed)
                    and identity["initial"] == info["initial"][str(seed)][LOSS]
                    and len(run["history"]) == info["epochs"]
                    and run["profile"]["parameters"] == parameter_counts("shared", False)[1],
                    "R19 no_prototype identity or budget mismatch")
            out[str(seed)] = [_tape(row) for row in run["history"]]
    return out


def bind(rec, datasets=(DATASET,), *, archive=replay.ARCHIVE):
    """Bind R37 without editing the R19 receipt or any pre-existing model registration."""
    _receipt(rec)
    ds_list, seeds = list(datasets), rec["seed_list"]
    tiny = rec["synthetic"]
    require(rec["plan"] == PLAN and "r37_training" not in rec and type(tiny) is bool
            and ds_list == [DATASET]
            and seeds and len(seeds) == len(set(seeds))
            and all(type(s) is int and s in SEEDS and str(s) in rec["streams"] for s in seeds)
            and (tiny or seeds == list(SEEDS)), "invalid R37 registration")
    if not tiny:
        require(rec["supplement_inputs"]["iemocap"]["status"] == "PROJECTION",
                "R37 requires isolated Train and Dev projections")
    result = deepcopy(rec)
    parent = result.pop("binding_sha256")
    info = result[DATASET]
    plan = PLAN[DATASET]
    require(tiny or (info["epochs"] == plan["epochs"] and info["batch_size"] == plan["batch_size"]
                     and info["steps"] * info["epochs"] == plan["updates"]), "R37 budget mismatch")
    counts = parameter_counts("shared", False)
    require(info["sizes"][LOSS] == counts[0], "R19 no_prototype parameter count differs")
    deployed = info.setdefault("deployed_sizes", {})
    for mode in MODES:
        for seed in seeds:
            initial = info["initial"][str(seed)]
            model = build(mode, False, seed)
            size = sum(p.numel() for p in model.parameters())
            require((size, model.deployment_parameter_count()) == counts and mode not in initial
                    and mr.initial_hash(model) == initial[LOSS] == initial["shared"],
                    f"unpaired R37 size or initialization: {mode}/s{seed}")
            initial[mode] = initial[LOSS]
            del model
        info["sizes"][mode], deployed[mode] = counts
        require(len({info["initial"][str(s)][mode] for s in seeds}) == len(seeds),
                "identical R37 initializations across seeds")
    fits = len(seeds) * len(MODES)
    result["r37_training"] = dict(schema="r37_no_prototype_v1", modes=list(MODES), datasets=ds_list,
                                  loss=LOSS, parent_binding=parent, prototype_weight=0, inference_alpha=.5,
                                  max_fits=fits, max_updates=fits * info["steps"] * info["epochs"],
                                  control_tapes={} if tiny else _control_tapes(archive, rec))
    result["binding_sha256"] = mr.digest(result)
    return result


def probe(ds, data, rec, device):
    """Verify projection identities and run synthetic forwards and backwards with no updates."""
    _receipt(rec)
    require(ds == DATASET and ds in rec["r37_training"]["datasets"] and set(data) == {"train", "dev"},
            "invalid R37 scope")
    gpu = device.type == "cuda"
    b = 2 if rec["synthetic"] else rec[ds]["batch_size"]
    n = max(len(row["labels"]) for row in data["train"])
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[0] if gpu else []):
        torch.manual_seed(2026)
        mask = torch.ones((b, n), device=device, dtype=torch.bool)
        speakers = torch.arange(n, device=device)[None].expand(b, -1).contiguous() % 2
        y = torch.arange(b*n, device=device).reshape(b, n) % PLAN[ds]["classes"]
        x = {k + "_features": torch.randn(b, n, w, device=device)
             for k, w in zip(("text", "audio", "visual"), (1024, 1582, 342))}
        x.update(attention_mask=mask, lengths=mask.long().sum(-1), speaker_ids_int=speakers)
        for mode in MODES:
            model = build(mode, False, rec["seed_list"][0]).train().to(device)
            moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            loss = models.objective(model, LOSS, x, y, False, 0)
            loss.backward()
            norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            require(norms and torch.isfinite(loss) and torch.isfinite(torch.stack(norms)).all(),
                    f"R37 invalid backward probe: {ds}/{mode}")
            del model, loss, moments, norms
    peak = torch.cuda.max_memory_reserved(device) if gpu else 0
    require(rec["synthetic"] or (gpu and peak <= torch.cuda.get_device_properties(device).total_memory * .8),
            "R37 memory budget exceeded")
    return dict(reserved_bytes=peak, shape=[b, n], backward=len(MODES), updates=0)


def _job(rec, ds, mode, seed):
    _receipt(rec)
    plan = rec["r37_training"]
    require(rec["plan"] == PLAN and mode in MODES and mode in plan["modes"]
            and ds == DATASET and ds in plan["datasets"]
            and type(seed) is int and seed in rec["seed_list"] and plan["loss"] == LOSS
            and plan["prototype_weight"] == 0 and plan["inference_alpha"] == .5,
            "unregistered R37 training job")


def _paired(rec, ds, seed, row):
    if not rec["synthetic"]:
        tape = rec["r37_training"]["control_tapes"][str(seed)]
        require(_tape(row) == tape[row["epoch"]-1], f"R19 {LOSS} batch or dropout mismatch: {ds}/s{seed}")


def read_result(folder, rec, ds, mode, seed):
    _job(rec, ds, mode, seed)
    result = engine.read_result(folder, rec, ds, mode, seed)
    require(result["profile"]["parameters"] == rec[ds]["deployed_sizes"][mode], "deployment size mismatch")
    for row in result["history"]:
        _paired(rec, ds, seed, row)
    return result


def fit(folder, ds, mode, data, rec, device, stream, seed, *, pause=None):
    """Keep the R19 sampler, two-view no_prototype loss, optimizer, RNG and Dev selection."""
    _job(rec, ds, mode, seed)
    tiny = rec["synthetic"]
    require(set(data) == {"train", "dev"} and (tiny or (pause is None and device.type == "cuda")),
            "invalid R37 split, device or pause")
    check_bound_sources(rec)
    folder.mkdir(parents=True, exist_ok=True)
    if inside(folder / "result.json", folder).exists():
        return read_result(folder, rec, ds, mode, seed)
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    key = engine.identity(rec, ds, mode, seed)
    seed_everything(device, seed)
    model = build(mode, False, seed)
    require(mr.initial_hash(model) == key["initial"], "unpaired R37 initialization")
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
        require(0 < len(history) <= rec[ds]["epochs"] and all(
            g["lr"] == history[-1]["lr"] and g["weight_decay"] == PLAN["weight_decay"]
            and g["eps"] == PLAN["eps"] and g["foreach"] is False for g in optimizer.param_groups),
            "R37 checkpoint budget or optimizer mismatch")
        for row in history:
            _paired(rec, ds, seed, row)
        checkpoint.restore(ck["rng"], device)
        del ck
    for epoch in range(len(history)+1, rec[ds]["epochs"]+1):
        row, scores = study.train_epoch(model, optimizer, ds, LOSS, data, rec, epoch, device, seed)
        _paired(rec, ds, seed, row)
        history.append(row)
        if not selected or mr.selection(row) > mr.selection(history[selected-1]):
            selected, best, chosen = epoch, checkpoint.best_state(model), scores
        alerts = engine.progress(folder, ds, mode, epoch, history, rec, selected, seed, None)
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
    path = inside(folder / "best.pt", folder)
    sha = mr._save(path, best)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    deploy = model.eval().deployment().to(device).eval()
    _, replayed = validation.evaluate(deploy, ds, data, rec, device)
    require(replayed == chosen, f"R37 selected deployment differs: {ds}/{mode}")
    result = dict(identity=key, history=history, selected=selected, best=chosen, last=scores,
                  best_sha256=sha, warnings=warnings, profile=checkpoint.profile(deploy, ds, data, rec, device))
    engine.validate(result, rec, ds, mode, seed)
    durable_json(inside(folder / "result.json", folder), result)
    return result
