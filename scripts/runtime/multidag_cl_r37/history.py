"""Read the R18/R19 and R29 Dev records from the original checkout without modifying them."""
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_paper_validation import training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_seed_study import models
from scripts.runtime.multidag_cl_seed_study.spec import DATASETS, MODES, PLAN, PRIOR, SEEDS
from scripts.runtime.multidag_cl_supplement import graph, inputs, replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from .masks import probe_tables, run_probe

R29 = Path("outputs/20261226/merc_supplement_iemocap")
R29_HEAD = "5b5b7f07d5ea78eab8b8db60f73914d4971c1f2c"
R29_BINDING = "57e682d6eb33899d0573351506e6aadc9aef96229dbc1ac608026fca2261240e"
R29_ARCHIVE = "7c053bba5a96b299cdaac88eb94b6594a16a779fba318ed891ba798bce5d9078"
# Per-cell pins from R29 p3_runs.csv and p3_epochs.csv allow independent recovery
# even when the prior return ZIP has been moved. No examples or predictions here.
# Values: selected epoch, checkpoint SHA256, confusion digest, epoch ledger digest.
R29_REFS = {
    ("last_hop", 42): (
        23, "caa689fd69088285f4dae0324cb5a14cd8612444ba68c955a350dd0281ced1b7",
        "15cff34125345e9aa0ca681f275782b88b148dac5898331621b99bada9000319",
        "3fa5339dad08b390d2ff73a6d5d7c9207c0473d539c9e11f6d1e40574a3b2ffe"),
    ("last_hop", 100): (
        27, "f9d9338510fb8ad3a4351e0fe512c7ce279c8da222428274135c88bc720e03a8",
        "456bbe74cf0a5e47b585944e98df7e174e065f21c90a6c297a0044cc2acdae93",
        "a16baa5790a11e6ae1b4a1bd81720685e69e5b18d29879a694e9f62a8c0bf130"),
    ("last_hop", 2024): (
        26, "6c38b1f077c0ac432d0c13ffcb0b1e8964e4bf00d6c6d3f2fac39d60a680b052",
        "d56bb028723497ec7b9cc314a541d8eb25231d5ff14b9fdfe2129b036f7702bd",
        "062af69c99d26466fbfe50b4479ecad3a8ddbcf3ad9edd35027f44cfa323b109"),
    ("last_hop", 2026): (
        9, "098a4739f82f80e79d60d46106233030afe9e00933393e4d805614a815034af7",
        "0deb1194dc1f3849b6be4a31a91d66b4ca8b53a6c1c09d9bd2e216fafd7f15f9",
        "5c0afc0049f3f0e16a991c7528c28d9e1f7748763b73e8303a6854a59e51141b"),
    ("last_hop", 3407): (
        9, "27527cfcb7654c03e6366f1dff18961118a399e1d9cfe24f46a6e90a2c575d23",
        "15edd685424c7fc49a56c9424e83501b2836d11b5e6e4e4c42c4bb250f0a6006",
        "6c6664bbe68ee6e1654600788d3e4244494048d06f6b138103ac72b2d9eadf70"),
    ("mmgcn_prefix", 42): (
        30, "f31db79cf1ab409cdf99fa1e84a0e5ac80bf4f3f53e9a57778ce5709d300bf1e",
        "1a0767c859c8933c4a02dcbbb6a13ff98ab994036cd569d9e2a4d5534b550ad9",
        "c22676680d4b51e67aea496b26bc97523a4d8d615826d999a6cadcdb72a0a3b9"),
    ("mmgcn_prefix", 100): (
        30, "c22d22d134d54741a70eec935b915ac0a83917926262726b98115a6d2370140a",
        "af66edcfbf88cb3bc2664c05301eda2360032b6c901c7d2f2dfb4586bd3cbc3d",
        "3aea8bef7ec86b13a0273a933dda4bd80314ec10272958e02d8a9a9b7c4f1f40"),
    ("mmgcn_prefix", 2024): (
        29, "bdac90ae6574680ca385a839446b8b1b8e14494ae5434af833d49648816419af",
        "49a9d2c0079f41466b3e306dc0e26f482ba53d1299d00f5c5c983dae9818bb73",
        "9c8a559dd3883b4bb613d7b4418e2abef754a38017e8e1d1da2cd1c8100ade7d"),
    ("mmgcn_prefix", 2026): (
        17, "aee135e4f38af7525f0cf61672cc64063c36ed32a5d7a5916128beacb3301064",
        "8e85315f147a7a4d59265a0c640c04858e4e4a22a951dd4b6c7755bb1bc5140c",
        "9f4b1375834ac0f49106a61af0dbd4cde0cd425a38e0182accfbfa6b4d78ddc8"),
    ("mmgcn_prefix", 3407): (
        23, "a6810eba73f2ce1a8d96d04ccd06defca293f83d5c642d4daeda54b5c329cc95",
        "5816e96c0fe5e0044a232fafb5be75ed8efef0f46a677233c520d2dca4e59a3e",
        "f5f5b4227c77ee5c6c9d3e335ab7d1b0c0847b8ca4b8c6dc08158e112ebe987f"),
}


def _folder(ds, mode, seed):
    require(ds in DATASETS and seed in SEEDS, "unregistered history job")
    if mode in MODES:
        if seed == 2026 and mode in PLAN["reuse"]["modes"]:
            return Path(PRIOR) / "runs" / ds / mode
        return Path(replay.R19) / "runs" / f"s{seed}" / ds / mode
    require(ds == "iemocap" and (mode, seed) in R29_REFS, "unknown R29 history job")
    return R29 / "runs" / "train" / mode / f"s{seed}"


def _status(parent, key, expected):
    try:
        path = inside(parent / _folder(*key) / "best.pt", parent)
        if not path.is_file():
            return "missing"
        return "ok" if 0 < path.stat().st_size <= 128 << 20 and sha256_file(path) == expected else "sha256_mismatch"
    except (ValueError, OSError):
        return "unsafe_path"


def _read_state(parent, key, expected):
    path = inside(parent / _folder(*key) / "best.pt", parent)
    require(path.is_file() and 0 < path.stat().st_size <= 128 << 20, "missing or oversized checkpoint")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "historical checkpoint changed")
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def _metadata(parent, key, origin, version, binding, epoch, weight, train, deploy):
    ds, mode, seed = key
    return dict(selected=epoch, best_sha256=weight, train_params=train, deployed_params=deploy,
                origin=origin, version=version, checkpoint_status=_status(parent, key, weight),
                config_sha256=mr.digest(dict(version=version, binding=binding, dataset=ds, mode=mode, seed=seed)),
                history=[], best=None, result_sha256="", predictions_status="missing")


def _compact(item, info, key, meta):
    ds, mode, seed = key
    identity = item["identity"]
    chosen, rows = item["selected"], item["history"]
    require((identity["dataset"], identity["mode"], identity["seed"]) == key
            and item["best_sha256"] == meta["best_sha256"] and item["profile"]["parameters"] == meta["deployed_params"]
            and len(rows) == info["epochs"] and chosen == meta["selected"] == max(rows, key=mr.selection)["epoch"]
            and all(r["epoch"] == e and len(r["steps"]) == info["steps"] for e, r in enumerate(rows, 1)),
            f"history identity or selection changed: {key}")
    row = rows[chosen-1]
    scores = item["best"]
    y = [k[3] for k in info["dev_keys"]]
    dev = validation.metrics(y, scores, PLAN[ds]["classes"])
    require([a.index(max(a)) for a in scores] == row["predicted"]
            and dev["confusion"] == row["dev"]["confusion"] and dev["correct"] == row["dev"]["correct"]
            and all(abs(dev[k]-row["dev"][k]) < 1e-12 for k in ("accuracy", "weighted_f1", "macro_f1", "loss")),
            f"historical Dev output disagrees: {key}")
    compact = []
    for r in rows:
        n = len(r["steps"])
        epoch = dict(epoch=r["epoch"], dev=r["dev"], fit=r["fit"], lr=r["lr"], steps=[None]*n, updates=n)
        if r["epoch"] == chosen:
            epoch["predicted"] = row["predicted"]
        compact.append(epoch)
    return dict(meta, best=scores, history=compact, predictions_status="verified_result")


def _r19(parent, rec, archive):
    require(sha256_file(archive) == inputs.ARCHIVE_SHA256, "historical R19 return changed")
    out = {}
    with ZipFile(archive) as z:
        record = json.loads(z.read("receipt.json"))
        validate_hold(record["hold"])
        require(record["plan"] == PLAN and not record["synthetic"] and record["seed_list"] == list(SEEDS)
                and all(record[d]["dev_keys"] == rec[d]["dev_keys"] for d in DATASETS),
                "historical Train/Dev receipt differs")
        for seed in SEEDS:
            runs = json.loads(z.read(f"runs/{seed}.json"))
            for ds in DATASETS:
                require(set(runs[ds]) == set(MODES), "historical modes differ")
                for mode, item in runs[ds].items():
                    key = ds, mode, seed
                    reused = seed == 2026 and mode in PLAN["reuse"]["modes"]
                    version = PLAN["reuse"]["commit"] if reused else record["head"]
                    meta = _metadata(parent, key, "R18" if reused else "new", version,
                                     item["identity"]["binding"], item["selected"], item["best_sha256"],
                                     record[ds]["sizes"][mode], item["profile"]["parameters"])
                    meta["result_sha256"] = mr.digest(item)
                    out[key] = _compact(item, rec[ds], key, meta)
            del runs
    return out


def _saved_epochs(parent):
    """A replayed checkpoint can restore selected predictions but not every epoch."""
    path = inside(parent / R29 / "analysis/batches/r29_iemocap/r29_iemocap.zip", parent)
    if not path.is_file() or sha256_file(path) != R29_ARCHIVE:
        return []
    with ZipFile(path) as z:
        return list(csv.DictReader(z.read("p3_epochs.csv").decode("utf-8-sig").splitlines()))


def _check_r29(rows, pin):
    ledger = [[row["epoch"], row["dev"]["loss"], row["dev"]["weighted_f1"], row["dev"]["correct"],
               len(row["steps"]), row["lr"]] for row in rows]
    require(mr.digest(ledger) == pin[3] and mr.digest(rows[pin[0]-1]["dev"]["confusion"]) == pin[2],
            "R29 archive metrics disagree")


def _r29_one(parent, rec, data, device, mode, seed):
    key = "iemocap", mode, seed
    pin = R29_REFS[mode, seed]
    model = graph.build(mode, False, seed)
    deploy = model.deployment() if hasattr(model, "deployment") else model
    meta = _metadata(parent, key, "R29", R29_HEAD, R29_BINDING, pin[0], pin[1],
                     sum(p.numel() for p in model.parameters()), sum(p.numel() for p in deploy.parameters()))
    try:
        result = inside(parent / _folder(*key) / "result.json", parent)
        require(result.is_file() and result.stat().st_size <= 16 << 20, "missing historical result")
        raw = result.read_bytes()
        item = json.loads(raw)
        require(item["identity"]["binding"] == R29_BINDING and item["identity"]["initial"] == mr.initial_hash(model),
                "R29 recipe changed")
        _check_r29(item["history"], pin)
        meta["result_sha256"] = sha256(raw).hexdigest()
        return _compact(item, rec["iemocap"], key, meta)
    except (KeyError, TypeError, ValueError, IndexError, OSError) as exc:
        meta["predictions_status"] = "unverified_or_missing_result_" + type(exc).__name__
    if meta["checkpoint_status"] != "ok":
        return meta
    try:
        model.load_state_dict(_read_state(parent, key, pin[1]), strict=True)
        model.eval()
        deploy = model.deployment() if hasattr(model, "deployment") else model
        dev, scores = validation.evaluate(deploy.to(device).eval(), "iemocap", data["iemocap"], rec, device)
        require(mr.digest(dev["confusion"]) == pin[2], "R29 replay differs")
        # Fill only cells evidenced by the original aggregate if private logs were lost.
        rows = []
        for r in _saved_epochs(parent):
            if r["mode"] != mode or int(r["seed"]) != seed:
                continue
            metrics = dict(loss=float(r["dev_loss"]), weighted_f1=float(r["dev_wf1"]),
                           correct=int(r["correct"]), n=len(scores), macro_f1=None, accuracy=int(r["correct"])/len(scores),
                           recall=None, uar=None)
            n = int(r["steps"])
            rows.append(dict(epoch=int(r["epoch"]), dev=metrics, fit={}, lr=float(r["lr"]), updates=n, steps=[None]*n))
        if not rows:
            rows = [dict(epoch=i+1, dev={}, fit={}, lr=None, updates=None, steps=[]) for i in range(30)]
        chosen = rows[pin[0]-1]
        chosen.update(dev=dev, predicted=[x.index(max(x)) for x in scores])
        if rows[0]["steps"]:
            _check_r29(rows, pin)
        return dict(meta, best=scores, history=rows, predictions_status="replayed_selected_only", result_sha256="")
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        return dict(meta, predictions_status="replay_failed_" + type(exc).__name__)


def _synthetic(rec, data, device):
    """Exercise the same model factories with no archives, training or historical identities."""
    out = {}
    for ds in DATASETS:
        info = rec[ds]
        for seed in rec["seed_list"]:
            for mode in (*MODES, *(("last_hop", "mmgcn_prefix") if ds == "iemocap" else ())):
                factory = models.build if mode in MODES else graph.build
                model = factory(mode, ds == "meld", seed).eval()
                deploy = model.deployment() if hasattr(model, "deployment") else model
                dev, scores = validation.evaluate(deploy.to(device).eval(), ds, data[ds], rec, device)
                row = dict(dev=dev, fit={}, lr=None, updates=0, steps=[], predicted=[x.index(max(x)) for x in scores])
                rows = [dict(row, epoch=i+1) for i in range(info["epochs"])]
                out[ds, mode, seed] = dict(selected=1, history=rows, best=scores, best_sha256=mr.initial_hash(model),
                                          train_params=sum(p.numel() for p in model.parameters()),
                                          deployed_params=sum(p.numel() for p in deploy.parameters()),
                                          predictions_status="synthetic", checkpoint_status="synthetic",
                                          origin="synthetic", config_sha256=mr.digest([ds, mode, seed]),
                                          result_sha256=mr.digest(scores), version="synthetic")
    return out


def load(parent, rec, data, device):
    """All keys are (dataset, mode, seed). Missing weights never discard valid archived predictions."""
    validate_hold(rec["hold"])
    require(all(set(data[d]) == {"train", "dev"} for d in DATASETS), "Train/Dev only")
    if rec["synthetic"]:
        return _synthetic(rec, data, device)
    require(rec["seed_list"] == list(SEEDS), "incomplete historical panel")
    out = _r19(parent, rec, inside(replay.ARCHIVE, replay.ROOT))
    for mode, seed in R29_REFS:
        out["iemocap", mode, seed] = _r29_one(parent, rec, data, device, mode, seed)
    return out


def probe_one(parent, rec, data, device, seed, fit, *, timing=True):
    """Mask and time the selected IEMOCAP no_prototype checkpoint only after exact full replay."""
    validate_hold(rec["hold"])
    key = "iemocap", "no_prototype", seed
    require(seed in rec["seed_list"] and set(data["iemocap"]) == {"train", "dev"}, "invalid probe identity")
    empty = dict(seed=seed, rows=[], timing=[], proof=[])
    if not rec["synthetic"] and fit["checkpoint_status"] != "ok":
        return dict(empty, reason="checkpoint_" + fit["checkpoint_status"])
    try:
        state = None if rec["synthetic"] else _read_state(parent, key, fit["best_sha256"])
        return run_probe(rec, data, device, seed, fit, state, timing)
    except (OSError, ValueError, RuntimeError) as exc:
        if rec["synthetic"]:
            raise
        return dict(empty, reason=f"probe blocked: {type(exc).__name__} {str(exc)[:160]}")
