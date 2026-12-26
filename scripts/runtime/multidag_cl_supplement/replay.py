"""Read only byte-pinned prior Dev evidence. No fitting or checkpoint replacement."""
import json
from statistics import mean
from zipfile import ZipFile

import torch
from scripts.runtime.multidag_cl_paper_validation import freeze, training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, inside, require
from scripts.runtime.multidag_cl_seed_study import models
from scripts.runtime.multidag_cl_seed_study.spec import DATASETS, PRIOR, PRIOR_SHA, SEEDS, ZIP
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import paired, probes, timing

R19 = "outputs/20261224/merc_seed_study"
ARCHIVE = ROOT / R19 / "analysis/batches/seed_study_2026/seed_study_2026.zip"
MODES = (*probes.MODES, "no_tracks", "no_balance")


def old_path(ds, mode, seed):
    require(ds in DATASETS and mode in MODES and seed in SEEDS, "unknown replay job")
    base = PRIOR + "/runs" if seed == 2026 else R19 + f"/runs/s{seed}"
    return inside(ROOT / base / ds / mode / "best.pt", ROOT)


def references(archive=ARCHIVE):
    """R19 contains 36 R18 outcomes exactly once. Read one seed at a time."""
    require(archive.is_file() and sha256_file(archive) == paired.ARCHIVE_SHA256,
            "R19 return ZIP missing or changed")
    refs = {}
    with ZipFile(archive) as z:
        record = json.loads(z.read("receipt.json"))
        require(record["seed_list"] == list(SEEDS) and not record["synthetic"] and
                record["hold"]["test_policy"] == "HOLD", "not the paired Dev evidence")
        for seed in SEEDS:
            runs = json.loads(z.read(f"runs/{seed}.json"))
            for ds in DATASETS:
                for mode in MODES:
                    item = runs[ds][mode]
                    epoch = item["selected"]
                    row = max(item["history"], key=mr.selection)
                    require(row["epoch"] == epoch and row["predicted"] ==
                            [x.index(max(x)) for x in item["best"]], "reference selection mismatch")
                    refs[ds, mode, seed] = dict(epoch=epoch, weight_sha256=item["best_sha256"],
                                                version=record["plan"]["reuse"]["commit"] if seed == 2026
                                                else record["head"], logits_sha256=mr.digest(item["best"]),
                                                dev=row["dev"])
            del runs
    for ds, expected in zip(DATASETS, (70.398, 55.618)):
        score = mean(refs[ds, "shared", s]["dev"]["weighted_f1"] for s in SEEDS)
        require(round(100 * score, 3) == expected, "R19 five-seed Dev reference changed")
    return record, refs


def audit(rec, refs, datasets):
    """Missing/corrupt artifacts are isolated per cell and never regenerated."""
    if rec["synthetic"]:
        return dict(skipped={}, frozen="synthetic", zeros={})
    skipped = {}
    for (ds, mode, seed), ref in refs.items():
        if ds not in datasets:
            continue
        path = old_path(ds, mode, seed)
        reason = None
        if not path.is_file():
            reason = "missing"
        elif sha256_file(path) != ref["weight_sha256"]:
            reason = "SHA256 differs"
        if reason:
            skipped[f"{ds}/{mode}/{seed}"] = reason + ": " + path.relative_to(ROOT).as_posix()
    prior = inside(ROOT / ZIP, ROOT)
    zero = {}
    if prior.is_file() and sha256_file(prior) == PRIOR_SHA:
        with ZipFile(prior) as z:
            diag = json.loads(z.read("diagnostics.json"))
        for ds in datasets:
            zero[ds] = {k: mr.digest(x["scores"]) for k, x in diag[ds]["interventions"].items()}
    # R16 and R18 are independent physical checkpoints even when their predictions agree.
    frozen = rec["frozen"]
    receipt = inside(freeze.DEST / "receipt.json", ROOT)
    health = {}
    for name, expected in frozen["files"].items():
        if ("meld" if name == "meld_shared_E16.pt" else "iemocap") not in datasets:
            continue
        p = inside(freeze.DEST / name, ROOT)
        health[name] = "missing" if not p.is_file() else ("ok" if sha256_file(p) == expected else "mismatch")
    health["receipt"] = "missing"
    if receipt.is_file():
        try:
            health["receipt"] = "ok" if json.loads(receipt.read_bytes()) == frozen else "mismatch"
        except (ValueError, UnicodeError):
            health["receipt"] = "mismatch"
    return dict(skipped=skipped, frozen=health, zeros=zero)


def validated(model, ds, data, rec, device, ref):
    """First reproduce every selected logit in original batch order."""
    metrics, scores = validation.evaluate(model, ds, data, rec, device)
    if ref is not None:
        require(mr.digest(scores) == ref["logits_sha256"] and
                all(metrics[k] == ref["dev"][k] for k in ("confusion", "correct", "n")) and
                all(abs(metrics[k]-ref["dev"][k]) < 1e-12 for k in ("weighted_f1", "accuracy", "macro_f1")),
                "full-input replay disagrees with R19; no masking or reselection")
    return scores


def evaluate_one(ds, mode, seed, data, rec, device, ref, audit_result):
    tiny = rec["synthetic"]
    key = f"{ds}/{mode}/{seed}"
    if key in audit_result["skipped"]:
        return dict(reason=audit_result["skipped"][key])
    model = models.build(mode, ds == "meld", seed)
    if not tiny:
        path = old_path(ds, mode, seed)
        require(sha256_file(path) == ref["weight_sha256"], "checkpoint changed after preflight")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device).eval()
    deploy = model.deployment().eval().to(device) if hasattr(model, "deployment") else model
    scores = validated(deploy, ds, data, rec, device, ref)
    meta = dict(dataset=ds, split="dev", mode=mode, seed=seed, logits_sha256=mr.digest(scores))
    if tiny:
        meta.update(version="synthetic", epoch=0, weight_sha256=mr.initial_hash(model))
    else:
        meta.update({k: ref[k] for k in ("epoch", "version", "weight_sha256")})
    original = "not_applicable"
    zero = audit_result["zeros"].get(ds, {})
    if not tiny and mode == "shared" and seed == 2026:
        original = "unavailable"
        if zero:
            require(meta["logits_sha256"] == zero["frozen_shared"], "R18 reference drift")
        if all(x == "ok" for x in audit_result["frozen"].values()):
            physical = freeze.load_model(freeze.DEST, ds)
            model.load_state_dict(physical.state_dict(), strict=True)
            validated(model, ds, data, rec, device, ref)
            original = "verified_separately"
    batches = list(validation.batches(ds, data, rec, device, "dev"))
    result = dict(meta=meta, frozen_r16=original, zero_check="not_applicable", rows=[], proof=[], timing=[])
    result["prediction"] = [x.index(max(x)) for x in scores]
    if mode in probes.MODES:
        rows = probes.replay(deploy, ds, mode, seed, batches, scores)
        require(len(rows) == 88, "incomplete mask panel")
        if not tiny and seed == 2026 and mode == "shared":
            result["zero_check"] = "R18 archive unavailable"
            if zero:
                checks = [row["logits_sha256"] == zero["zero_" + row["channels"]]
                          for row in rows if row["policy"] == "zero"]
                require(len(checks) == 6 and all(checks), "R18 direct-zero logits changed")
                result["zero_check"] = "6/6"
        for row in rows:
            row.update({k: meta[k] for k in ("epoch", "version", "weight_sha256")})
        result["rows"] = rows
    if mode in timing.MODES:
        counts = dict(warmup=1, repeats=1) if tiny else {}
        stats = timing.measure(deploy, ds, [x for _, x, _ in batches], **counts)
        for field in ("proof", "timing"):
            result[field] = [dict(meta, **row) for row in stats[field]]
    return result
