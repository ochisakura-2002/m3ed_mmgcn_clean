"""Run the isolated R37 review after verifying the completed R32 MELD archive."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import torch
import torch.distributed.nn  # noqa: F401  Bind generated helpers before recording sources.
import yaml

from scripts.runtime.multidag_cl_meld_tuning import evidence, r32
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, durable_json, git_head, inside, require,
)
from scripts.runtime.multidag_cl_r37 import history, report, training
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, check_bound_sources
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from scripts.runtime.multidag_cl_seed_study.training import initial_stream
from scripts.runtime.multidag_cl_supplement import bundle, inputs, replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths

PLAN = "d45b80c4bf4934452096f777ebb1ad096e46673f049310363f99b9c8aa913d62"
DS = training.DATASET


def recipe():
    plan = yaml.safe_load((ROOT / evidence.R37_CONFIG).read_bytes())
    require(mr.digest(plan) == PLAN and plan["modes"] == list(training.MODES)
            and plan["seeds"] == list(SEEDS) and plan["test"] == "HOLD"
            and plan["train"] == [DS] and not plan["allow_combined_meld"], "R37 plan mismatch")
    return plan


def paths_for(args):
    if args.synthetic_dir is None:
        evidence.guard(args.candidate_head)
        base = inside(ROOT / "outputs", ROOT)
    else:
        base = inside(args.synthetic_dir, ROOT / "tmp")
        require(base.parent == ROOT / "tmp" and base.name.startswith("r37_synthetic_")
                and not args.candidate_head, "bad R37 synthetic directory")
    paths = resolve_output_paths(output_base=base, experiment_date="20261228",
                                 experiment_group="merc_review_np", batch_id="r37_supplement")
    for p in (paths.runs_root, paths.manifest_root, paths.analysis_root):
        inside(p, base)
    return paths


def prerequisite(head):
    """Check the first batch before starting the second. Never import its weights or scores."""
    path = inside(ROOT/"outputs/20261228/merc_meld_refine/analysis/batches/r32_meld/r32_meld.zip", ROOT)
    sidecar = inside(path.with_suffix(".sha256"), ROOT)
    digest = sha256_file(path)
    require(sidecar.read_text(encoding="ascii") == f"{digest}  {path.name}\n", "R32 checksum missing or changed")
    info = bundle.verify(path, digest)
    with ZipFile(path) as z:
        summary = json.loads(z.read("report.json"))
        plan = json.loads(z.read("plan.json"))
    require(summary["head"] == head and summary["schema"] == "r32_meld_dev_v1" and not info["synthetic"]
            and plan == evidence.recipe(False, refine=True)
            and info["fits"] == plan["fits"] and info["updates"] == plan["updates"],
            "R32 must complete under the same revision before R37")
    return digest


def previous_jobs(roots):
    """Look only at job directory names, never open data or unrelated runs."""
    for root in roots:
        outputs = inside(root/"outputs", root)
        if not outputs.is_dir():
            continue
        for date in outputs.iterdir():
            if not (date.name.isdigit() and len(date.name) == 8 and date.name >= "20261222"):
                continue
            if date.is_symlink() or not date.is_dir():
                continue
            for group in date.iterdir():
                if group.is_symlink() or not group.is_dir() or not group.name.startswith("merc_"):
                    continue
                if root == ROOT and date.name == "20261228" and group.name == "merc_review_np":
                    continue
                runs = inside(group/"runs", root)
                if not runs.is_dir():
                    continue
                # R36 has no registered training entry in the baseline or R30/R31 trees.
                if "r36" in group.name.lower() and any(runs.iterdir()):
                    raise ValueError(f"prior R36 work requires reconciliation: {group.name}")
                for prefix in ("", "train", "iemocap", "train/iemocap"):
                    for mode in training.MODES:
                        cell = inside(runs/prefix/mode, root)
                        require(not cell.exists(), f"prior {mode} work requires reconciliation: {group.name}")


def prepare(root, tiny):
    plan = recipe()
    if not tiny:
        previous_jobs([ROOT, evidence.PARENT])
        path = inside(ROOT / inputs.MELD_PROJECTION / "manifest.json", evidence.PARENT.parent)
        require(sha256_file(path) == evidence.PROJECTION_SHA, "unapproved MELD projection")
        frozen = evidence.stage()
    rec, data, opts = inputs.prepare(tiny, root, replay.ARCHIVE, dataset="meld")
    if not tiny:
        require(rec["frozen"] == frozen and rec["supplement_inputs"]["meld"]["manifest_sha256"]
                == evidence.PROJECTION_SHA, "input or frozen reference changed")
    paths = sorted(set(rec["sources"]) | {evidence.R37_CONFIG, evidence.R37_RUNNER, r32.ENTRY,
                                          r32.CONFIG, evidence.CONFIG, evidence.r31.CONFIG})
    files, generated = bound_inventory(tiny, paths)
    parent = rec.pop("binding_sha256")
    rec.update(r37=plan, input_binding=parent, historical_source_paths=paths, sources=files,
               generated_modules=generated, git_identity={} if tiny else candidate_source_binding(rec["head"], files))
    rec["binding_sha256"] = mr.digest(rec)
    rec = training.bind(rec, (DS,))
    opts["binding"] = rec["binding_sha256"]
    job = rec["r37_training"]
    require(tiny or (job["max_fits"] == plan["max_fits"] and job["max_updates"] == plan["max_updates"]),
            "R37 budget drift")
    check_bound_sources(rec)
    return rec, data, opts


def audit_history(rec, data, device):
    fits = history.load(evidence.PARENT, rec, data, device)
    ledger = sorted([ds, mode, seed, fit["selected"]] for (ds, mode, seed), fit in fits.items())
    require(len(ledger) == 44 * len(rec["seed_list"])
            and (rec["synthetic"] or mr.digest(ledger) == rec["r37"]["history_keys_epochs_sha256"]),
            "candidate history differs from the original index")
    index = []
    for (ds, mode, seed), fit in sorted(fits.items()):
        index.append([ds, mode, seed, fit["selected"], fit["best_sha256"], fit["checkpoint_status"],
                      fit["predictions_status"], fit["result_sha256"], mr.digest(fit["best"])])
    return fits, mr.digest(index)


def brief(state, rec):
    return dict(phase=state["phase"], head=state["head"], synthetic=rec["synthetic"], pending=state["pending"],
                replayed=len(state["masks"]), blocked=state["blocked"], completed=len(state["train"]),
                fits=rec["r37_training"]["max_fits"], updates=rec["r37_training"]["max_updates"],
                meld_fits=0, test="HOLD", sha256=state.get("sha256"))


def initialize(paths, files, tiny, device, r32_sha):
    require(not paths.runs_root.exists(), "R37 runs exist without matching state")
    rec, data, _ = prepare(paths.experiment_root, tiny)
    free = shutil.disk_usage(paths.experiment_root).free
    budget = 44 * sum(rec[DS]["sizes"][m] for m in training.MODES) * len(rec["seed_list"]) + (2 << 30)
    require(tiny or free >= budget, f"need at least {budget} free bytes")
    fits, identity = audit_history(rec, data, device)
    available = [s for s in rec["seed_list"] if fits[DS, training.LOSS, s]["checkpoint_status"] == "ok"]
    # A historical-only pass checks the anonymous Dev order, anchors and bootstrap before any fits.
    turns = {d: report.population(rec, data, d) for d in data}
    historical = report.basic_tables(fits, turns)
    stats = report.analysis.tables(historical["predictions.csv"], historical["epochs.csv"], tiny=tiny)
    checks = dict(r32_sha256=r32_sha, free=free, budget=budget, historical=len(fits), history_digest=identity,
                  mask_checkpoints=available, prior_pair_rows=len(stats["paired.csv"]),
                  environment={k:v for k,v in rec["environment"].items() if k in (
                      "python", "torch", "torch_cuda", "packages", "gpu", "gpu_driver", "cudnn", "torch_threads",
                      "torch_deterministic_algorithms", "cuda_matmul_allow_tf32", "cudnn_allow_tf32")})
    del fits, historical, stats
    checks["probe"] = training.probe(DS, data[DS], rec, device)
    check_bound_sources(rec)
    statefile, record, proof = files
    durable_json(record, rec)
    durable_json(proof, checks)
    state = dict(phase="READY", pending=None, train={}, masks={}, blocked={}, failures=[], head=rec["head"],
                 hashes={p.name: sha256_file(p) for p in (record, proof)})
    durable_json(statefile, state)
    return dict(brief(state, rec), checks=checks, performed_updates=0)


def batch(paths, statefile, rec, state, data, opts, device, fits, pause=False):
    root = paths.runs_root
    seeds = rec["seed_list"]
    require(rec["synthetic"] or not pause, "synthetic interruption only")
    for seed in seeds:
        key = str(seed)
        path = inside(root/"masks"/f"s{seed}.json", root)
        if key in state["masks"]:
            require(sha256_file(path) == state["masks"][key], "mask evidence changed")
            continue
        state.update(phase="RUNNING", pending="masks/s"+key)
        durable_json(statefile, state)
        print(f"[R37 masks] no_prototype/s{seed}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        probe = history.probe_one(evidence.PARENT, rec, data, device, seed, fits[DS, training.LOSS, seed],
                                  timing=rec["r37"]["timing"])
        if probe["reason"]:
            state["blocked"][key] = probe["reason"]
            print("R37 probe gap", seed, probe["reason"], flush=True)
        durable_json(path, probe)
        state["masks"][key] = sha256_file(path)
        state["pending"] = None
        durable_json(statefile, state)
    streams = {s: initial_stream(data, opts, s) for s in seeds}
    jobs = [(m, s) for m in training.MODES for s in seeds]
    for i, (mode, seed) in enumerate(jobs, 1):
        name = f"{mode}/s{seed}"
        folder = inside(root/"train"/name, root)
        fp = inside(folder/"result.json", root)
        if name in state["train"]:
            require(state["train"][name] == sha256_file(fp), "R37 completed model result changed")
            continue
        require(len(state["train"]) == i-1, "R37 job order changed")
        state.update(phase="RUNNING", pending=name)
        durable_json(statefile, state)
        print(f"[R37 IEMOCAP {i}/{len(jobs)}] {name}", flush=True)
        training.fit(folder, DS, mode, data[DS], rec, device, streams[seed], seed)
        training.read_result(folder, rec, DS, mode, seed)
        state["train"][name] = sha256_file(fp)
        state["pending"] = None
        durable_json(statefile, state)
        if pause:
            return brief(state, rec)
    check_bound_sources(rec)
    require(len(state["train"]) == len(jobs) and len(state["masks"]) == len(seeds), "incomplete R37 batch")
    state["phase"] = "COMPLETE"
    durable_json(statefile, state)
    return brief(state, rec)


def collect(paths, target, rec, checks, state, data, fits):
    root = paths.runs_root
    masks = []
    for seed in rec["seed_list"]:
        path = inside(root/"masks"/f"s{seed}.json", root)
        require(sha256_file(path) == state["masks"][str(seed)], "changed mask replay")
        masks.append(json.loads(path.read_bytes()))
        for mode in training.MODES:
            name = f"{mode}/s{seed}"
            folder = inside(root/"train"/name, root)
            digest = sha256_file(inside(folder/"result.json", root))
            require(state["train"][name] == digest, "changed R37 result")
            fit = training.read_result(folder, rec, DS, mode, seed)
            fit.update(origin="R37", version=rec["head"], config_sha256=mr.digest(fit["identity"]),
                       result_sha256=digest, predictions_status="new_verified", checkpoint_status="ok",
                       train_params=rec[DS]["sizes"][mode], deployed_params=rec[DS]["deployed_sizes"][mode])
            fits[DS, mode, seed] = fit
    turns = {ds: report.population(rec, data, ds) for ds in data}
    check_bound_sources(rec)
    target.parent.mkdir(parents=True, exist_ok=True)
    return report.collect(target, rec, checks, state, fits, turns, masks)


def workflow(args):
    tiny, action = args.synthetic_dir is not None, args.action
    require(not args.stop_after_one or (tiny and action == "resume"), "synthetic interruption only")
    torch.set_num_threads(1 if tiny else 24)
    paths = paths_for(args)
    man = paths.manifest_root
    if action == "preflight":
        man.mkdir(parents=True, exist_ok=True)
    files = [inside(man/(k+".json"), man) for k in ("state", "receipt", "preflight")]
    statefile, record, proof = files
    target = inside(paths.analysis_root/"r37_supplement.zip", paths.experiment_root)
    device = torch.device("cpu" if tiny else "cuda:0")
    with nullcontext() if action == "status" else batch_lock(inside(man/"r37.lock", man)):
        r32_sha = None if tiny else prerequisite(args.candidate_head)
        if not tiny and action != "status":
            torch.cuda.set_per_process_memory_fraction(.8, 0)
        if action == "preflight" and not statefile.exists():
            return initialize(paths, files, tiny, device, r32_sha)
        require(statefile.is_file(), "run R37 preflight first")
        state = json.loads(statefile.read_bytes())
        require(state["head"] == git_head() and state["hashes"] == {p.name: sha256_file(p) for p in (record, proof)},
                "R37 source or receipt changed")
        rec, checks = (json.loads(p.read_bytes()) for p in (record, proof))
        require(rec["head"] == state["head"] and rec["r37"] == recipe() and rec["synthetic"] is tiny
                and checks["r32_sha256"] == r32_sha, "different R37 identity")
        training._receipt(rec)
        if action == "status":
            return brief(state, rec)
        if state["phase"] == "ARCHIVED":
            return report.verify(target, state["sha256"])
        if action == "preflight" or (action == "resume" and state["phase"] == "COMPLETE"):
            return brief(state, rec)
        require(action != "collect" or state["phase"] == "COMPLETE", "resume R37 before collecting")
        check_bound_sources(rec)
        current, data, opts = prepare(paths.experiment_root, tiny)
        require(current == rec, "input or runtime drift")
        fits, digest = audit_history(rec, data, device)
        require(digest == checks["history_digest"], "historical records changed")
        if action == "resume":
            try:
                return batch(paths, statefile, rec, state, data, opts, device, fits, args.stop_after_one)
            except Exception as exc:
                state["failures"].append(dict(job=state["pending"], error=type(exc).__name__))
                durable_json(statefile, state)
                raise
        info = collect(paths, target, rec, checks, state, data, fits)
        state.update(phase="ARCHIVED", sha256=info["sha256"])
        durable_json(statefile, state)
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "resume", "collect", "status"))
    parser.add_argument("--candidate-head")
    parser.add_argument("--synthetic-dir", type=Path)
    parser.add_argument("--stop-after-one", action="store_true")
    print(json.dumps(workflow(parser.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
