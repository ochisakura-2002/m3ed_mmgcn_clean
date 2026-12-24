"""Five paired seeds, one resumable batch, development data only."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
# Load the generated torch helper in the optimizer-free collection process as well.
import torch.distributed.nn  # noqa: F401

from scripts.runtime.multidag_cl_seed_study import bundle, engine, evidence, training
from scripts.runtime.multidag_cl_seed_study.spec import DATASETS, MODES, PLAN, SEEDS, jobs
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, git_head, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_role_history import paths_for

STUDY = SimpleNamespace(group="merc_seed_study", date="20261224", batch="seed_study_2026", prefix="seed_study_")


def get(path):
    return json.loads(path.read_bytes())


def name_of(seed, ds, mode):
    return f"s{seed}/{ds}/{mode}"


def brief(state, rec, queue):
    reused = sum(map(len, rec["reused"].values()))
    count = len(state["completed"])
    return dict(phase=state["phase"], new_completed=count, new_total=len(queue), reused=reused,
                completed=count+reused, total=len(queue)+reused, seed_list=rec["seed_list"],
                synthetic=rec["synthetic"], test_policy=rec["hold"]["test_policy"], pending=state.get("pending"),
                review_count=len(state["review"]), per_seed_leaders=state["leaders"],
                planned_updates=sum(rec[d]["steps"]*rec[d]["epochs"] for _, d, _ in queue))


def register(state, result, seed, ds, mode, reused=False):
    name = name_of(seed, ds, mode)
    epoch = result["selected"]
    metric = result["history"][epoch-1]["dev"]
    score = metric["weighted_f1"]
    state["scores"][name] = score
    key = f"{seed}/{ds}"
    top = state["leaders"].get(key)
    if top is None or score > top["weighted_f1"]:
        state["leaders"][key] = dict(mode=mode, epoch=epoch, weighted_f1=score, accuracy=metric["accuracy"])
        if not reused:
            print(f"[SEED BEST] {name} E{epoch} W-F1 {100*score:.4f}%", flush=True)
    if result["warnings"]:
        state["review"].append(dict(job=name, events=result["warnings"], reused=reused))
    if not reused and mode != "shared":
        delta = 100*(state["scores"][name_of(seed, ds, "shared")] - score)
        print(f"[PAIR] {name} shared minus control = {delta:+.4f} pp", flush=True)


def initialize(paths, root, statefile, record, checksfile, tiny, seeds, queue):
    require(not statefile.exists() and not paths.runs_root.exists(), "already initialized; check status")
    rec, data, opts, prior, checks = evidence.inputs_for(tiny, root, True, seeds)
    check_bound_sources(rec)
    durable_json(record, rec)
    durable_json(checksfile, checks)
    state = dict(phase="PREFLIGHT_READY", completed=[], review=[], scores={}, leaders={}, results={},
                 head=rec["head"], hashes={x.name: sha256_file(x) for x in (record, checksfile)})
    for ds in DATASETS:
        for mode, result in prior[ds].items():
            register(state, result, 2026, ds, mode, reused=True)
    result = brief(state, rec, queue)
    require(tiny or (result["total"] == PLAN["fits_total"] and result["new_total"] == PLAN["fits_new"]
                     and result["planned_updates"] == PLAN["updates_new"]), "unexpected budget")
    durable_json(statefile, state)
    return dict(result, updates=0, planned_modes=list(MODES), disk_free=checks["disk_free"],
                disk_budget=checks["disk_budget"], retained=checks.get("retained"),
                reserved_bytes={d: checks[d]["reserved_bytes"] for d in DATASETS})


def workflow(args):
    tiny = args.synthetic_dir is not None
    require(not args.stop_after or (tiny and args.action == "run"), "pausing is synthetic-only")
    require(not args.tiny_seeds or tiny, "cannot override the formal seed list")
    seeds = tuple(args.tiny_seeds or ([42] if tiny else SEEDS))
    require(len(set(seeds)) == len(seeds) and set(seeds) <= set(SEEDS), "unregistered seeds")
    torch.set_num_threads(1 if tiny else 24)
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    paths = paths_for(args, study=STUDY)
    root = paths.runs_root.parent
    device = torch.device("cpu" if tiny else "cuda:0")
    if not tiny and args.action not in ("status", "collect"):
        torch.cuda.set_per_process_memory_fraction(.8, 0)
    man = paths.manifest_root
    if args.action == "preflight":
        man.mkdir(parents=True, exist_ok=True)
    statefile, record, checksfile = [inside(man / (name + ".json"), root)
                                    for name in ("state", "receipt", "preflight")]
    target = inside(paths.analysis_root / (STUDY.batch+".zip"), root)
    with nullcontext() if args.action == "status" else batch_lock(inside(man / "batch.lock", root)):
        if args.action == "preflight":
            return initialize(paths, root, statefile, record, checksfile, tiny, seeds, jobs(tiny, seeds))
        state = get(statefile)
        require(state["head"] == git_head() and state["hashes"] ==
                {x.name: sha256_file(x) for x in (record, checksfile)}, "release or input seal changed")
        rec = get(record)
        require(rec["synthetic"] is tiny and rec["head"] == state["head"]
                and (tiny or rec["seed_list"] == list(SEEDS)), "invalid run scope")
        queue = jobs(tiny, rec["seed_list"])
        ordered = [name_of(*q) for q in queue]
        completed = state["completed"]
        require(completed == ordered[:len(completed)] and set(state["results"]) == set(completed),
                "unregistered or reordered runs")
        if args.action == "status":
            return brief(state, rec, queue)
        if state["phase"] == "ARCHIVED":
            require(args.action == "collect", "archive already complete")
            return bundle.verify(target, state["sha256"])
        collecting = args.action == "collect"
        results = {str(s): {d: {} for d in DATASETS} for s in rec["seed_list"]}
        if collecting:
            require(state["phase"] == "COMPLETED" and completed == ordered,
                    "collection requires all jobs; use resume")
            check_bound_sources(rec)
            if not tiny:
                old, prior = evidence.read_prior(False)
                evidence.confirm_parent(old, rec, prior)
                results["2026"] = prior
        else:
            require(state["phase"] in ("PREFLIGHT_READY", "RUNNING", "PAUSED"), "use collect")
            current, data, opts, _, _ = evidence.inputs_for(tiny, root, False, tuple(rec["seed_list"]))
            require(rec == current, "data, sampling, release or initial states changed after preflight")
            streams = {seed: training.initial_stream(data, opts, seed) for seed in rec["seed_list"]}
            state["phase"] = "RUNNING"
            durable_json(statefile, state)
        for i, (seed, ds, mode) in enumerate(queue):
            name = ordered[i]
            folder = inside(paths.runs_root / name, root)
            resultfile = inside(folder / "result.json", root)
            if name in completed:
                require(sha256_file(resultfile) == state["results"][name], "published result changed: "+name)
                if collecting:
                    results[str(seed)][ds][mode] = engine.read_result(folder, rec, ds, mode, seed)
                continue
            require(not collecting and len(completed) == i, "out-of-order job")
            state["pending"] = name
            durable_json(statefile, state)
            print(f"[{i+1}/{len(queue)}] {name}", flush=True)
            ref = None if mode == "shared" else state["scores"][name_of(seed, ds, "shared")]
            outcome = engine.fit(folder, ds, mode, data[ds], rec, device, streams[seed], seed, ref,
                                 pause=args.stop_after)
            if outcome is None:
                state["phase"] = "PAUSED"
                durable_json(statefile, state)
                return brief(state, rec, queue)
            register(state, outcome, seed, ds, mode)
            completed.append(name)
            state["results"][name] = sha256_file(resultfile)
            state["pending"] = None
            durable_json(statefile, state)
        check_bound_sources(rec)
        if not collecting:
            state["phase"] = "COMPLETED"
            durable_json(statefile, state)
            return brief(state, rec, queue)
        paths.analysis_root.mkdir(exist_ok=True, parents=True)
        sha = bundle.write(target, rec, results, get(checksfile), state["review"])
        state.update(phase="ARCHIVED", sha256=sha)
        durable_json(statefile, state)
        return dict(brief(state, rec, queue), archive=str(target), sha256=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "status", "run", "resume", "collect"))
    parser.add_argument("--candidate-head")
    parser.add_argument("--synthetic-dir", type=Path)
    parser.add_argument("--tiny-seeds", type=int, nargs="+")
    parser.add_argument("--stop-after", type=int, choices=[1])
    args = parser.parse_args()
    try:
        print(json.dumps(workflow(args), indent=2, allow_nan=False))
    except Exception as exc:
        print(f"[STOP] {args.action}: {exc}. Keep all files for review.", flush=True)
        raise


if __name__ == "__main__":
    main()
