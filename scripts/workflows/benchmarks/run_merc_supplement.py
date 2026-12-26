"""Fixed one-dataset R29 batch. Pinned Dev replays first, independent new fits second."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import torch
import torch.distributed.nn  # noqa: F401  Bind generated template in every process.

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, durable_json, git_head, inside, require,
)
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, check_bound_sources
from scripts.runtime.multidag_cl_seed_study.spec import DATASETS, SEEDS
from scripts.runtime.multidag_cl_seed_study.training import initial_stream
from scripts.runtime.multidag_cl_supplement import bundle, graph, inputs, paired, replay, training
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_role_history import paths_for

CONFIG = "configs/multidag_cl/supplement/plan.json"
ENTRY = "scripts/workflows/benchmarks/supplement.sh"


def get(path):
    return json.loads(path.read_bytes())


def recipe():
    plan = get(ROOT / CONFIG)
    require(plan["schema"] == "merc_supplement_r29_v1" and plan["test"] == "HOLD"
            and plan["allow_combined_meld"] is False and plan["return_details"] is False
            and plan["r19_sha256"] == paired.ARCHIVE_SHA256 and plan["seed_list"] == list(SEEDS)
            and plan["train"] == list(graph.MODES) and plan["replay"] == list(replay.MODES)
            and plan["registered_fits"] == 40 and plan["registered_updates"] == 17400, "plan drift")
    return plan


def prepare(tiny, root, ds):
    plan = recipe()
    rec, data, opts = inputs.prepare(tiny, root, replay.ARCHIVE, dataset=ds)
    # Bind both the new runner and the historic source closure even during collection.
    paths = sorted(set(rec["sources"]) | {CONFIG, ENTRY, "scripts/workflows/benchmarks/run_merc_supplement.py"})
    files, generated = bound_inventory(tiny, paths)
    rec.pop("binding_sha256")
    rec.update(r29_plan=plan, historical_source_paths=paths, sources=files, generated_modules=generated,
               git_identity={} if tiny else candidate_source_binding(rec["head"], files))
    rec["binding_sha256"] = mr.digest(rec)
    rec = training.bind(rec, graph.MODES, graph.build)
    require(rec["supplement"]["datasets"] == [ds], "wrong stage")
    check_bound_sources(rec)
    return rec, data, opts


def queue(modes, rec):
    return [(mode, seed, f"{mode}/s{seed}") for mode in modes for seed in rec["seed_list"]]


def prior(tiny):
    return {} if tiny else replay.references(inside(replay.ARCHIVE, ROOT))[1]


def brief(state, rec):
    return dict(phase=state["phase"], dataset=state["dataset"], synthetic=rec["synthetic"], test="HOLD",
                head=rec["head"], replay_outcomes=len(state["replay"]), blocked=state["blocked"],
                completed_fits=len(state["train"]), pending=state.get("pending"),
                total_fits=rec["supplement"]["new_fits"], updates_planned=rec["supplement"]["new_updates"],
                sha256=state.get("sha256"))


def initialize(ds, paths, statefile, record, evidence, tiny, device):
    root = paths.runs_root.parent
    require(not paths.runs_root.exists(), "existing run without matching ledger")
    rec, data, _ = prepare(tiny, root, ds)
    # Reserve two optimizer slots, a selected checkpoint and headroom for metadata.
    params = sum(rec[ds]["sizes"][mode] for mode in graph.MODES) * len(rec["seed_list"])
    budget = int(40 * params) + (2 << 30)
    free = shutil.disk_usage(root).free
    require(tiny or free >= budget, f"insufficient space: {free} available, {budget} needed")
    checks = dict(audit=replay.audit(rec, prior(tiny), [ds]), free=free, budget=budget)
    checks["probe"] = training.probe(ds, data[ds], rec, device, graph.build)
    check_bound_sources(rec)
    durable_json(record, rec)
    durable_json(evidence, checks)
    state = dict(phase="READY", replay={}, train={}, blocked={}, dataset=ds, head=rec["head"],
                 hashes={p.name: sha256_file(p) for p in (record, evidence)})
    durable_json(statefile, state)
    return dict(brief(state, rec), updates=0, preflight=checks, inputs=rec["supplement_inputs"])


def run_batch(paths, statefile, rec, checks, state, data, opts, device, refs, interrupt=False):
    ds = state["dataset"]
    tiny = rec["synthetic"]
    root = paths.runs_root
    require(replay.audit(rec, refs, [ds]) == checks["audit"], "previous artifacts changed since preflight")
    require(not interrupt or tiny, "synthetic interruption only")
    for stage, modes in (("replay", replay.MODES), ("train", graph.MODES)):
        jobs = queue(modes, rec)
        streams = {s: initial_stream(data, opts, s) for s in rec["seed_list"]} if stage == "train" else {}
        for i, (mode, seed, name) in enumerate(jobs, 1):
            folder = inside(root / stage / name, root)
            resultfile = inside(folder / ("audit.json" if stage == "replay" else "result.json"), root)
            if name in state[stage]:
                require(sha256_file(resultfile) == state[stage][name], "already completed result changed")
                continue
            require(len(state[stage]) == i-1, "invalid job order")
            state.update(phase="RUNNING", pending=stage+"/"+name)
            durable_json(statefile, state)
            print(f"[{ds} {stage} {i}/{len(jobs)}] {name}", flush=True)
            if stage == "replay":
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    result = replay.evaluate_one(ds, mode, seed, data[ds], rec, device,
                                                 refs.get((ds, mode, seed)), checks["audit"])
                except ValueError as exc:
                    if tiny:
                        raise
                    result = dict(reason=str(exc))
                if result.get("reason"):
                    state["blocked"][name] = result["reason"]
                    print(f"[SKIP] {name}: {result['reason']}", flush=True)
                durable_json(resultfile, result)
                del result
            else:
                ref = None if tiny else refs[ds, "shared", seed]["dev"]["weighted_f1"]
                training.fit(folder, ds, mode, data[ds], rec, device, streams[seed], seed, ref,
                             factory=graph.build)
            state[stage][name] = sha256_file(resultfile)
            state["pending"] = None
            durable_json(statefile, state)
            if interrupt:
                return brief(state, rec)
        check_bound_sources(rec)
    state.update(phase="COMPLETE")
    durable_json(statefile, state)
    return brief(state, rec)


def workflow(args):
    ds, tiny, action = args.dataset, args.synthetic_dir is not None, args.action
    require(not args.stop_after_one or (tiny and action == "run"), "synthetic pause only")
    torch.set_num_threads(1 if tiny else 24)
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    spec = SimpleNamespace(group="merc_supplement_"+ds, date="20261226", batch="r29_"+ds,
                           prefix="r29_synthetic_")
    paths = paths_for(args, study=spec)
    root = paths.runs_root.parent
    man = paths.manifest_root
    if action == "preflight":
        man.mkdir(parents=True, exist_ok=True)
    statefile, record, evidence = [inside(man / (name+".json"), root) for name in
                                    ("state", "receipt", "preflight")]
    target = inside(paths.analysis_root / (spec.batch+".zip"), root)
    device = torch.device("cpu" if tiny else "cuda:0")
    if not tiny and action not in ("status", "collect"):
        torch.cuda.set_per_process_memory_fraction(0.8, 0)
    lock = nullcontext() if action == "status" else batch_lock(inside(man / "batch.lock", root))
    with lock:
        if action == "preflight" and not statefile.exists():
            return initialize(ds, paths, statefile, record, evidence, tiny, device)
        require(statefile.is_file(), "run preflight first")
        state = get(statefile)
        require(state["head"] == git_head() and state["dataset"] == ds and state["hashes"] ==
                {p.name: sha256_file(p) for p in (record, evidence)}, "different release, stage or input seal")
        rec, checks = get(record), get(evidence)
        require(rec["synthetic"] is tiny and rec["head"] == state["head"] and rec["r29_plan"] == recipe(),
                "batch identity mismatch")
        for kind, modes in (("replay", replay.MODES), ("train", graph.MODES)):
            registered = [name for _, _, name in queue(modes, rec)]
            require(set(state[kind]) == set(registered[:len(state[kind])]), "unknown or skipped job")
            if state["phase"] in ("COMPLETE", "ARCHIVED"):
                require(len(state[kind]) == len(registered), "incomplete stage")
        if action == "status":
            return brief(state, rec)
        if state["phase"] == "ARCHIVED":
            return bundle.verify(target, state["sha256"])
        check_bound_sources(rec)
        if action == "collect":
            require(state["phase"] == "COMPLETE", "resume before collection")
            target.parent.mkdir(parents=True, exist_ok=True)
            result = bundle.collect(target, paths, rec, ds, checks, state, prior(tiny))
            state.update(phase="ARCHIVED", sha256=result["sha256"])
            durable_json(statefile, state)
            return result
        if state["phase"] == "COMPLETE":
            return brief(state, rec)
        current, data, opts = prepare(tiny, root, ds)
        require(current == rec, "receipt differs from preflight; check environment, data and sources")
        if action == "preflight":
            return dict(brief(state, rec), preflight=checks)
        return run_batch(paths, statefile, rec, checks, state, data, opts, device, prior(tiny), args.stop_after_one)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("preflight", "run", "resume", "status", "collect"))
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--candidate-head")
    p.add_argument("--synthetic-dir", type=Path)
    p.add_argument("--stop-after-one", action="store_true")
    print(json.dumps(workflow(p.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
