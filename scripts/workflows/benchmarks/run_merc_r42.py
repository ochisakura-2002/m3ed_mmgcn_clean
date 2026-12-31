"""Fixed-last session sensitivity and MELD minus-prototype controls."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import torch
import torch.distributed.nn  # noqa: F401

from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, durable_json, git_head, inside, require
from scripts.runtime.multidag_cl_r42 import analysis, history, protocol, report, training
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths


def paths_for(args):
    if args.synthetic_dir is None:
        protocol.guard(args.candidate_head)
        base = inside(ROOT / "outputs", ROOT)
    else:
        base = inside(args.synthetic_dir, ROOT/"tmp")
        require(base.parent == ROOT/"tmp" and base.name.startswith("r42_synthetic_")
                and not args.candidate_head, "bad R42 synthetic directory")
    paths = resolve_output_paths(output_base=base, experiment_date="20261231",
                                 experiment_group="merc_r42", batch_id="r42_supplement")
    for p in (paths.runs_root, paths.manifest_root, paths.analysis_root):
        inside(p, base)
    return paths


def brief(state, rec):
    return dict(phase=state["phase"], head=state["head"], synthetic=rec["synthetic"], pending=state["pending"],
                completed=len(state["train"]), fits=rec["r42_training"]["max_fits"],
                updates=rec["r42_training"]["max_updates"], test="HOLD", sha256=state.get("sha256"))


def jobs(rec):
    return [(f"{name}_{seed}", (d, mode, seed)) for name, (d, mode) in protocol.recipe()["tasks"].items()
            for seed in rec["seed_list"]]


def inputs(paths, tiny, device):
    rec, data = protocol.prepare(paths.experiment_root, tiny)
    fits = history.load(rec, data, device)
    turns = {d: report.legacy.population(rec, data, d) for d in data}
    for ds, rows in turns.items():
        analysis._layout(ds, [r for r, _ in rows], tiny)
    digest = mr.digest([fits[k] for k in sorted(fits)])
    return rec, data, fits, turns, digest


def initialize(paths, files, tiny, device):
    require(not paths.runs_root.exists(), "R42 runs exist without matching state")
    rec, data, _, _, digest = inputs(paths, tiny, device)
    free = shutil.disk_usage(paths.experiment_root).free
    budget = sum(48*rec[d]["sizes"][m] for _, (d,m,s) in jobs(rec)) + (2 << 30)
    require(tiny or free >= budget, f"need at least {budget} free bytes")
    probes = {d: training.probe(d, data[d], rec, device) for d in training.MODES}
    check_bound_sources(rec)
    checks = dict(history_digest=digest, free=free, budget=budget, probe=probes, isolation=rec["isolation"],
                  historical_M0=len(rec["seed_list"]), performed_updates=0,
                  environment={k:v for k,v in rec["environment"].items() if k in (
                      "python", "torch", "torch_cuda", "packages", "gpu", "gpu_driver", "cudnn", "torch_threads",
                      "torch_deterministic_algorithms", "cuda_matmul_allow_tf32", "cudnn_allow_tf32")})
    statefile, record, proof = files
    durable_json(record, rec)
    durable_json(proof, checks)
    state = dict(phase="READY", pending=None, train={}, failures=[], head=rec["head"],
                 hashes={p.name: sha256_file(p) for p in (record, proof)})
    durable_json(statefile, state)
    return dict(brief(state, rec), checks=checks, performed_updates=0)


def execute(paths, statefile, rec, state, data, device, fits, collect, pause):
    root = paths.runs_root
    tasks = jobs(rec)
    require(set(state["train"]) == {n for n, _ in tasks[:len(state["train"])]}, "invalid job ledger")
    for i, (name, key) in enumerate(tasks, 1):
        ds, mode, seed = key
        folder = inside(root/"train"/name, root)
        path = inside(folder/"result.json", root)
        completed = name in state["train"]
        if completed:
            require(state["train"][name] == sha256_file(path), "completed result changed")
        else:
            require(not collect and len(state["train"]) == i-1, "incomplete or unordered jobs")
            state.update(phase="RUNNING", pending=name)
            durable_json(statefile, state)
            print(f"[R42 {i}/{len(tasks)}] {name} {ds} {mode}", flush=True)
            seed_everything(device, seed)
            training.fit(folder, ds, mode, data[ds], rec, device, checkpoint.rng(device), seed)
        fit = training.read_result(folder, rec, ds, mode, seed)
        digest = sha256_file(path)
        control = (ds, analysis.S, seed)
        if control != key and (ds == "iemocap" or not rec["synthetic"]):
            require(report.tape(fits[control]) == report.tape(fit), f"unpaired sampler or RNG for {name}")
        fit.update(origin="R42", version=rec["head"], config_sha256=mr.digest(fit["identity"]),
                   result_sha256=digest, predictions_status="new_verified", checkpoint_status="ok",
                   train_params=rec[ds]["sizes"][mode], deployed_params=rec[ds]["deployed_sizes"][mode])
        fits[key] = fit
        if not completed:
            state["train"][name] = digest
            state["pending"] = None
            durable_json(statefile, state)
            if pause:
                return
    require(len(state["train"]) == len(tasks), "incomplete R42 batch")
    check_bound_sources(rec)
    state["phase"] = "COMPLETE"
    durable_json(statefile, state)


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
    target = inside(paths.analysis_root/"r42_supplement.zip", paths.experiment_root)
    device = torch.device("cpu" if tiny else "cuda:0")
    with nullcontext() if action == "status" else batch_lock(inside(man/"r42.lock", man)):
        if not tiny and action != "status":
            torch.cuda.set_per_process_memory_fraction(.8, 0)
        if action == "preflight" and not statefile.exists():
            return initialize(paths, files, tiny, device)
        require(statefile.is_file(), "run R42 preflight first")
        state = json.loads(statefile.read_bytes())
        require(state["head"] == git_head() and state["hashes"] == {p.name: sha256_file(p) for p in (record, proof)},
                "R42 source or receipt changed")
        rec, checks = (json.loads(p.read_bytes()) for p in (record, proof))
        require(rec["head"] == state["head"] and rec["r42"] == protocol.recipe()
                and rec["synthetic"] is tiny, "different R42 identity")
        training._receipt(rec)
        if action == "status":
            return brief(state, rec)
        if state["phase"] == "ARCHIVED":
            return bundle.verify(target, state["sha256"])
        if action == "preflight" or (action == "resume" and state["phase"] == "COMPLETE"):
            return brief(state, rec)
        require(action != "collect" or state["phase"] == "COMPLETE", "resume R42 before collecting")
        check_bound_sources(rec)
        current, data, fits, turns, digest = inputs(paths, tiny, device)
        require(current == rec and digest == checks["history_digest"], "input or historical record drift")
        try:
            execute(paths, statefile, rec, state, data, device, fits, action == "collect", args.stop_after_one)
            if action == "resume":
                return brief(state, rec)
            info = report.collect(target, rec, checks, state, fits, turns)
        except Exception as exc:
            state["failures"].append(dict(job=state["pending"], action=action, error=type(exc).__name__))
            durable_json(statefile, state)
            raise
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
