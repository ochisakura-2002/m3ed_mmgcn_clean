"""Run the prespecified R18 validation batch, never selecting or evaluating on test."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
# Materialize the same Torch RPC helper even in the optimizer-free collect process.
import torch.distributed.nn  # noqa: F401

from scripts.runtime.multidag_cl_paper_validation import bundle, engine, evidence
from scripts.runtime.multidag_cl_paper_validation.spec import DATASETS, MODES
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, git_head, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_role_history import paths_for

STUDY = SimpleNamespace(group="merc_paper_validation", date="20261222", batch="paper_validation_2026",
                        prefix="paper_validation_")
JOBS = [(ds, m) for m in MODES for ds in DATASETS]


def get(path):
    return json.loads(path.read_bytes())


def brief(status, rec):
    return dict(phase=status["phase"], completed=len(status["completed"]), total=len(JOBS),
                seed=rec["seed"], synthetic=rec["synthetic"], test_policy=rec["hold"]["test_policy"],
                pending=status.get("pending"), batch_leaders=status.get("leaders", {}), frozen=rec["plan"]["frozen"], review=status["review"],
                planned_updates=sum(rec[d]["steps"]*rec[d]["epochs"] for d in DATASETS)*len(MODES))


def record_job(state, outcome, ds, mode, diagfile):
    selected = outcome["selected"]
    metrics = outcome["history"][selected-1]["dev"]
    leads = state.setdefault("leaders", {})
    if ds not in leads or metrics["weighted_f1"] > leads[ds]["weighted_f1"]:
        leads[ds] = dict(mode=mode, epoch=selected, accuracy=metrics["accuracy"],
                         weighted_f1=metrics["weighted_f1"])
        print(f"[BATCH BEST] {ds}/{mode} E{selected} W-F1 {metrics['weighted_f1']*100:.4f}%", flush=True)
    events = dict(outcome["warnings"])
    if mode == "shared":
        frozen = get(diagfile)[ds]["r16_selected"].get("R16_shared")
        if frozen is not None and outcome["best"] != frozen:
            events["replay"] = ["SELECTED_LOGITS_DIFFER_FROM_R16"]
            print(f"[REVIEW] {ds}/shared: SELECTED_LOGITS_DIFFER_FROM_R16", flush=True)
    if events:
        state["review"].append(dict(job=f"{ds}/{mode}", events=events))


def preflight(paths, root, statefile, record, diagfile, checksfile, tiny, device):
    require(not statefile.exists() and not paths.runs_root.exists(), "batch already initialized; use status")
    rec, data, opts, archive, checks = evidence.inputs_for(tiny, root, True)
    diag = {}
    for ds in DATASETS:
        probes = evidence.frozen_scores(ds, root, data[ds], rec, device)
        refs = {} if tiny else bundle.references(archive, rec, ds)
        if not tiny:
            require(refs["R16_shared"] == probes["frozen_shared"]["scores"], "R16 Dev logits mismatch")
        diag[ds] = dict(interventions=probes, r16_selected=refs)
    check_bound_sources(rec)
    durable_json(record, rec)
    durable_json(diagfile, diag)
    durable_json(checksfile, checks)
    state = dict(phase="PREFLIGHT_READY", completed=[], review=[], results={}, head=rec["head"],
                 hashes={x.name: sha256_file(x) for x in (record, diagfile, checksfile)})
    durable_json(statefile, state)
    return dict(brief(state, rec), frozen_replayed=not tiny, planned_modes=list(MODES),
                memory_bytes={ds: checks[ds]["reserved_bytes"] for ds in DATASETS},
                disk_free=checks["disk_free"], updates=0)


def workflow(args):
    tiny = args.synthetic_dir is not None
    require(not args.stop_after or (tiny and args.action == "run"), "pausing is synthetic-only")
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
    statefile, record, diagfile, checksfile = [inside(man / (name + ".json"), root)
                                               for name in ("state", "receipt", "diagnostics", "preflight")]
    target = inside(paths.analysis_root / (STUDY.batch+".zip"), root)
    # Status observes atomically published snapshots without blocking a long fit.
    with nullcontext() if args.action == "status" else batch_lock(inside(man / "batch.lock", root)):
        if args.action == "preflight":
            return preflight(paths, root, statefile, record, diagfile, checksfile, tiny, device)
        state = get(statefile)
        require(state["head"] == git_head() and state["hashes"] ==
                {x.name: sha256_file(x) for x in (record, diagfile, checksfile)}, "release or input seal changed")
        rec = get(record)
        require(rec["synthetic"] is tiny and rec["head"] == state["head"], "invalid run scope")
        ordered = [ds + "/" + mode for ds, mode in JOBS]
        completed = state["completed"]
        require(completed == ordered[:len(completed)] and set(state["results"]) == set(completed),
                "unregistered or reordered runs")
        if args.action == "status":
            return brief(state, rec)
        if state["phase"] == "ARCHIVED":
            require(args.action == "collect", "archive already complete")
            return bundle.verify(target, state["sha256"])
        collecting = args.action == "collect"
        if collecting:
            require(state["phase"] == "COMPLETED" and completed == ordered,
                    "collection requires all jobs; use resume")
            check_bound_sources(rec)
        else:
            require(state["phase"] in ("PREFLIGHT_READY", "RUNNING", "PAUSED"), "use collect")
            current, data, opts, _, _ = evidence.inputs_for(tiny, root, False)
            require(rec == current, "R18 data, initialization, release or protocol changed after preflight")
            stream = engine.initial_stream(data["iemocap"], opts)
            state["phase"] = "RUNNING"
            durable_json(statefile, state)
        results = {ds: {} for ds in DATASETS}
        for i, (ds, mode) in enumerate(JOBS):
            name = ordered[i]
            folder = inside(paths.runs_root / ds / mode, root)
            resultfile = inside(folder / "result.json", root)
            if name in completed:
                require(sha256_file(resultfile) == state["results"][name], "published result changed: "+name)
                if collecting:
                    results[ds][mode] = engine.read_result(folder, rec, ds, mode)
                continue
            require(not collecting and len(completed) == i, "out-of-order validation job")
            state["pending"] = name
            durable_json(statefile, state)
            print(f"[{i+1}/{len(JOBS)}] {name}", flush=True)
            outcome = engine.fit(folder, ds, mode, data[ds], rec, device, stream, pause=args.stop_after)
            if outcome is None:
                state["phase"] = "PAUSED"
                durable_json(statefile, state)
                return brief(state, rec)
            record_job(state, outcome, ds, mode, diagfile)
            completed.append(name)
            state["results"][name] = sha256_file(resultfile)
            state["pending"] = None
            durable_json(statefile, state)
        check_bound_sources(rec)
        if not collecting:
            state["phase"] = "COMPLETED"
            durable_json(statefile, state)
            return brief(state, rec)
        paths.analysis_root.mkdir(exist_ok=True, parents=True)
        sha = bundle.write(target, rec, results, get(diagfile), get(checksfile), state["review"])
        state.update(phase="ARCHIVED", sha256=sha)
        durable_json(statefile, state)
        return dict(brief(state, rec), archive=str(target), sha256=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "status", "run", "resume", "collect"))
    parser.add_argument("--candidate-head")
    parser.add_argument("--synthetic-dir", type=Path)
    parser.add_argument("--stop-after", type=int, choices=[1])
    args = parser.parse_args()
    try:
        print(json.dumps(workflow(args), indent=2, allow_nan=False))
    except Exception as exc:
        print(f"[STOP] {args.action}: {exc}. Keep all files for review.", flush=True)
        raise


if __name__ == "__main__":
    main()
