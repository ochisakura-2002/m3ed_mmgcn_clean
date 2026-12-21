"""One single-seed experiment. Collection can never start or repeat training."""

import argparse
from dataclasses import dataclass
from typing import Callable
from contextlib import redirect_stdout
import json
import os
import sys
from pathlib import Path

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import read_completed
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, Journal, durable_json, formal_guard, git_head, inside, require,
)
from scripts.runtime.multidag_cl_role_history import bundle
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources, predictions, prepare
from scripts.runtime.multidag_cl_role_history.runtime import Routing, SEED
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_r3_screen import validate_zero_update_run
from utils.output_paths import resolve_output_paths


BATCH = "role_history_2026"
GROUP = "merc_role_history"
DATE = "20261220"


@dataclass(frozen=True)
class Study:
    group: str
    batch: str
    prefix: str
    prepare: Callable
    trial: Callable
    archive: object
    date: str = DATE

    @staticmethod
    def initialization(receipt, mode):
        return receipt["initialization"]

    @staticmethod
    def read_result(trial, run, epochs):
        return read_completed(trial, run, epochs=epochs)

    @staticmethod
    def initialize_tracking(paths, receipt):
        return None

    @staticmethod
    def completed_iemocap(run, mode, result):
        pass

    def describe(self, paths, receipt):
        return {}

    def additional_runs(self, paths, receipt, *, collecting):
        return {}, 0


ROLE_HISTORY = Study(GROUP, BATCH, "role_history_", prepare, Routing, bundle)


def paths_for(args, study=ROLE_HISTORY):
    if args.synthetic_dir is None:
        require(args.candidate_head and args.candidate_head == git_head(), "pin the exact released commit")
        formal_guard(args.candidate_head)
        base = inside(ROOT / "outputs", ROOT)
    else:
        tmp = inside(ROOT / "tmp", ROOT)
        base = inside(args.synthetic_dir, tmp)
        require(base.parent == tmp and base.name.startswith(study.prefix) and not args.candidate_head,
                f"use a fresh tmp/{study.prefix}* synthetic directory")
    p = resolve_output_paths(output_base=base, experiment_date=study.date, experiment_group=study.group, batch_id=study.batch)
    for directory in (p.manifest_root, p.runs_root, p.launcher_log_root, p.analysis_root):
        inside(directory, base)
    return p


def paths_and_journal(paths, mode, receipt, study=ROLE_HISTORY):
    run = inside(paths.runs_root / f"{mode}_{study.batch}", paths.output_base)
    ledger = inside(paths.manifest_root / f"{mode}.json", paths.output_base)
    if run.exists():
        require(run.is_dir(), "invalid training path")
        for item in run.rglob("*"):
            inside(item, run)
            require(not item.is_symlink(), "unexpected alias in run")
    identity = {"task": study.group, "trajectory": mode, "seed": SEED,
                "recipe_sha256": receipt["binding_sha256"]}
    journal = Journal(ledger, identity=identity, limit=receipt["epochs"] * receipt["steps_per_epoch"],
                      source_check=lambda: check_bound_sources(receipt))
    require(not run.exists() or journal.initialized, "existing run lacks a ledger")
    return run, journal


def read_state(paths):
    manifest = paths.manifest_root
    state_path = inside(manifest / "state.json", paths.output_base)
    receipt_path = inside(manifest / "preflight.json", paths.output_base)
    state = read_json(state_path)
    require(sha256_file(receipt_path) == state["receipt_sha256"], "preflight receipt changed")
    receipt = read_json(receipt_path)
    validate_hold(receipt["hold"])
    require(receipt["head"] == git_head(), "worktree no longer at release")
    return state, receipt


def check_registration(jobs, state):
    order = [mode for mode, _, _ in jobs]
    started, completed = state["started"], state["completed"]
    require(started == order[:len(started)] and completed == started[:len(completed)]
            and len(started) - len(completed) <= 1, "out-of-order batch state")
    for index, (mode, run, journal) in enumerate(jobs):
        if journal.initialized and mode not in started:
            # initialize() is durable before the owner file. Only this zero-step
            # gap can be adopted, and only for the next unstarted trajectory.
            require(index == len(started) == len(completed) and not run.exists()
                    and journal.record["phase"] == "ZERO" and not journal.rows
                    and not journal.record["commits"] and journal.record["intent"] is None,
                    "unregistered ledger")
        require(mode not in started or journal.initialized, "missing update ledger")
        if mode in completed:
            require((run / "result.json").is_file() and len(journal.rows) == journal.limit,
                    "cannot continue without a complete run")


def workflow(args, study=ROLE_HISTORY):
    tiny = args.synthetic_dir is not None
    require(not args.stop_after or (tiny and args.action == "run"), "pause is synthetic-only")
    torch.set_num_threads(1 if tiny else 24)
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    paths = paths_for(args, study)
    if not tiny and args.action != "status":
        torch.cuda.set_per_process_memory_fraction(0.8, 0)
    manifest = paths.manifest_root
    if args.action == "preflight":
        manifest.mkdir(parents=True, exist_ok=True)
    receipt_path = inside(manifest / "preflight.json", paths.output_base)
    state_path = inside(manifest / "state.json", paths.output_base)
    archive = inside(paths.analysis_root / (study.batch + ".zip"), paths.output_base)
    with batch_lock(inside(manifest / "owner.lock", paths.output_base)):
        if args.action == "preflight":
            require(not any(p.name not in ("owner.lock", "preflight.json") for p in manifest.iterdir())
                    and not paths.runs_root.exists() and not archive.exists(),
                    "batch already exists, inspect status instead of starting again")
            _, _, receipt, _ = study.prepare(tiny, git_head(), manifest, qualification=True)
            check_bound_sources(receipt)
            if receipt_path.exists():
                previous = read_json(receipt_path)
                require({k: v for k, v in previous.items() if k != "checks"} ==
                        json.loads(json.dumps({k: v for k, v in receipt.items() if k != "checks"})),
                        "interrupted preflight differs")
                receipt = previous
            else:
                durable_json(receipt_path, receipt)
            tracking = study.initialize_tracking(paths, receipt)
            state = {"phase": "PREFLIGHT_READY", "receipt_sha256": sha256_file(receipt_path),
                     "started": [], "completed": []}
            durable_json(state_path, state)
            return {**state, **receipt["hold"], "head": receipt["head"], "synthetic": tiny,
                    "seed": SEED, "counts": receipt["counts"], "checks": receipt["checks"],
                    **({"best_models": tracking} if tracking is not None else {}),
                    "training_arms": receipt["new"], "planned_updates": len(receipt["new"]) * len(receipt["batches"]),
                    **study.describe(paths, receipt)}
        state, receipt = read_state(paths)
        require(receipt["synthetic"] is tiny, "cannot cross synthetic and formal modes")
        if args.action == "status":
            positions = {}
            for mode in receipt["new"]:
                ledger = inside(manifest / f"{mode}.json", paths.output_base)
                if ledger.is_file():
                    record = read_json(ledger)
                    positions[mode] = {"updates": len(record["rows"]), "phase": record["phase"],
                                       "intent": record["intent"], "epochs": len(record["commits"])}
            return {**state, "positions": positions, **study.describe(paths, receipt)}
        if state["phase"] == "ARCHIVED":
            require(args.action == "collect", "archived experiment cannot train")
            return study.archive.verify(archive, state["sha256"])
        allowed = {"run": ("PREFLIGHT_READY",), "resume": ("RUNNING", "PAUSED"),
                   "collect": ("TRAINING_COMPLETE",)}
        require(state["phase"] in allowed[args.action], f"cannot {args.action} in {state['phase']}")
        datasets, options, live, rows = study.prepare(tiny, git_head(), manifest, qualification=False)
        require(live["binding_sha256"] == receipt["binding_sha256"], "live assets or methods changed")
        check_bound_sources(receipt)
        study.initialize_tracking(paths, receipt)
        collecting = args.action == "collect"
        epochs = receipt["epochs"]
        results, ledgers = {}, {}
        jobs = [(mode, *paths_and_journal(paths, mode, receipt, study)) for mode in receipt["new"]]
        check_registration(jobs, state)
        require(not collecting or state["completed"] == receipt["new"], "collection requires all runs")
        for mode, run, journal in jobs:
            trial = study.trial(datasets, mode, **options, journal=journal)
            require(trial.initialization == study.initialization(receipt, mode), "initialization changed")
            journal.reconcile(run / "checkpoints/last_model.pt", trial)
            validate_zero_update_run(run, journal, trial, epochs)
            if not (run / "result.json").is_file():
                require(not collecting, "archive cannot launch a training job")
                if mode not in state["started"]:
                    journal.initialize()
                    state["started"].append(mode)
                state["phase"] = "RUNNING"
                durable_json(state_path, state)
                print(f"Training {mode}, seed {SEED}, committed updates {len(journal.rows)}", flush=True)
                paths.launcher_log_root.mkdir(parents=True, exist_ok=True)
                log = inside(paths.launcher_log_root / f"{mode}.log", paths.output_base)
                # train_arm redirects stdout into a persistent file. Also send the
                # committed epoch scores to the caller's original terminal.
                trial.progress_stream = sys.stdout
                with log.open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
                    result = train_arm(trial, run, epochs=epochs, resume=run.exists(), stop_after=args.stop_after)
                if result is None:
                    state.update(phase="PAUSED")
                    durable_json(state_path, state)
                    return state
            require(len(journal.rows) == journal.limit, "incomplete committed schedule")
            result = study.read_result(trial, run, epochs)
            validate_tape(result, receipt["tape"])
            study.completed_iemocap(run, mode, result)
            if mode not in state["completed"]:
                state["completed"].append(mode)
                durable_json(state_path, state)
            results[mode], ledgers[mode] = result, journal.record
            rows.extend(predictions(mode, result["best_epoch"], epochs, result["Best"]["predictions"],
                                    result["E30"]["predictions"]))
            del trial
        check_bound_sources(receipt)
        extras, additional = study.additional_runs(paths, receipt, collecting=collecting)
        if extras:
            check_bound_sources(receipt)
        if not collecting:
            state["phase"] = "TRAINING_COMPLETE"
            durable_json(state_path, state)
            return {**state, "updates": sum(len(j.rows) for _, _, j in jobs) + additional,
                    **receipt["hold"], **study.describe(paths, receipt)}
        paths.analysis_root.mkdir(parents=True, exist_ok=True)
        result = study.archive.collect(paths.analysis_root, receipt=receipt, runs=results, ledgers=ledgers,
                                       rows=rows, **extras)
        verified = study.archive.verify(archive, result["sha256"])
        state.update(phase="ARCHIVED", sha256=result["sha256"])
        durable_json(state_path, state)
        return verified


def main(argv=None, *, study=ROLE_HISTORY):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "resume", "collect", "status"))
    parser.add_argument("--candidate-head")
    parser.add_argument("--synthetic-dir", type=Path)
    parser.add_argument("--stop-after", type=int, choices=[1])
    args = parser.parse_args(argv)
    print(json.dumps(workflow(args, study), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
