"""Run the single registered R3 matrix, or verify its lightweight evidence."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import torch

from scripts.analysis.models.multidag_cl import r3_screen as analysis
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import read_completed
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, train_arm
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    CONFIG, FORMAL_ROOT, ROOT, TASK, BlockedUpdate, Journal, check_bound_sources, durable_json, formal_guard,
    fsync_directory, inside, prepare, require,
)
from scripts.runtime.multidag_cl_r3_screen.runtime import ARMS, rng_digest
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths

GROUP, BATCH = "merc_r3_screen", "merc_r3_screen_001_s2026"


def paths_for(args):
    if args.synthetic_dir is not None:
        tmp = inside(ROOT / "tmp", ROOT)
        base = inside(args.synthetic_dir, tmp)
        require(base != tmp and base.relative_to(tmp).parts[0].startswith("r3_screen_"),
                "synthetic output must use a unique tmp/r3_screen_* directory")
    else:
        formal_guard(args.candidate_head)
        base = inside(ROOT / "outputs", FORMAL_ROOT)
    # One durable owner across every date, not one owner per dated directory.
    owner = inside(base / f".{BATCH}", base)
    paths = resolve_output_paths(output_base=base, experiment_date=args.date,
                                 experiment_group=GROUP, batch_id=BATCH)
    for path in (paths.manifest_root, paths.launcher_log_root, paths.analysis_root, paths.runs_root,
                 paths.review_root, paths.report_root):
        inside(path, base)
    return owner, paths


def append_log(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(path.parent)


def transition(owner, state, phase, *, run_log, **item):
    state["phase"] = phase
    event = {"phase": phase, "utc": datetime.now(timezone.utc).isoformat(), **item}
    state["events"].append(event)
    durable_json(owner / "state.json", state)
    append_log(run_log, event)


def run_path(paths, arm):
    return inside(paths.runs_root / f"{arm}_s2026_{BATCH}", paths.output_base)


def journals(paths, state, prepared):
    result = {}
    started = {event["trajectory"] for event in state["events"] if event["phase"] == "RUNNING"}
    update_floor = {arm: max((event.get("applied", 0) for event in state["events"]
                               if event.get("trajectory") == arm), default=0) for arm in ARMS}
    callback = None if state["synthetic"] else lambda: check_bound_sources(prepared.binding)
    for arm in ARMS:
        try:
            run = run_path(paths, arm)
            for relative in ("checkpoints", "checkpoints/last_model.pt", "checkpoints/best_model.pt",
                             "checkpoints/ema_best.pt", "checkpoints/ema_e30.pt", "checkpoints/ema_deploy_state_dict.pt",
                             "checkpoints/deploy_state_dict.pt", "checkpoints/best_model_weights_only.pt",
                             "result.json", "ema_result.json", "run_identity.json", "progress.json"):
                inside(run / relative, paths.output_base)
            ledger = inside(paths.manifest_root / f"{arm}_updates.json", paths.output_base)
        except (OSError, ValueError) as error:
            raise BlockedUpdate(f"{arm}: run or optimizer ledger path is uncertain: {error}") from error
        identity = {"task": TASK, "batch_id": BATCH, "trajectory": arm,
                    "recipe_sha256": state["binding_sha256"], "date": state["date"]}
        journal = Journal(ledger, identity=identity, limit=len(prepared.receipt["rng_chain"]), source_check=callback)
        if ((run.exists() or arm in started) and not journal.initialized) or len(journal.rows) < update_floor[arm]:
            raise BlockedUpdate(f"{arm}: optimizer ledger is missing or behind the durable batch state")
        result[arm] = journal
    require(sum(len(j.rows) for j in result.values()) <= state["budget"], "durable batch budget exhausted")
    return result


def validate_zero_update_run(run, journal, runtime, epochs):
    if journal.rows or not run.exists():
        return
    # Native train_arm may republish a lone temporary identity and starts at
    # epoch one without Last. Check all existing files even if identity exists.
    try:
        entries = list(run.iterdir())
        require(len(entries) <= 1, "unexpected files in zero-update run")
        if entries:
            identity = entries[0]
            require(identity.name in ("run_identity.json", "run_identity.json.tmp")
                    and identity.is_file() and not identity.is_symlink(), "unexpected files in zero-update run")
            if identity.name == "run_identity.json":
                require(read_json(identity) == _epoch_identity(runtime, epochs), "zero-update run identity differs")
    except (OSError, ValueError) as error:
        raise BlockedUpdate(f"{runtime.trajectory}: zero-update run cannot be resumed: {error}") from error


def execute(owner, paths, state, prepared, *, run_log, stop_after=None, completed_only=False):
    check_bound_sources(prepared.binding)
    receipts, results = journals(paths, state, prepared), {}
    epochs = prepared.binding["epochs"]
    previous_complete = True
    for arm, journal in receipts.items():
        run = run_path(paths, arm)
        if not previous_complete and (journal.rows or run.exists()):
            raise BlockedUpdate("run evidence exists out of trajectory order")
        previous_complete = (run / "result.json").is_file() and (arm != "l0" or (run / "ema_result.json").is_file())
        require(not completed_only or previous_complete, "a completed report is missing; collection is read-only")
    for arm, journal in receipts.items():
        runtime = prepared.runtime(arm, journal)
        require(runtime.initialization == prepared.binding["initialization"]
                and runtime.steps_per_epoch == prepared.binding["steps_per_epoch"], f"{arm} initialization or schedule drift")
        run = run_path(paths, arm)
        journal.reconcile(run / "checkpoints/last_model.pt", runtime)
        validate_zero_update_run(run, journal, runtime, epochs)
        rng = rng_digest(runtime.device)
        if not (run / "result.json").is_file():
            require(not completed_only, "collection cannot start training")
            journal.initialize()
            phase = "RUNNING" if len(journal.rows) < journal.limit else "FINALIZING_ENDPOINTS"
            transition(owner, state, phase, run_log=run_log, trajectory=arm, applied=len(journal.rows))
            with run_log.open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
                try:
                    result = train_arm(runtime, run, epochs=epochs, resume=run.exists(),
                                       stop_after=stop_after)
                finally:
                    stream.flush()
                    os.fsync(stream.fileno())
            if result is None:
                transition(owner, state, "PAUSED_EPOCH_BOUNDARY", run_log=run_log,
                           trajectory=arm, applied=len(journal.rows))
                return None
            rng = prepared.receipt["rng_chain"][-1][1]
        check_bound_sources(prepared.binding)
        require(len(journal.rows) == len(prepared.receipt["rng_chain"]), "complete result lacks applied updates")
        results[arm] = read_completed(runtime, run, epochs=epochs)
        if arm == "l0":
            # A successful Raw export or partial EMA export can both recover from Last.
            result_file = run / "ema_result.json"
            results["ema"] = (analysis.read_ema(runtime, run) if result_file.is_file()
                              else runtime.finalize_ema(run))
        require(rng_digest(runtime.device) == rng, "strict reload or endpoint export changed training RNG")
        transition(owner, state, "TRAJECTORY_COMPLETE", run_log=run_log, trajectory=arm, applied=len(journal.rows))
        del runtime
    return results


def state_summary(state, paths):
    status = dict(state)
    status["trajectories"] = {}
    started = {event["trajectory"] for event in state["events"] if event["phase"] == "RUNNING"}
    for arm in ARMS:
        path = inside(paths.manifest_root / f"{arm}_updates.json", paths.output_base)
        pending = os.path.lexists(path.with_suffix(".json.tmp"))
        try:
            if arm in started and not path.is_file():
                raise FileNotFoundError("started trajectory has no durable optimizer ledger")
            data = read_json(path) if path.is_file() else {"rows": [], "intent": None, "commits": [], "phase": "ZERO"}
            status["trajectories"][arm] = {"applied": len(data["rows"]), "intent": data["intent"],
                                           "committed_epochs": len(data["commits"]), "phase": data["phase"],
                                           "ledger_write_pending": pending}
        except (OSError, ValueError, KeyError, TypeError) as error:
            status["trajectories"][arm] = {"applied": None, "intent": None, "committed_epochs": None,
                                           "phase": "UNREADABLE", "error": str(error), "ledger_write_pending": pending}
    counters = [row["applied"] for row in status["trajectories"].values()]
    status["applied_total"] = None if None in counters else sum(counters)
    return status


def uncertain_updates(paths, state):
    for arm, data in state_summary(state, paths)["trajectories"].items():
        if data["intent"] is not None or data["ledger_write_pending"] or data["phase"] == "UNREADABLE":
            return True
        if data["phase"] == "APPLIED":
            last = run_path(paths, arm) / "checkpoints/last_model.pt"
            if not last.is_file():
                return True
            ledger = paths.manifest_root / f"{arm}_updates.json"
            try:
                commits = read_json(ledger)["commits"]
                previous = commits and sha256_file(last) == commits[-1]["last_sha256"]
            except (OSError, ValueError, KeyError, TypeError):
                return True
            if previous:
                return True  # Last still points at an earlier, already committed epoch.
    return False


def workflow(args, command):
    owner, paths = paths_for(args)
    state_file = owner / "state.json"
    if args.stage == "status":
        state = read_json(state_file)
        require(state["date"] == args.date, f"batch is already bound to {state['date']}")
        validate_hold(state)
        return state_summary(state, paths)
    if args.stage == "preflight":
        owner.mkdir(parents=True, exist_ok=True)
    run_log = inside(paths.launcher_log_root / "runtime.log", paths.output_base)
    with batch_lock(inside(owner / "owner.lock", paths.output_base)):
        state = read_json(state_file) if state_file.is_file() else {
            **HOLD, "task": TASK, "batch_id": BATCH, "date": args.date, "events": [],
            "synthetic": args.synthetic_dir is not None, "budget": 12 if args.synthetic_dir is not None else 630,
            "phase": "NEW", "TRAINING_COMPLETE": "NO", "ANALYSIS_EXPORT": "PENDING",
            "ANALYSIS_BUNDLE": "PENDING", "PLOT_READY": "NO", "TEST": "HOLD",
        }
        validate_hold(state)
        require(state["date"] == args.date and state["synthetic"] == (args.synthetic_dir is not None),
                f"batch owner is already bound to {state['date']} and its original execution mode")
        receipt_path = inside(paths.manifest_root / "preflight.json", paths.output_base)
        design = inside(args.design, ROOT)
        if args.stage == "preflight":
            require(state["phase"] in ("NEW", "PREFLIGHTING", "PREFLIGHT_BLOCKED") and not receipt_path.exists(),
                    "preflight already exists; use the same batch owner")
        elif args.stage == "run":
            require(state["phase"] == "PREFLIGHT_READY", "run accepts a fresh committed preflight; use status or resume")
        else:
            require(receipt_path.is_file() and state.get("binding_sha256") is not None,
                    "a committed preflight is required")
            require(state["phase"] != "BLOCKED_UNCOMMITTED_UPDATE", "uncommitted update requires external adjudication")
        if args.stage in ("analyze", "collect"):
            require(state["TRAINING_COMPLETE"] == "YES" or state["phase"] in ("ANALYSIS_ARCHIVE_PENDING", "COMPLETE"),
                    "analysis and collection require all three committed trajectories")
        if state["phase"] == "COMPLETE" and args.stage in ("analyze", "collect", "resume"):
            package = paths.analysis_root / f"{BATCH}.zip"
            result = analysis.verify(package, expected_sha=state["bundle_sha256"])
            return {**state_summary(state, paths), "bundle": str(package), "verification": result}
        try:
            if args.stage == "preflight":
                require(not any(run_path(paths, arm).exists() for arm in ARMS), "unowned run directory already exists")
                paths.manifest_root.mkdir(parents=True, exist_ok=True)
                transition(owner, state, "PREFLIGHTING", run_log=run_log, command=command)
                prepared = prepare(state["synthetic"], design, probe_at=paths.manifest_root,
                                   candidate_head=args.candidate_head)
                require(3 * len(prepared.receipt["rng_chain"]) == state["budget"], "prepared budget differs")
                durable_json(receipt_path, prepared.receipt)
                state.update(binding_sha256=json_identity(prepared.binding), preflight_sha256=sha256_file(receipt_path))
                transition(owner, state, "PREFLIGHT_READY", run_log=run_log)
                return state_summary(state, paths)
            receipt = read_json(receipt_path)
            validate_hold(receipt)
            require(sha256_file(receipt_path) == state["preflight_sha256"] and receipt["probe"] is not None,
                    "preflight receipt changed or is incomplete")
            transition(owner, state, "VALIDATING", run_log=run_log, command=command)
            prepared = prepare(state["synthetic"], design, candidate_head=args.candidate_head)
            require(json_identity(prepared.binding) == state["binding_sha256"] == json_identity(receipt["binding"]),
                    "HEAD, source closure, configuration, environment, history or sampler drift")
            prepared.receipt = receipt
            results = execute(owner, paths, state, prepared, run_log=run_log, stop_after=args.stop_after,
                              completed_only=args.stage in ("analyze", "collect") or state["TRAINING_COMPLETE"] == "YES")
            if results is None:
                return state_summary(state, paths)
            state["TRAINING_COMPLETE"] = "YES"
            transition(owner, state, "ANALYSIS_ARCHIVE_PENDING", run_log=run_log)
            check_bound_sources(prepared.binding)
            info = analysis.export(paths, state, design, CONFIG, receipt_path, results, batch=BATCH,
                                   collect=args.stage != "analyze", run_log=run_log)
            state.update(info)
            transition(owner, state, "COMPLETE" if info["ANALYSIS_BUNDLE"] == "PASS"
                       else "ANALYSIS_ARCHIVE_PENDING", run_log=run_log)
            return state_summary(state, paths)
        except BaseException as error:
            if args.stage == "preflight":
                phase = "PREFLIGHT_BLOCKED"
            elif isinstance(error, BlockedUpdate):
                phase = "BLOCKED_UNCOMMITTED_UPDATE"
            elif state["TRAINING_COMPLETE"] == "YES":
                phase = "ANALYSIS_ARCHIVE_PENDING"
            else:
                phase = "BLOCKED_UNCOMMITTED_UPDATE" if uncertain_updates(paths, state) else "STOPPED"
            transition(owner, state, phase, run_log=run_log, error=f"{type(error).__name__}: {error}")
            append_log(run_log, {"phase": phase, "traceback": traceback.format_exc()})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("preflight", "run", "status", "resume", "analyze", "collect"):
        stage = commands.add_parser(name)
        stage.add_argument("--date", required=True, help="immutable output date YYYYMMDD")
        stage.add_argument("--synthetic-dir", type=Path, help="explicit CPU fixture in a unique repository tmp/r3_screen_*")
        stage.add_argument("--candidate-head", help="require this full approved candidate HEAD for formal execution")
        if name != "status":
            stage.add_argument("--design", required=True, type=Path)
        stage.set_defaults(stop_after=None)
        if name == "run":
            stage.add_argument("--stop-after", type=int, choices=(1,), help="synthetic-only epoch boundary exercise")
    verifier = commands.add_parser("verify")
    verifier.add_argument("--bundle", required=True, type=Path)
    verifier.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    if args.stage == "verify":
        output = analysis.verify(args.bundle, expected_sha=args.sha256)
    else:
        if args.stop_after is not None and args.synthetic_dir is None:
            parser.error("--stop-after is synthetic-only")
        if args.candidate_head is not None and args.synthetic_dir is not None:
            parser.error("--candidate-head applies to formal execution only")
        if args.stage != "status":
            torch.set_num_threads(1 if args.synthetic_dir is not None else 24)
            os.environ["GIT_OPTIONAL_LOCKS"] = "0"
        interpreter_flags = ["-B"] if sys.dont_write_bytecode else []
        if sys.pycache_prefix is not None:
            interpreter_flags.extend(("-X", f"pycache_prefix={sys.pycache_prefix}"))
        output = workflow(args, [sys.executable, *interpreter_flags, "-m",
                                 "scripts.workflows.benchmarks.run_merc_r3_screen",
                                 *(sys.argv[1:] if argv is None else argv)])
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return output


if __name__ == "__main__":
    main()
