"""Separate Protocol A arm transactions with authorized real inputs and synthetic rehearsal."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
import sys
from time import perf_counter, time, time_ns

import torch

from models.experimental.v2_ahr.folded import SCHEMA as FOLDED_SCHEMA
from models.experimental.v2_ahr.model import MODES
from scripts.analysis.models.multidag_cl import v2_ahr_protocol_a as analysis
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, train_arm
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import (
    ASSETS, EPOCHS, TARGETS, UPDATES, baseline_reference, config, config_path, prepare,
)
from scripts.runtime.multidag_cl_v2_ahr import best_online, folded_target, target_receipt, v100
from scripts.runtime.multidag_cl_v2_ahr.reference import MANIFEST, decode, digest, exact, freeze
from scripts.runtime.multidag_cl_v2_ahr.spec import CALENDARS, HEAD, ROOT
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_v2_ahr import atomic, checked, monitor, read
from scripts.workflows.benchmarks.run_merc_v2_r03 import git, history
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import profile_shape
from utils.output_paths import resolve_output_paths

TASK = "MERC-AHR-SOL-001"
GROUP = "merc_v2_ahr"
GUARD = ROOT / "scripts/dev/check_workstream.py"
PARENT_CLOSURE = "docs/research/merc_v2_ahr/sol_001_fix_01/SOURCE_CLOSURE.json"
PARENT_CLOSURE_LF_SHA = "c985476b07ecdd4f2de2e8e4453d924a4965bb463b7a12398686a410dcbe023e"
FOLD_SOURCE_DELTA = {
    "models/experimental/v2_ahr/folded.py",
    "scripts/runtime/multidag_cl_v2_ahr/folded_evidence.py",
    "scripts/runtime/multidag_cl_v2_ahr/folded_target.py",
    "scripts/runtime/multidag_cl_v2_ahr/best_online.py",
    "scripts/runtime/multidag_cl_v2_ahr/target_receipt.py",
    "scripts/runtime/multidag_cl_v2_ahr/v100.py",
    "scripts/workflows/benchmarks/run_merc_ahr_protocol_a.py",
}
ACTIONS = ("plan", "preflight", "status", "run", "resume-training", "analyze", "resume-analysis", "collect", "verify",
           "best-online")
TARGET_ACTIONS = ("preflight", "run", "resume-training", "best-online")
CHECKPOINTS = {"best_model.pt", "last_model.pt", "deploy_state_dict.pt"}
CORE_SECONDS, A1_SECONDS, REPLAY_UPDATES = 40 * 3600, 2 * 3600, 210


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--batch-id", required=True, help="shared batch identifier, unique per experiment date")
    p.add_argument("--experiment-date", required=True)
    p.add_argument("--arm", choices=MODES)
    p.add_argument("--synthetic", action="store_true", help="use the independent CPU fixture and namespace")
    p.add_argument("--approved-head")
    p.add_argument("--approval-file", type=Path)
    p.add_argument("--approval-sha")
    p.add_argument("--preflight-sha")
    p.add_argument("--journal-sha")
    p.add_argument("--result-sha")
    p.add_argument("--target-receipt-sha", help="SHA of this date and batch's full V100 qualification.json")
    p.add_argument("--accept-raw-warning", action="store_true")
    p.add_argument("--arm-gpu-seconds", type=int, help="reviewer-allocated arm GPU budget")
    p.add_argument("--batch-gpu-seconds", type=int, help="reviewer-allocated remaining GPU budget for this batch")
    p.add_argument("--best-sha", help="approved committed Best checkpoint SHA")
    p.add_argument("--data-sha", help="data identity SHA returned by the arm preflight")
    p.add_argument("--stop-after", type=int, choices=(1, 2), help="synthetic interruption rehearsal only")
    args = p.parse_args(argv)
    if args.action not in ("plan", "status") and args.arm is None:
        p.error("each transaction requires its own explicit --arm")
    if args.stop_after is not None and (not args.synthetic or args.action != "run"):
        p.error("--stop-after is valid only for synthetic run")
    if args.synthetic and args.action == "best-online":
        p.error("best-online is a separately approved formal Dev action")
    for name, path in ASSETS.items():
        setattr(args, name, ROOT / path)
    return args


def run_id(batch, arm):
    return f"{batch}_{arm.lower()}_s100"


def paths_for(args, arm):
    return resolve_output_paths(output_base="tmp/MERC-AHR-SOL-001" if args.synthetic else "outputs",
                                experiment_date=args.experiment_date, experiment_group=GROUP,
                                batch_id=args.batch_id, run_id=run_id(args.batch_id, arm))


def plan(args):
    paths = paths_for(args, "AHR")
    return {"task": TASK, "batch": args.batch_id, "date": paths.experiment_date, "seed": 100,
            "scope": "SYNTHETIC_ONLY" if args.synthetic else "PROTOCOL_A_TRAIN_DEV",
            "sequence": list(MODES), "gpu_concurrency": 1, "automatic_launch": False,
            "arms": {arm: {"config": config(arm), "config_path": config_path(arm).as_posix(),
                           "config_sha": sha256_file(ROOT / config_path(arm)), "run": run_id(args.batch_id, arm)}
                     for arm in MODES},
            "proposed_formal_budget": {"epochs_each": EPOCHS, "updates_each": UPDATES, "targets_each": TARGETS,
                                       "updates_batch": 3 * UPDATES, "targets_batch": 3 * TARGETS,
                                       "original_A1_initial_updates": UPDATES, "original_C1_conditional_updates": 2 * UPDATES,
                                       "advance_if_approved_updates": 2 * UPDATES, "advance_if_approved_targets": 2 * TARGETS},
            "dependencies": ["approved per-arm receipts", "batch-bound V100 target receipt", "frozen V1 certificates and seed100 tape",
                             "manual GPT review of proposed C1 advance", "single-card serial resource allocation"],
            "authorization": "PENDING", **HOLD}


def source_inventory():
    """The reviewed parent closure plus the fold, independent of launcher and import timing."""
    raw = (ROOT / PARENT_CLOSURE).read_bytes()
    exact(digest(raw.replace(b"\r\n", b"\n")), PARENT_CLOSURE_LF_SHA)
    parent = decode(raw)
    paths = (set(parent["base_files"]) |
             {name for name in parent["cumulative_ahr_source"] if not name.startswith("tests/")} |
             FOLD_SOURCE_DELTA | {PARENT_CLOSURE, MANIFEST, GUARD.relative_to(ROOT).as_posix()})
    return {name: sha256_file(ROOT / name) for name in sorted(paths)}


def binding(args, batch, run):
    head = git("rev-parse", "HEAD")
    frozen = freeze(synthetic=args.synthetic)
    files = source_inventory()
    if not args.synthetic:
        parent_head = folded_target.PARENT["head"]
        if (head != args.approved_head or not re.fullmatch("[0-9a-f]{40}", head)
                or subprocess.run(["git", "--no-optional-locks", "merge-base", "--is-ancestor", HEAD, head],
                                  cwd=ROOT, check=False).returncode
                or head == parent_head
                or subprocess.run(["git", "--no-optional-locks", "merge-base", "--is-ancestor", parent_head, head],
                                  cwd=ROOT, check=False).returncode
                or git("diff", "--name-only", parent_head, head, "--", *sorted(set(files) - FOLD_SOURCE_DELTA))
                or set(git("ls-files", "--", *files).splitlines()) != set(files)
                or git("diff", "--name-only", "HEAD", "--", *files)):
            raise ValueError("execution requires approved full HEAD, committed AHR files and frozen V1 sources")
        subprocess.run([sys.executable, "-B", str(GUARD), "multidag",], check=True, cwd=ROOT, stdout=sys.stderr)
    return {"task": TASK, "plan_sha": json_identity(batch), "scope": batch["scope"], "head": head,
            **({"deployment_gate": FOLDED_SCHEMA} if not args.synthetic else {}),
            "config": batch["arms"][args.arm]["config"], "sources": files, "frozen": frozen,
            "run": run.name, "synthetic_only": args.synthetic,
            "environment": {"python": ".".join(map(str, sys.version_info[:3])), "torch": str(torch.__version__),
                            "threads": torch.get_num_threads(), "platform": sys.platform}, **HOLD}


def approve(args, batch):
    """Reject before opening any historical path. The SHA is supplied by the reviewer."""
    if args.synthetic:
        if (args.approval_file is not None or args.approval_sha is not None or args.target_receipt_sha
                or args.best_sha or args.data_sha or args.accept_raw_warning
                or args.arm_gpu_seconds is not None or args.batch_gpu_seconds is not None):
            raise ValueError("formal approval cannot be applied to a synthetic arm")
        return "SYNTHETIC_ONLY"
    if (args.approval_file is None or not args.approval_sha
            or not re.fullmatch("[0-9a-f]{40}", args.approved_head or "")):
        raise ValueError("independent stage-specific approval file, SHA and approved full HEAD required")
    raw = args.approval_file.read_bytes()
    exact(digest(raw), args.approval_sha)
    expected = {"schema": "ahr_external_approval_v2", "task": TASK, "action": args.action,
                "head": args.approved_head, "plan_sha": json_identity(batch), "batch": args.batch_id,
                "date": args.experiment_date, "arm": args.arm, "seed": 100, "scope": batch["scope"],
                "preflight_sha": args.preflight_sha, "result_sha": args.result_sha,
                "journal_sha": args.journal_sha, "target_receipt_sha": args.target_receipt_sha,
                "accept_raw_warning": args.accept_raw_warning, "arm_gpu_seconds": args.arm_gpu_seconds,
                "batch_gpu_seconds": args.batch_gpu_seconds, "best_sha": args.best_sha, "data_sha": args.data_sha, **HOLD}
    if json_identity(decode(raw)) != json_identity(expected):
        raise ValueError("approval does not bind this action, arm, HEAD and batch receipts")
    if args.action in TARGET_ACTIONS:
        if not re.fullmatch("[0-9a-f]{64}", args.target_receipt_sha or ""):
            raise ValueError("formal GPU action requires a batch-bound target receipt SHA")
        arm_limit = A1_SECONDS if args.arm == "AHR" and args.action != "best-online" else CORE_SECONDS
        if (not 0 < (args.arm_gpu_seconds or 0) <= arm_limit
                or not args.arm_gpu_seconds <= (args.batch_gpu_seconds or 0) <= CORE_SECONDS):
            raise ValueError("explicit approved arm and remaining batch GPU budget required")
    if args.action == "best-online" and any(not re.fullmatch("[0-9a-f]{64}", sha or "")
                                           for sha in (args.best_sha, args.data_sha)):
        raise ValueError("Best online approval requires the Best and data identity SHAs")
    return args.approval_sha


def live_storage(device, directory, free_gpu_required, disk_estimate):
    free, _ = torch.cuda.mem_get_info(device)
    disk = disk_usage(directory).free
    required_disk = (6 * disk_estimate + 4) // 5
    if free < free_gpu_required or disk < required_disk:
        raise ValueError("live GPU headroom or output disk (20% margin) is insufficient")
    return {"gpu_free_bytes": free, "gpu_required_free_bytes": free_gpu_required,
            "disk_free_bytes": disk, "disk_estimate_bytes": disk_estimate, "disk_required_free_bytes": required_disk}


def training_preflight(runtime, cert, target, args, directory):
    record = cert["structure"]
    length = max(128, record["max_train_length"], record["max_dev_length"])
    with torch.random.fork_rng(devices=[runtime.device.index]):
        profile = profile_shape(runtime, [length] * 16)
    if profile["optimizer_updates"] or not profile["resource_pass"]:
        raise ValueError("worst-case synthetic training shape failed the registered headroom contract")
    card = target["arms"][args.arm]["resource"]
    required = max(card["required_free_bytes"], profile["estimated_required_bytes"])
    # Last may embed Best. Reserve four full training envelopes, a deployment,
    # and a separate metadata/analysis allocation before applying the 20% margin.
    disk_estimate = 4 * (9 * runtime.parameter_count * 4) + 4 * runtime.deployment_parameter_count + (64 << 20)
    memory = live_storage(runtime.device, directory, required, disk_estimate)
    training = profile["forward_seconds"] + profile["backward_seconds"]
    evaluation = profile["evaluation_seconds"]
    # Full-batch bound for 210 updates, 30*(7 Fit + 2 Dev), and 2*2 endpoint evals.
    # An additional training pass per update reserves time for AdamW, transfers and diagnostics.
    estimate = 2 * UPDATES * max(training, card["forward_backward_seconds"]) + (9 * EPOCHS + 4) * evaluation
    if estimate >= args.arm_gpu_seconds:
        raise ValueError("estimated full arm work exceeds its approved GPU budget")
    return {"shape_probe": profile, "storage": memory, "estimated_gpu_seconds": estimate,
            "arm_gpu_seconds": args.arm_gpu_seconds, "batch_gpu_seconds": args.batch_gpu_seconds}


def elapsed_gpu(state):
    started = state.get("gpu_window_started")
    return state.get("gpu_seconds", 0) + (max(0, time() - started) if started is not None else 0)


def batch_spend(directory):
    seconds, replay = 0., 0
    for arm in MODES:
        path = directory.parent / arm.lower()
        state = status(path)
        seconds += elapsed_gpu(state) + state.get("best_online_gpu_seconds", 0)
        journal = path / "journal.json"
        if journal.is_file():
            value = read(journal)
            replay += value["executed"] - value["completed"]
    return seconds, replay


def status(paths):
    state = paths / "state.json"
    if not state.is_file():
        return {"status": "NO_COMMITTED_STATE" if paths.exists() else "ABSENT"}
    value = read(state)
    validate_hold(value)
    return value


def owned(path):
    checked(path)
    return path.exists() or path.is_symlink()


def checked_result(run, desc, tape, directory):
    result = read(run / "result.json")
    recipe = desc["recipe"]
    if (read(run / "run_identity.json") != recipe or result["experiment"] != recipe["runtime"]["experiment"]
            or result["initialization"] != recipe["initialization"] or set(result["checkpoints"]) != CHECKPOINTS):
        raise ValueError("committed result identity differs")
    for name, expected in result["checkpoints"].items():
        path = run / "checkpoints" / name
        exact(sha256_file(path), expected)
        if result["checkpoint_paths"][name] != path.as_posix():
            raise ValueError("checkpoint path differs")
    log = read(directory / "journal.json")
    chain = log["chain"]
    if (len(chain) != recipe["expected_epochs"] or log["completed"] != result["optimizer_steps"]
            or log["executed"] != log["completed"] + sum(log["rollbacks"])
            or chain[-1]["sha"] != result["checkpoints"]["last_model.pt"]):
        raise ValueError("commit/update journal differs")
    for i, link in enumerate(chain):
        if link["epoch"] != i + 1 or link["previous"] != (digest(analysis.encode(chain[i-1])) if i else None):
            raise ValueError("broken epoch predecessor chain")
    analysis.result_tables(result, tape, desc)


def descriptor(runtime, tape, cert, bind):
    epoch = CALENDARS["tiny"][2] if bind["synthetic_only"] else EPOCHS
    return {"binding": bind, "tape_sha": digest(analysis.encode(tape)), "recipe": _epoch_identity(runtime, epoch),
            "certificate": cert}


def execute_arm(args, batch, directory, run, destination, authorization):
    action = args.action
    if not args.synthetic:
        torch.set_num_threads(24)
    bind = binding(args, batch, run)
    target = None
    if not args.synthetic and action in TARGET_ACTIONS:
        device, environment = v100.target_environment()
        target = target_receipt.certify(args, bind, environment, args.accept_raw_warning)
    descriptor_path, tape_path, state_path = (directory / n for n in ("descriptor.json", "sampler_tape.json", "state.json"))
    result_path, journal_path = run / "result.json", directory / "journal.json"

    def commit(value, **fields):
        record = {**value, **HOLD, **fields}
        atomic(state_path, record)
        return record

    if action == "preflight":
        started = perf_counter()
        runtime, tape, cert = prepare(bind, args, verify_weights=not args.synthetic)
        target_fields = {}
        if target is not None:
            profile = training_preflight(runtime, cert, target, args, directory)
            if perf_counter() - started + batch_spend(directory)[0] + profile["estimated_gpu_seconds"] >= args.batch_gpu_seconds:
                raise ValueError("estimated work exceeds the approved remaining batch GPU budget")
            cert.update(target_gpu=target, training_resources=profile)
            target_fields = {"target_receipt_sha": target["sha256"], "target_raw_status": target["raw_status"],
                             "data_sha": json_identity(runtime.data_identity), "gpu_seconds": perf_counter() - started}
        desc = descriptor(runtime, tape, cert, bind)
        atomic(tape_path, tape)
        atomic(descriptor_path, desc)
        return commit({}, status="PREFLIGHT_SYNTHETIC_ONLY" if args.synthetic else "STRUCTURE_PREFLIGHT_PASS",
                      arm=args.arm, run=run.name, preflight_sha=sha256_file(descriptor_path),
                      authorization=authorization, real_updates=0, real_forwards=0,
                      formal_best_online="REMOTE_REQUIRED", **target_fields)
    exact(sha256_file(descriptor_path), args.preflight_sha or "")
    desc, tape, previous = read(descriptor_path), read(tape_path), status(directory)
    exact(sha256_file(tape_path), desc["tape_sha"])
    if json_identity(desc["binding"]) != json_identity(bind):
        raise ValueError("source, arm, batch or environment changed after preflight")
    if target is not None and (desc["certificate"].get("target_gpu") != target
                               or previous.get("target_receipt_sha") != target["sha256"]):
        raise ValueError("target V100 receipt differs from the approved arm preflight")
    base = {**previous, "authorization": authorization}
    if action in ("run", "resume-training"):
        resume = action == "resume-training"
        stages = ("TRAINING", "PAUSED", "INTERRUPTED") if resume else (
            "PREFLIGHT_SYNTHETIC_ONLY", "STRUCTURE_PREFLIGHT_PASS")
        if previous["status"] not in stages or run.exists() != resume or result_path.exists():
            raise ValueError("run phase or output collision")
        last_complete = 0
        if resume:
            exact(sha256_file(journal_path), args.journal_sha or "")
            last_complete = read(journal_path)["completed"]
        spent, start, window = 0., perf_counter(), None
        if target is not None:
            resource = desc["certificate"]["training_resources"]
            storage = resource["storage"]
            if (args.arm_gpu_seconds != resource["arm_gpu_seconds"] or args.batch_gpu_seconds != resource["batch_gpu_seconds"]):
                raise ValueError("approved GPU budget changed since structure preflight")
            total_spent, replay = batch_spend(directory)
            if replay > REPLAY_UPDATES:
                raise ValueError("shared 210-update failure reserve exhausted")
            live_storage(device, directory, storage["gpu_required_free_bytes"], storage["disk_estimate_bytes"])
            spent = elapsed_gpu(previous)
            window = min(args.arm_gpu_seconds - spent, args.batch_gpu_seconds - total_spent)
            estimate_remaining = resource["estimated_gpu_seconds"] * (UPDATES - last_complete) / UPDATES
            if not 0 <= estimate_remaining < window:
                raise ValueError("remaining arm work exceeds the approved GPU time")
        runtime, actual_tape, cert = prepare(bind, args, verify_weights=False)
        rebuilt = descriptor(runtime, actual_tape, cert, bind)
        keys = ("binding", "tape_sha", "recipe")
        if (any(json_identity(rebuilt[k]) != json_identity(desc[k]) for k in keys)
                or any(json_identity(cert[k]) != json_identity(desc["certificate"][k]) for k in cert)):
            raise ValueError("runtime or historical inputs differ from preflight")
        log = monitor(runtime, directory, run, resume)
        observed_update = runtime.train_step
        def within_budget():
            if window is not None and perf_counter() - start >= window:
                raise TimeoutError("approved arm or batch GPU time exhausted")
        def update(batch):
            within_budget()
            if target is not None and replay + log["executed"] - log["completed"] - sum(log["rollbacks"]) >= REPLAY_UPDATES:
                raise TimeoutError("remaining shared fault reserve cannot cover another in-flight update")
            return runtime.paired_update(batch, observed_update)
        runtime.train_step = update
        if target is not None:
            original_evaluate = runtime.evaluate
            def evaluate(*args, **kwargs):
                within_budget()
                return original_evaluate(*args, **kwargs)
            runtime.evaluate = evaluate
            base.update(gpu_seconds=spent, gpu_window_started=time() - (perf_counter() - start))
        commit(base, status="TRAINING")
        try:
            train_arm(runtime, run, epochs=desc["recipe"]["expected_epochs"], resume=resume, stop_after=args.stop_after)
            within_budget()
            fields = {k: log[k] for k in ("completed", "executed", "exposures", "rollbacks")}
            if target is not None:
                fields.update(gpu_seconds=spent + perf_counter() - start, gpu_window_started=None)
            fields["journal_sha"] = sha256_file(journal_path)
            if args.stop_after is not None:
                return commit(base, status="PAUSED", **fields)
            checked_result(run, desc, tape, directory)
            return commit(base, status="TRAINING_COMMITTED", result_sha=sha256_file(result_path), **fields)
        except BaseException as exc:
            cost = {"gpu_seconds": spent + perf_counter() - start, "gpu_window_started": None} if target is not None else {}
            commit(base, status="INVALID" if result_path.exists() or isinstance(exc, ValueError) else "INTERRUPTED",
                   journal_sha=sha256_file(journal_path), executed=log["executed"], completed=log["completed"], **cost)
            raise

    exact(sha256_file(result_path), args.result_sha or "")
    exact(previous["result_sha"], args.result_sha)
    exact(sha256_file(journal_path), previous["journal_sha"])
    if action == "best-online":
        exact(json_identity(desc["recipe"]["runtime"]["data_identity"]), args.data_sha or "")
        result = read(result_path)
        exact(result["checkpoints"]["best_model.pt"], args.best_sha or "")
        if previous["status"] not in ("TRAINING_COMMITTED", "PUBLISHED", "ANALYSIS_FAILED"):
            raise ValueError("Best online requires a committed formal training result")
        evidence = paths_for(args, args.arm).review_root / args.arm.lower() / "best_online.json"
        if owned(evidence):
            raise FileExistsError("formal Best online evidence already exists")
        if batch_spend(directory)[0] + args.arm_gpu_seconds > args.batch_gpu_seconds:
            raise ValueError("Best online allocation exceeds the remaining batch GPU budget")
        checked_result(run, desc, tape, directory)
        evidence.parent.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        def within_best_budget():
            if perf_counter() - started >= args.arm_gpu_seconds:
                raise TimeoutError("approved Best online GPU time exhausted")
        folded_artifact = evidence.with_name("best.folded.pt")
        extra = {}
        if args.arm == "AHR" and bind.get("deployment_gate") == FOLDED_SCHEMA:
            if owned(folded_artifact):
                raise FileExistsError("formal Best folded artifact already exists")
            extra["folded_artifact"] = folded_artifact
        try:
            review = best_online.certify_best(args, bind, desc, result, run, tape, environment, within_best_budget,
                                             **extra)
        except BaseException as exc:
            commit(previous, formal_best_online="REMOTE_REQUIRED" if isinstance(exc, FileNotFoundError) else "BEST_ONLINE_HOLD",
                   best_online_gpu_seconds=previous.get("best_online_gpu_seconds", 0) + perf_counter() - started)
            raise
        elapsed = perf_counter() - started
        if elapsed > args.arm_gpu_seconds:
            review.update(status="BEST_ONLINE_HOLD", budget="EXCEEDED")
        atomic(evidence, {**review, **HOLD, "authorization": authorization, "gpu_seconds": elapsed})
        sealed = {"status": review["status"], "sha256": sha256_file(evidence),
                  "path": evidence.as_posix(), **HOLD}
        commit(previous, formal_best_online=review["status"], best_online_receipt=sealed,
               best_online_gpu_seconds=previous.get("best_online_gpu_seconds", 0) + elapsed)
        return sealed
    checked_result(run, desc, tape, directory)
    if action in ("analyze", "resume-analysis"):
        allowed = ("TRAINING_COMMITTED",) if action == "analyze" else ("ANALYSIS_FAILED", "ANALYZING")
        if previous["status"] not in allowed:
            raise ValueError("analysis stage cannot overwrite evidence")
        commit(base, status="ANALYZING")
        try:
            if not destination.exists():
                baseline = None if args.synthetic else baseline_reference(history(args))
                if baseline is not None:
                    exact(json_identity(baseline), desc["certificate"]["v1_analysis_reference_sha256"])
                raw, names = analysis.build(result_path.read_bytes(), desc, tape, baseline)
                temporary = destination.with_name(destination.name + f".{time_ns()}.part")
                temporary.mkdir(parents=True, exist_ok=False)
                (temporary / "bundle.zip").write_bytes(raw)
                seal = {"sha": digest(raw), "names": names}
                atomic(temporary / "seal.json", seal)
                analysis.verify(raw, seal["sha"], names, args.result_sha, args.preflight_sha)
                temporary.rename(destination)
            seal = read(destination / "seal.json")
            analysis.verify((destination / "bundle.zip").read_bytes(), seal["sha"], seal["names"],
                            args.result_sha, args.preflight_sha)
            return commit(base, status="PUBLISHED", archive_sha=seal["sha"], analysis_updates=0,
                          archive=(destination / "bundle.zip").as_posix())
        except BaseException:
            commit(base, status="ANALYSIS_FAILED")
            raise
    if previous["status"] != "PUBLISHED":
        raise ValueError("published analysis required")
    seal = read(destination / "seal.json")
    exact(seal["sha"], previous["archive_sha"])
    analysis.verify((destination / "bundle.zip").read_bytes(), seal["sha"], seal["names"],
                    args.result_sha, args.preflight_sha)
    return {"status": action.upper() + "_OK", "path": previous["archive"], "sha": seal["sha"],
            "updates": 0, **HOLD}


def execute(args):
    batch = plan(args)
    if args.action == "plan":
        return {"status": "PLANNED_ONLY", "plan_sha": json_identity(batch), "plan": batch}
    if args.action == "status":
        arms = (args.arm,) if args.arm else MODES
        state = {}
        for arm in arms:
            arm_dir = paths_for(args, arm).manifest_root / arm.lower()
            owned(arm_dir)
            state[arm] = status(arm_dir)
        return {"status": "READ_ONLY", "plan_sha": json_identity(batch), "arms": state, **HOLD}
    authorization = approve(args, batch)
    if not args.synthetic and not sys.platform.startswith("linux"):
        raise FileNotFoundError("Protocol A real actions require the registered Ubuntu V100 workspace")
    paths = paths_for(args, args.arm)
    directory = paths.manifest_root / args.arm.lower()
    target = paths.analysis_root / args.arm.lower()
    run = paths.run_root
    with ExitStack() as locks:
        # Same arm always takes its own lock. Real CUDA work also shares one GPU lock.
        if not args.synthetic and args.action in TARGET_ACTIONS:
            lock_path = v100.TARGET_ROOT / ".gpu.lock"
            owned(lock_path.relative_to(ROOT))
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            locks.enter_context(batch_lock(lock_path))
        occupied = [owned(p) for p in (directory, run, target)]
        if args.action == "preflight":
            if any(occupied):
                raise FileExistsError("arm namespace already occupied")
            directory.mkdir(parents=True, exist_ok=False)
        elif not occupied[0]:
            raise FileNotFoundError("arm has no preflight transaction")
        if args.synthetic:
            torch.set_num_threads(1)
        locks.enter_context(batch_lock(directory / ".lock", readonly=args.action in ("collect", "verify")))
        try:
            return execute_arm(args, batch, directory, run, target, authorization)
        except BaseException as exc:
            if args.action not in ("collect", "verify"):
                atomic(directory / f"failure-{time_ns()}.json", {"action": args.action, "type": type(exc).__name__,
                       "detail": str(exc), "authorization": authorization, **HOLD})
                if args.action == "preflight":
                    state = "REMOTE_REQUIRED" if isinstance(exc, FileNotFoundError) and not args.synthetic else "PREFLIGHT_FAILED"
                    atomic(directory / "state.json", {"status": state, "arm": args.arm, "detail": str(exc), **HOLD})
            raise


def main(argv=None):
    args = arguments(argv)
    try:
        result = execute(args)
        print(json.dumps(result, allow_nan=False))
        if result["status"] == "REMOTE_REQUIRED":
            return 3
        return 2 if result["status"] == "BEST_ONLINE_HOLD" else 0
    except (Exception, KeyboardInterrupt) as exc:
        state = "REMOTE_REQUIRED" if isinstance(exc, FileNotFoundError) and not args.synthetic else "REJECTED"
        print(json.dumps({"status": state, "action": args.action, "arm": args.arm, "detail": str(exc)}), file=sys.stderr)
        return 3 if state == "REMOTE_REQUIRED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
