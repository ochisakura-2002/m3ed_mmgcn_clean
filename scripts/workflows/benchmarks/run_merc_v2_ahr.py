"""Synthetic-only transactions. This entry point has no real-data or remote option."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import time_ns

import numpy as np
import torch
from scripts.analysis.models.multidag_cl import v2_ahr_analysis as analysis
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_e1.runtime import train_arm, _epoch_identity
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_v2_ahr.reference import digest, decode, exact, freeze
from scripts.runtime.multidag_cl_v2_ahr.runtime import make_runtime
from scripts.runtime.multidag_cl_v2_ahr.spec import ARMS, CALENDARS, HEAD, ROOT, configuration

HOME = Path("tmp/MERC-AHR-S00-01/batches")
AUTH = {"preflight": "preflight", "run": "training", "resume-training": "training",
        "analyze": "analysis", "resume-analysis": "analysis", "replot": "analysis"}
ACTIONS = ("plan", "preflight", "run", "status", "resume-training", "analyze", "resume-analysis",
           "collect", "verify", "replot")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--batch-id", required=True, help="new lowercase synthetic namespace")
    p.add_argument("--synthetic", action="store_true", required=True)
    p.add_argument("--arm", choices=ARMS, default="OFF", help="explicit synthetic arm")
    p.add_argument("--profile", choices=CALENDARS, default="tiny")
    p.add_argument("--authorize", choices=("preflight", "training", "analysis"))
    p.add_argument("--receipt", help="external preflight descriptor SHA256")
    p.add_argument("--resume-sha", help="independently retained journal SHA256 required for training restart")
    p.add_argument("--result-sha", help="committed result SHA256 for zero-update operations")
    return p


def read(path):
    return decode(path.read_bytes())


def atomic(path, value):
    tmp = path.with_suffix("." + str(time_ns()) + ".part")
    with tmp.open("xb") as f:
        f.write(analysis.encode(value))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


@contextmanager
def lock(directory):
    token = directory / ".lock"
    with token.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        token.unlink()


def checked(directory):
    if Path.cwd().resolve() != ROOT or (directory.resolve() != ROOT / directory
                                        or directory.is_reserved()):
        raise ValueError("run at the project root in an isolated batch")
    if directory.exists():
        for path in directory.rglob("*"):
            if (path.is_symlink() or path.resolve() != ROOT / path
                    or (path.is_file() and path.stat().st_nlink != 1)):
                raise ValueError("links forbidden")


def identity(args):
    head = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], text=True).strip()
    if head != HEAD:
        raise ValueError("unapproved base HEAD")
    return {**HOLD, "batch_id": args.batch_id, "config": configuration(args.arm),
            "head": head, "profile": args.profile, "source": freeze(synthetic=True),
            "env": {"torch": str(torch.__version__), "python": platform.python_version(),
                    "numpy": np.__version__, "platform": platform.system(), "device": "cpu",
                    "threads": torch.get_num_threads()}, "synthetic_only": True}


def prepare(args, binding):
    runtime = make_runtime(args.arm, args.profile, synthetic_only=True, binding=digest(analysis.encode(binding)))
    epochs = CALENDARS[args.profile][2]
    tape = runtime.audit_sampler(epochs=epochs)
    return runtime, tape, {"binding": binding, "tape_sha": digest(analysis.encode(tape)),
                           "recipe": _epoch_identity(runtime, epochs)}


def commit_path(run):
    return run / "checkpoints/last_model.pt"


def monitor(runtime, directory, run, interrupted):
    """Journal only the current run. The native epoch transaction remains authoritative."""
    journal = directory / "journal.json"
    last = commit_path(run)
    value = read(journal) if interrupted else dict(completed=0, executed=0, exposures=0, chain=[], rollbacks=[])
    if interrupted:
        if last.exists() or value["chain"]:
            exact(sha256_file(last), value["chain"][-1]["sha"])
        value["rollbacks"].append(value["executed"] - value["completed"] - sum(value["rollbacks"]))
    atomic(journal, value)
    update, save = runtime.train_step, runtime.save_epoch
    if interrupted and runtime.experiment["arm"] == "OFF":
        # Keep the native runtime. Freeze the selected snapshot at the transaction boundary.
        native_resume = runtime.resume

        def restore(path):
            checkpoint = native_resume(path)
            runtime.best_checkpoint = deepcopy(runtime.best_checkpoint)
            return checkpoint

        runtime.resume = restore

    def observed_step(batch):
        result = update(batch)
        value["executed"] += 1
        value["exposures"] += result["valid_targets"]
        atomic(journal, value)
        return result

    def observed_epoch(*a, **kw):
        result = save(*a, **kw)
        chain = value["chain"]
        chain.append(dict(epoch=runtime.epoch, sha=sha256_file(last),
                          previous=digest(analysis.encode(chain[-1])) if chain else None))
        value["completed"] = runtime.optimizer_steps
        atomic(journal, value)
        return result
    runtime.train_step, runtime.save_epoch = observed_step, observed_epoch
    return value


def check_result(run, descriptor, tape):
    data = read(run / "result.json")
    recipe = descriptor["recipe"]
    if (read(run / "run_identity.json") != recipe or data["experiment"] != recipe["runtime"]["experiment"]
            or data["initialization"] != recipe["initialization"]
            or data["endpoint_epoch"] != recipe["expected_epochs"]
            or data["optimizer_steps"] != recipe["expected_epochs"] * recipe["steps_per_epoch"]
            or set(data["checkpoints"]) != {"last_model.pt", "best_model.pt", "deploy_state_dict.pt"}):
        raise ValueError("result identity differs")
    for name, sha in data["checkpoints"].items():
        path = run / "checkpoints" / name
        exact(sha256_file(path), sha)
        if data["checkpoint_paths"][name] != path.as_posix():
            raise ValueError("checkpoint reference differs")
    analysis.validate_result(data, tape)
    log = read(run.parent / "journal.json")
    chain = log["chain"]
    if (log["completed"] != data["optimizer_steps"] or len(chain) != data["endpoint_epoch"]
            or log["executed"] != log["completed"] + sum(log["rollbacks"])
            or chain[-1]["sha"] != data["checkpoints"]["last_model.pt"]):
        raise ValueError("invalid commit journal")
    for i, link in enumerate(chain):
        if link["epoch"] != i+1 or link["previous"] != (digest(analysis.encode(chain[i-1])) if i else None):
            raise ValueError("broken predecessor chain")


def publish(directory, raw, names, result_sha):
    stage = directory / ("analysis-" + str(time_ns()) + ".part")
    stage.mkdir()
    (stage / "bundle.zip").write_bytes(raw)
    seal = {"archive": digest(raw), "names": names, "analysis_updates": 0, "result_sha": result_sha}
    atomic(stage / "seal.json", seal)
    analysis.verify((stage / "bundle.zip").read_bytes(), seal["archive"], result_sha, names)
    target = directory / "analysis"
    if target.exists():
        raise FileExistsError(target)
    stage.rename(target)
    return seal


def process(args, directory):
    action = args.action
    state = directory / "state.json"
    descriptor = directory / "descriptor.json"
    sampler = directory / "sampler_tape.json"
    run = directory / "run"
    result = run / "result.json"
    binding = identity(args)
    if action == "preflight":
        _, tape, desc = prepare(args, binding)
        atomic(sampler, tape)
        atomic(descriptor, desc)
        info = {"status": "PREFLIGHT_SYNTHETIC_ONLY", "receipt": sha256_file(descriptor), "updates": 0}
        atomic(state, info)
        return info
    exact(sha256_file(descriptor), args.receipt or "")
    desc = read(descriptor)
    exact(sha256_file(sampler), desc["tape_sha"])
    if desc["binding"] != binding:
        raise ValueError("source, environment, arm or profile changed")
    tape, prior = read(sampler), read(state)
    if action in ("run", "resume-training"):
        resume = action == "resume-training"
        allowed = ("INTERRUPTED", "TRAINING") if resume else ("PREFLIGHT_SYNTHETIC_ONLY",)
        if prior["status"] not in allowed or run.exists() != resume or result.exists():
            raise ValueError("collision or training already committed")
        runtime, _, rebuilt = prepare(args, binding)
        if analysis.encode(rebuilt) != analysis.encode(desc):
            raise ValueError("recipe drift")
        if resume:
            exact(sha256_file(directory / "journal.json"), args.resume_sha or "")
        journal = monitor(runtime, directory, run, resume)
        atomic(state, {"status": "TRAINING"})
        try:
            train_arm(runtime, run, epochs=desc["recipe"]["expected_epochs"], resume=resume)
            check_result(run, desc, tape)
            exact(sha256_file(commit_path(run)), journal["chain"][-1]["sha"])
            info = {"status": "COMMITTED", "result_sha": sha256_file(result),
                    "journal_sha": sha256_file(directory / "journal.json"),
                    **{k: journal[k] for k in ("completed", "executed", "exposures", "rollbacks")}}
            atomic(state, info)
            return info
        except BaseException:
            atomic(state, {"status": "INVALID" if result.exists() else "INTERRUPTED",
                           "executed": journal["executed"], "completed": journal["completed"],
                           "journal_sha": sha256_file(directory / "journal.json")})
            raise
    exact(prior["result_sha"], args.result_sha or "")
    exact(sha256_file(result), args.result_sha)
    exact(sha256_file(directory / "journal.json"), prior["journal_sha"])
    check_result(run, desc, tape)
    folder = directory / "analysis"
    if action in ("analyze", "resume-analysis"):
        expected = ("COMMITTED",) if action == "analyze" else ("ANALYSIS_FAILED", "ANALYZING")
        if prior["status"] not in expected:
            raise ValueError("wrong analysis stage")
        atomic(state, dict(prior, status="ANALYZING"))
        try:
            if not folder.exists():
                raw, names = analysis.build(result.read_bytes(), desc, tape, read(run / "run_identity.json"))
                publish(directory, raw, names, args.result_sha)
            seal = read(folder / "seal.json")
            analysis.verify((folder / "bundle.zip").read_bytes(), seal["archive"], args.result_sha, seal["names"])
        except BaseException:
            atomic(state, dict(prior, status="ANALYSIS_FAILED"))
            raise
        info = dict(prior, status="PUBLISHED", archive=seal["archive"], analysis_updates=0)
        atomic(state, info)
        return info
    if prior["status"] != "PUBLISHED":
        raise ValueError("unpublished batch")
    bundle = folder / "bundle.zip"
    seal = read(folder / "seal.json")
    exact(seal["archive"], prior["archive"])
    files = analysis.verify(bundle.read_bytes(), seal["archive"], args.result_sha, seal["names"])
    if files["descriptor.json"] != descriptor.read_bytes() or files["sampler_tape.json"] != sampler.read_bytes():
        raise ValueError("published source drift")
    if action == "replot":
        target = directory / "replot"
        plots = analysis.plots(files["epochs.csv"])
        target.mkdir()
        for key, raw in plots.items():
            (target / key).write_bytes(raw)
    return {"status": action.upper() + "_OK", "path": bundle.as_posix(), "sha256": seal["archive"],
            "updates": 0, "result_sha": args.result_sha}


def execute(args):
    if (not args.synthetic or not re.fullmatch("[a-z][a-z0-9_-]{0,47}", args.batch_id)
            or args.authorize != AUTH.get(args.action)):
        raise ValueError("stage-specific synthetic authorization and safe id required")
    directory = HOME / args.batch_id
    checked(directory)
    if args.action == "status":
        return read(directory / "state.json") if directory.is_dir() else {"status": "ABSENT"}
    if args.action == "plan":
        return {"status": "PLAN", "config": configuration(args.arm), "synthetic": True,
                "calendar": CALENDARS[args.profile], "formal": "DENIED", **HOLD}
    if args.action == "preflight":
        directory.mkdir(parents=True, exist_ok=False)
    with lock(directory):
        try:
            return process(args, directory)
        except BaseException as exc:
            atomic(directory / f"failure-{time_ns()}.json",
                   {"action": args.action, "error": type(exc).__name__, "message": str(exc)})
            raise


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(execute(args), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"status": "REJECTED", "reason": str(exc)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
