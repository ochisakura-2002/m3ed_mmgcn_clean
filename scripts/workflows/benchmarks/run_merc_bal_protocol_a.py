"""One serial BAL Protocol A transaction. Real stages require separate reviewed approvals."""

import argparse
from contextlib import contextmanager, redirect_stdout
from copy import copy
from math import isfinite
import os
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
import sys
from time import sleep, time, time_ns
import traceback
from types import SimpleNamespace

import torch

from scripts.analysis.models.multidag_cl import v2_bal_protocol_a as analysis
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import read_completed
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, train_arm
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_ahr.reference import MANIFEST, decode, digest, exact, freeze
from scripts.runtime.multidag_cl_v2_ahr.v100 import configure_online, target_environment
from scripts.runtime.multidag_cl_v2_bal import runtime as bal
from scripts.runtime.multidag_cl_v2_bal.credit import MODES, CreditHold
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from utils.output_paths import resolve_output_paths

ENTRY = "scripts.workflows.benchmarks.run_merc_bal_protocol_a"
GUARD = "scripts/dev/check_workstream.py"
GROUP = "merc_v2_bal"
BAL_HEAD = "9af0ec316c4280d96c1c4e579d4ebc992b7722f0"
FIX01_HEAD = "d44d208832e01d6aafc423be262cb7ea9111fb3c"
FIX = "MERC-BAL-SOL-001-FIX-01"
FIX02 = "MERC-BAL-SOL-001-FIX-02"
LEGACY_BATCH = ("20261213", "bal_screen_seed100_01")
FIX01_PLAN = "8066ae61a808e69ac535f6153a509a927ba8868e5a5adf8dffd28ea97a0f82df"
FIX01_EVIDENCE = {
    "descriptor.json": "47f5da28d1b9ced9a65890c281b781af164eced129a627fadadb657cebeb7f13",
    "state.json": "3abdad1990b3c096e667d7a2624912b65e0485909300802d7564249acfc9c64c",
    "run-approval.json": "8c5eaaa0001ed163574473850f4d943fab2021ba16a6f721e672dac988f74bc7",
}
LEGACY_SHA = {
    "state.json": "d1a42bc80a2688f16b91eb82287214629c532f7711f9ca534b84bb092bce7c48",
    "descriptor.json": "0ae106e6f8f8bf32674d8a20a5585965cf28346460f1bf9c0a5b76f809c064fb",
    "target_qualification.json": "b0508c6dcf4334d28fed7cc4e21c408a91fd280aad5a6e48f8bd24c1e5447e74",
}
WHITELIST = (bal.CONFIG, "scripts/runtime/multidag_cl_v2_bal/credit.py",
             "scripts/runtime/multidag_cl_v2_bal/runtime.py", ENTRY.replace(".", "/") + ".py",
             "scripts/analysis/models/multidag_cl/v2_bal_protocol_a.py",
             "tests/models/multidag_cl/v2_bal/test_protocol_a.py")
ACTIONS = ("plan", "preflight", "resume-preflight", "run", "status", "resume-training", "analyze", "resume-analysis",
           "verify", "collect", "best-online", "inherit")
GPU_ACTIONS = ("preflight", "resume-preflight", "run", "resume-training", "best-online")
FIX_FILES = (WHITELIST[2], WHITELIST[3], WHITELIST[4], WHITELIST[5])
FIX02_FILES = FIX_FILES
HISTORICAL = SimpleNamespace(original_archive=HISTORY_ORIGINAL, paired_archive=HISTORY_PAIRED, projection_dir=PROJECTION)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=ACTIONS)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--synthetic", action="store_true")
    scope.add_argument("--formal", action="store_true")
    parser.add_argument("--round", choices=("screen", "extension"), default="screen")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--experiment-date", required=True)
    parser.add_argument("--approved-head")
    parser.add_argument("--approval-file", type=Path)
    parser.add_argument("--approval-sha")
    parser.add_argument("--reuse-proof", type=Path, help="optional independently reviewed original-job provenance")
    parser.add_argument("--reuse-proof-sha")
    parser.add_argument("--receipt", help="independently retained SHA256 of preflight descriptor")
    parser.add_argument("--journal-sha", help="independently retained SHA256 of the interrupted journal")
    parser.add_argument("--analysis-sha", help="required for real Best qualification")
    parser.add_argument("--archive-sha", help="required for verify")
    parser.add_argument("--prior-screen", type=Path, help="approved prior screen archive (extension only)")
    parser.add_argument("--prior-sha", help="approved prior archive SHA256 (extension only)")
    parser.add_argument("--prior-descriptor-sha", help="approved prior descriptor SHA256 (extension only)")
    parser.add_argument("--stop-after", type=int, choices=(1, 2), help="interrupt the first synthetic arm at an epoch boundary")
    args = parser.parse_args(argv)
    if args.stop_after is not None and (not args.synthetic or args.action != "run"):
        parser.error("--stop-after is only for a synthetic run")
    if args.synthetic and (args.round != "screen" or any((args.approved_head, args.approval_file, args.approval_sha,
                                                           args.prior_screen, args.prior_sha, args.prior_descriptor_sha))):
        parser.error("synthetic scope cannot use formal identity or extension arguments")
    if args.round == "screen" and any((args.prior_screen, args.prior_sha, args.prior_descriptor_sha)):
        parser.error("prior screen evidence is only used for the extension")
    if args.action == "resume-preflight" and (args.synthetic or args.round != "screen"):
        parser.error("resume-preflight applies to the original formal screen")
    if args.action == "inherit" and (not args.formal or args.round != "screen"
            or (args.experiment_date, args.batch_id) != LEGACY_BATCH):
        parser.error("inherit applies to the audited formal screen")
    if args.action not in ("plan", "resume-preflight") and (args.reuse_proof or args.reuse_proof_sha):
        parser.error("reuse proof is only used by resume-preflight")
    if args.action == "resume-preflight" and bool(args.reuse_proof) != bool(args.reuse_proof_sha):
        parser.error("when supplied, reuse proof needs both the file and its independently retained SHA256")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", args.batch_id):
        parser.error("batch identity must be a lowercase path component of at most 48 characters")
    return args


def read(path):
    return decode(path.read_bytes())


def atomic(path, document):
    atomic_bytes(path, analysis.encode(document))


def atomic_bytes(path, raw):
    part = path.with_name(f".{path.name}.{time_ns()}.part")
    with part.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(5):
        try:
            part.replace(path)
            break
        except PermissionError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            # A concurrent Windows reader can briefly hold the destination without delete sharing.
            sleep(0.025 * (attempt + 1))
    if os.name == "posix":
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def independent(path, sha):
    raw = path.read_bytes()
    exact(digest(raw), sha or "")
    return decode(raw)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=bal.ROOT, text=True).strip()


def checked(path):
    if path.is_absolute() or ".." in path.parts or path.resolve() != bal.ROOT / path:
        raise ValueError("output paths must remain inside the canonical workspace without links")
    for item in (path, *path.parents):
        if item.is_symlink() or (item.is_file() and item.stat().st_nlink != 1):
            raise ValueError("linked BAL evidence is forbidden")
    return path


def paths(args, run_id=None):
    return resolve_output_paths(output_base="tmp/MERC-BAL-SOL-001" if args.synthetic else "outputs",
                                experiment_date=args.experiment_date, experiment_group=GROUP,
                                batch_id=args.batch_id, run_id=run_id)


def budget_paths(args, batch):
    base = paths(args)
    return [p.as_posix() for p in (base.manifest_root, base.launcher_log_root, base.review_root, base.report_root,
                                  base.analysis_root, *(paths(args, j["id"]).run_root for j in batch["jobs"]))]


def plan(args):
    config = bal.config()
    budget = config[args.round]
    jobs = [{"id": f"{args.batch_id}_{mode.lower()}_s{seed}", "seed": seed, "mode": mode,
             "role": {"OFF": "SYNTHETIC_NATIVE_CONTROL", "BAL": "PRIMARY_CANDIDATE",
                      "REV": "ORDER_CONTROL", "SCALE": "NORM_CONTROL"}[mode],
             "epochs": bal.TINY_EPOCHS if args.synthetic else bal.EPOCHS,
             "updates": 6 if args.synthetic else bal.UPDATES,
             "targets": None if args.synthetic else bal.TARGETS}
            for seed in budget["seeds"] for mode in (MODES if args.synthetic else bal.ARMS)]
    return {"task": bal.TASK, "schema": bal.SCHEMA, "batch": args.batch_id, "date": paths(args).experiment_date,
            "scope": "SYNTHETIC_ONLY" if args.synthetic else "FORMAL_TRAIN_DEV",
            "round": args.round, "config": config, "jobs": jobs, "gpu_concurrency": 1,
            "budget": {"updates": 0, "targets": 0, "gpu_hours": 0, "disk_gib": 0} if args.synthetic else budget,
            "prior_screen_sha": args.prior_sha, "prior_descriptor_sha": args.prior_descriptor_sha,
            "fallback": "CLOSE_EXPLORATION_RETAIN_V1", **HOLD}


def approval(args, batch):
    limits = dict(updates=0, gpu_seconds=0, best_pairs=0)
    if args.action in GPU_ACTIONS:
        limits["gpu_seconds"] = 3600 * batch["budget"]["gpu_hours"]
    if args.action in ("run", "resume-training"):
        limits["updates"] = batch["budget"]["updates"]
    if args.action == "best-online" and batch["scope"] == "FORMAL_TRAIN_DEV":
        limits["best_pairs"] = len(batch["budget"]["seeds"])
    return {"task": bal.TASK, "schema": bal.SCHEMA + "_approval", "action": args.action,
            "head": args.approved_head, "plan_sha": json_identity(batch), "receipt": args.receipt,
            "journal_sha": args.journal_sha, "analysis_sha": args.analysis_sha, "limits": limits,
            "qualification_contract": FIX if args.approved_head == FIX01_HEAD else FIX02,
            "reuse_proof_sha": args.reuse_proof_sha, **HOLD}


def commands(args):
    suffix = f"--formal --round {args.round} --experiment-date {args.experiment_date} --batch-id {args.batch_id}"
    if args.round == "extension":
        suffix += ' --prior-screen "$SCREEN_ARCHIVE" --prior-sha "$SCREEN_SHA" --prior-descriptor-sha "$SCREEN_DESCRIPTOR"'
    env = "env -u OMP_NUM_THREADS -u MKL_NUM_THREADS -u OPENBLAS_NUM_THREADS -u NUMEXPR_NUM_THREADS CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8"
    entry = f"{env} python -B -m {ENTRY}"
    cmds = {"plan": f"{entry} plan {suffix} --approved-head \"$BAL_HEAD\""}
    for action in ACTIONS[1:]:
        if (args.round == "screen" and action in ("preflight", "resume-preflight")) or (
                args.round == "extension" and action in ("resume-preflight", "inherit")):
            continue
        bound = ' --approved-head "$BAL_HEAD"'
        if action not in ("preflight", "resume-preflight", "status", "inherit"):
            bound += ' --receipt "$BAL_RECEIPT"'
        if action in GPU_ACTIONS:
            var = action.upper().replace("-", "_")
            bound += f' --approval-file "${var}_APPROVAL" --approval-sha "${var}_SHA"'
        if action == "inherit":
            bound += ' --receipt "$FIX01_RECEIPT" --approval-file "$FIX01_RUN_APPROVAL" --approval-sha "$FIX01_RUN_SHA"'
        if action == "resume-preflight" and args.reuse_proof_sha:
            bound += ' --reuse-proof "$BAL_REUSE_PROOF" --reuse-proof-sha "$BAL_REUSE_SHA"'
        if action == "best-online":
            bound += ' --analysis-sha "$BAL_ANALYSIS"'
        if action == "resume-training":
            bound += ' --journal-sha "$BAL_JOURNAL"'
        if action == "verify":
            bound += ' --archive-sha "$BAL_ARCHIVE"'
        cmds[action] = f"{entry} {action} {suffix}{bound}"
    return cmds


def sources(args, batch):
    head = git("rev-parse", "HEAD")
    if args.synthetic:
        if head != BAL_HEAD:
            check_fix_head(head, head)
    else:
        check_fix_head(head, args.approved_head)
    config = batch["config"]
    frozen = freeze(synthetic=args.synthetic)
    files = (set(WHITELIST) | set(read(bal.ROOT / MANIFEST)["files"]) | set(frozen["new_sources"])
             | {MANIFEST, GUARD, config["source_config"], config["paired_config"]})
    inventory = source_hashes(bal.ROOT, {bal.ROOT / p for p in files})
    inherited = sorted(set(inventory) - set(WHITELIST))
    expected = git("ls-tree", "-r", "--name-only", head, "--", *inherited).splitlines()
    if set(expected) != set(inherited) or git("diff", "--name-only", "HEAD", "--", *inherited):
        raise ValueError("loaded source closure contains an untracked or modified inherited file")
    if not args.synthetic and git("diff", "--name-only", "HEAD", "--", *WHITELIST):
        raise ValueError("approved BAL sources are modified")
    return {"head": head, "files_sha256": inventory, "frozen": frozen}


def check_fix_head(head, approved):
    parent, files = (BAL_HEAD, FIX_FILES) if head == FIX01_HEAD else (FIX01_HEAD, FIX02_FILES)
    if head != approved or git("rev-list", "--parents", "-n", "1", head).split() != [head, parent]:
        raise ValueError("HEAD must be FIX-01 or an independently approved direct FIX-02 child")
    changes = {tuple(row.split("\t")) for row in git("diff", "--no-renames", "--name-status", parent, head).splitlines()}
    if changes != {("M", path) for path in files}:
        raise ValueError("commit differs from the exact source whitelist")


@contextmanager
def lock(directory):
    # An OS-held lock releases on process death; the durable journal retains ambiguity.
    path = checked(directory / "transaction.lock")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def qualification_summary(receipts, max_length, *, current_probes=None):
    if set(receipts) != set(MODES):
        raise ValueError("target qualification modes are incomplete")
    if current_probes is not None and set(current_probes) != set(MODES):
        raise ValueError("current training probe modes are incomplete")
    raw, tiny_disk, deployment_hold, estimates = 0, 0, False, []
    for mode in MODES:
        endpoints = {"Best", "initial"} if mode == "OFF" else {"Best"}
        evidence = receipts[mode]
        if set(evidence) != endpoints | {"training_probe"}:
            raise ValueError("target qualification endpoints are incomplete")
        legacy_disk = evidence["training_probe"]["tiny_disk_bytes"]
        if type(legacy_disk) is not int or legacy_disk <= 0:
            raise ValueError("synthetic qualification disk evidence differs")
        tiny_disk += legacy_disk
        probe = evidence["training_probe"] if current_probes is None else current_probes[mode]
        if (probe["mode"] != mode or probe["same_point_adjoint"] != "PASS" or probe["optimizer_updates"] != 0
                or probe["shape"][0] != 16 or probe["shape"][1] < max_length
                or type(probe["reserved"]) is not int or probe["reserved"] <= 0
                or not isfinite(probe["probed_forward_backward_seconds"])
                or probe["probed_forward_backward_seconds"] <= 0):
            raise ValueError("target training probe fails shape, adjoint or hardware qualification")
        estimates.append(probe)
        for endpoint in endpoints:
            row = evidence[endpoint]
            if row["updates"] != (2 * bal.TINY_EPOCHS if endpoint == "Best" else 0):
                raise ValueError("synthetic update identity differs")
            domain = row["domain"]
            if (any(domain[k] is not True for k in ("reset", "state_immutable", "supported_numeric_zero", "all_missing_advanced"))
                    or domain["interleaved_dialogues"] != 2 or not domain["rejections"]
                    or set(domain["numeric"]) != {f"{route}_{case}" for route in ("dense", "scan")
                                                 for case in ("future", "valid_prefix", "id_rename")}
                    or any(item["outside"] for item in domain["numeric"].values())):
                raise ValueError("causal and input-domain qualification failed")
            cases, pressure = row["cases"], row["pressure"]
            if set(cases) != {"dev1", "dev2", "one", "short", "medium", "long"} or set(pressure) != set("0123"):
                raise ValueError("synthetic online or 2048-turn stress evidence is incomplete")
            for case in cases.values():
                if (set(case["scores"]) != {"scan", "step", "fixed_x"}
                        or any(type(score["argmax_flips"]) is not int or score["argmax_flips"] != 0
                               for score in case["scores"].values())):
                    raise ValueError("synthetic classification flips or missing online routes")
                if sorted(case["blockers"]) != sorted([route, *score["blockers"]] for route, score in case["scores"].items()
                                                       if score["blockers"]):
                    raise ValueError("synthetic comparison blockers differ from route evidence")
            hold = any(r["blockers"] for r in cases.values()) or any(p["normalized"]["outside"] for p in pressure.values())
            if row["status"] != ("HOLD" if hold else "PASS"):
                raise ValueError("synthetic deployment status differs from its diagnostics")
            deployment_hold |= hold
            raw += sum(case["raw_outside"] for case in cases.values()) + sum(p["raw"]["outside"] for p in pressure.values())
    return {"contract": FIX, "training": "PASS", "synthetic_deployment": "HOLD" if deployment_hold else "PASS",
            "raw_status": "WARN" if raw else "PASS", "raw_outside": raw,
            "resource_estimate": {"reserved": max(p["reserved"] for p in estimates),
                                  "tiny_disk_bytes": tiny_disk,
                                  "probe_seconds": max(p["probed_forward_backward_seconds"] for p in estimates)}}


def legacy_evidence(args, batch, directory):
    state, descriptor, receipts = (independent(checked(directory / name), LEGACY_SHA[name]) for name in
                                   ("state.json", "descriptor.json", "target_qualification.json"))
    validate_hold(state)
    validate_hold(descriptor)
    if (descriptor["source"] != {"head": BAL_HEAD} or descriptor["plan"] != batch
            or descriptor["qualification"] != "FAILED" or state["qualify"] != "FAILED"
            or state["plan_sha"] != json_identity(batch) or state["descriptor_sha"] != LEGACY_SHA["descriptor.json"]
            or state["gpu_started"] is not None or state["p0_sealed"]
            or state["run_paths"] != [paths(args, j["id"]).run_root.as_posix() for j in batch["jobs"]]
            or state["gpu_limit"] != batch["budget"]["gpu_hours"] * 3600
            or state["disk_limit"] != batch["budget"]["disk_gib"] << 30):
        raise ValueError("original failed batch identity differs")
    for job in batch["jobs"]:
        if state["arms"][job["id"]] != {"training": "PENDING", "executed": 0, "targets": 0, "exit_code": None}:
            raise ValueError("original formal arm is no longer pristine")
    return state, receipts


def inherit_fix01(args, batch, src, manifest, directory, output):
    exact(json_identity(batch), FIX01_PLAN)
    exact(args.receipt or "", FIX01_EVIDENCE["descriptor.json"])
    exact(args.approval_sha or "", FIX01_EVIDENCE["run-approval.json"])
    if args.approval_file is None:
        raise ValueError("inheritance requires the original run approval file")
    approval_raw = args.approval_file.read_bytes()
    exact(digest(approval_raw), args.approval_sha)
    old_args = copy(args)
    old_args.action, old_args.approved_head = "run", FIX01_HEAD
    if decode(approval_raw) != approval(old_args, batch):
        raise ValueError("original run authorization differs")
    previous = checked(manifest / "fix-01")
    with lock(previous):
        before = independent(checked(previous / "state.json"), FIX01_EVIDENCE["state.json"])
        descriptor = independent(checked(previous / "descriptor.json"), args.receipt)
        legacy_evidence(args, batch, manifest)
        for doc in (before, descriptor):
            validate_hold(doc)
        expected = initial_state(args, batch, output, None)
        if (descriptor["plan"] != batch or descriptor["source"]["head"] != FIX01_HEAD
                or descriptor["qualification"]["training"] != "PASS"
                or descriptor["qualification"]["synthetic_deployment"] != "HOLD"
                or before["descriptor_sha"] != args.receipt or before["qualify"] != "PASS"
                or any(before[k] != expected[k] for k in ("plan_sha", "gpu_limit", "disk_limit", "budget_paths",
                        "archive_path", "analysis", "verification", "publication", "gpu_started", "p0_sealed", "arms"))
                or not 0 < before["original_gpu_seconds"] <= before["gpu_seconds"] < before["gpu_limit"]):
            raise ValueError("audited FIX-01 screen or budget differs")
        old_source = descriptor["source"]
        old_hashes, new_hashes = old_source["files_sha256"], src["files_sha256"]
        changes = {p: {"fix01": old_hashes[p], "fix02": new_hashes[p]} for p in old_hashes.keys() & new_hashes.keys()
                   if old_hashes[p] != new_hashes[p]}
        if (old_source["frozen"] != src["frozen"] or old_hashes.keys() != new_hashes.keys()
                or changes.keys() != set(FIX02_FILES)):
            raise ValueError("FIX-02 loaded closure must differ only on the exact commit whitelist")
        if [entry["job"] for entry in descriptor["arms"]] != batch["jobs"]:
            raise ValueError("audited arm grid differs")
        proof = {"contract": FIX02, "fix01_head": FIX01_HEAD, "fix01_sha256": FIX01_EVIDENCE,
                 "source_changes": changes}
        rebound = analysis.inherit_descriptor(descriptor, src, proof)
        raw = analysis.encode(rebound)
        next_args = copy(args)
        next_args.action, next_args.receipt = "run", digest(raw)
        new_approval = analysis.encode(approval(next_args, batch))
        documents = {"descriptor.json": raw, "fix01-run-approval.json": approval_raw, "run-approval.json": new_approval}
        state_path = directory / "state.json"
        directory.mkdir(exist_ok=True)
        with lock(directory):
            for name, content in documents.items():
                path = checked(directory / name)
                if path.exists():
                    exact(sha256_file(path), digest(content))
                elif state_path.exists():
                    raise ValueError("committed inheritance is missing evidence")
            if state_path.exists():
                state = read(checked(state_path))
                validate_hold(state)
                exact(state["descriptor_sha"], next_args.receipt)
            else:
                if output.exists():
                    raise FileExistsError(output)
                for entry in descriptor["arms"]:
                    job_id = entry["job"]["id"]
                    run = checked(paths(args, job_id).run_root)
                    if (run.as_posix() != entry["path"] or run.exists()
                            or any(checked(root / (job_id + ".journal.json")).exists()
                                   for root in (manifest, previous, directory))):
                        raise ValueError("existing run or journal cannot be inherited as zero updates")
                initial = {**before, "descriptor_sha": next_args.receipt}
                if batch_disk(before) + sum(len(b) for b in documents.values()) + len(analysis.encode(initial)) > before["disk_limit"]:
                    raise CreditHold("inheritance would exceed the original batch disk limit")
                for name, content in documents.items():
                    if not (directory / name).exists():
                        atomic_bytes(directory / name, content)
                atomic(state_path, initial)
    return {"descriptor_sha": next_args.receipt, "run_approval_sha": digest(new_approval),
            "run_approval_path": (directory / "run-approval.json").as_posix(), "gpu_seconds_inherited": before["gpu_seconds"]}


def legacy_reuse(args, directory, receipts, environment, max_length):
    if args.reuse_proof is None or not args.reuse_proof.is_file():
        return None
    proof_raw = args.reuse_proof.read_bytes()
    if digest(proof_raw) != args.reuse_proof_sha:
        return None
    try:
        proof = decode(proof_raw)
    except ValueError:
        return None
    if (not isinstance(proof, dict)
            or proof.get("contract") != FIX or proof.get("original_head") != BAL_HEAD or proof.get("legacy_sha256") != LEGACY_SHA
            or not isinstance(proof.get("provenance_reference"), str) or not proof["provenance_reference"].strip()
            or proof.get("environment") != environment
            or environment.get("device_uuid") in (None, "", "None", "UNKNOWN")
            or not isinstance(proof.get("synthetic_result_sha256"), dict)
            or set(proof["synthetic_result_sha256"]) != set(MODES)
            or any(receipts[mode]["training_probe"]["shape"][1] < max_length for mode in MODES)):
        return None
    for mode in MODES:
        root = checked(directory / ("qualification_" + mode.lower()))
        identity_path = checked(root / "run_identity.json")
        result_path = checked(root / "result.json")
        if not identity_path.is_file() or not result_path.is_file():
            return None
        identity = read(identity_path)
        result_raw = result_path.read_bytes()
        if digest(result_raw) != proof["synthetic_result_sha256"][mode]:
            return None
        result = decode(result_raw)
        validate_hold(result)
        expected = {"arm": mode, "mode": mode, "seed": 100, "protocol": bal.SCHEMA, "binding": "TARGET_SYNTHETIC_ONLY"}
        checkpoints = {"best_model.pt", "last_model.pt", "deploy_state_dict.pt"}
        if (identity["git_head"] != bal.HEAD or identity["runtime"]["experiment"] != expected
                or identity["runtime"]["synthetic_only"] is not True or result["experiment"] != expected
                or identity["initialization"] != result["initialization"] or result["synthetic_only"] is not True
                or identity["expected_epochs"] != bal.TINY_EPOCHS or result["endpoint_epoch"] != bal.TINY_EPOCHS
                or result["optimizer_steps"] != 2 * bal.TINY_EPOCHS or set(result["checkpoints"]) != checkpoints):
            return None
        for name in checkpoints:
            path = checked(root / "checkpoints" / name)
            if (not path.is_file() or result["checkpoint_paths"][name] != path.as_posix()
                    or sha256_file(path) != result["checkpoints"][name]):
                return None
        if disk_bytes(root, allocated=False) != receipts[mode]["training_probe"]["tiny_disk_bytes"]:
            return None
    return proof, proof_raw


def current_training_probes(device, head, state, max_length):
    from scripts.runtime.multidag_cl_chain04.integration import PTrack
    from scripts.runtime.multidag_cl_chain04.synthetic import causal_and_domain, fixture

    probes = {}
    for mode in MODES:
        budget_check(state)
        rt = bal.make_runtime(mode, 100, head, "TARGET_SYNTHETIC_ONLY", device=device)
        probes[mode] = bal.device_probe(rt, max_length)
        if rt.optimizer_steps != 0:
            raise ValueError("current training preflight consumed an optimizer update")
        if mode == "OFF":
            # Feedback leaves the forward path shared across all modes.
            causal = causal_and_domain(PTrack(rt.model.eval()), fixture(device)[0])
        budget_check(state)
    return probes, causal


def preflight(args, batch, directory, state, src, legacy_receipts=None):
    environment, qualification, cert, prior = {"device": "cpu", "torch": str(torch.__version__)}, {}, {}, None
    history = datasets = None
    if args.formal:
        if args.round == "extension":
            prior = analysis.verify_bundle(args.prior_screen.read_bytes(), args.prior_sha, args.prior_descriptor_sha)
            if prior["round"] != "screen" or prior["scope"] != "FORMAL_TRAIN_DEV" or prior["head"] != src["head"]:
                raise ValueError("extension requires the approved formal screen of the same source")
            if prior["decision"]["scientific"] != "AWAITING_EXTENSION_REVIEW":
                raise ValueError("prior screen is ineligible for extension")
        device, environment = target_environment()
        datasets, history, cert = bal.certified_history(HISTORICAL, verify_weights=True)
        shape = max(128, cert["structure"]["max_train_length"], cert["structure"]["max_dev_length"])
        if legacy_receipts is None:
            receipts = target_suite(device, directory, state, shape)
            qualification = qualification_summary(receipts, shape)
            qualification["receipt_sha"] = sha256_file(directory / "target_qualification.json")
        else:
            reused = legacy_reuse(args, directory.parent, legacy_receipts, environment, shape)
            if reused is None:
                probes, causal = current_training_probes(device, src["head"], state, shape)
                qualification = qualification_summary(legacy_receipts, shape, current_probes=probes)
                qualification.update(training_evidence="CURRENT_ZERO_UPDATE_PROBES",
                                     current_training_probes=probes, current_causal=causal)
            else:
                proof, proof_raw = reused
                qualification = qualification_summary(legacy_receipts, shape)
                qualification.update(training_evidence="REUSED_ORIGINAL_PROBES",
                                     reuse={"original_head": BAL_HEAD, "legacy_sha256": LEGACY_SHA,
                                            "proof_sha": args.reuse_proof_sha, "proof": proof})
                atomic_bytes(directory / "reuse-proof.json", proof_raw)
            qualification.update(receipt_sha=LEGACY_SHA["target_qualification.json"], legacy_sha256=LEGACY_SHA)
        check_memory(device, qualification)
        if args.round == "extension":
            exact(prior["history_sources_sha"], json_identity(cert["archives"]))
    entries = []
    for job in batch["jobs"]:
        run = checked(paths(args, job["id"]).run_root)
        if run.exists():
            raise FileExistsError(run)
        identity = json_identity({"plan": batch, "source": src, "job": job})
        rt = bal.make_runtime(job["mode"], job["seed"], src["head"], identity, datasets=datasets, history=history)
        tape = bal.audit_tape(rt, job["epochs"], None if history is None else history[1][str(job["seed"])])
        if (rt.steps_per_epoch * job["epochs"] != job["updates"]
                or job["targets"] is not None and rt.pairing["population"]["train"]["utterances"] * job["epochs"] != job["targets"]):
            raise ValueError("job schedule differs")
        entries.append({"job": job, "path": run.as_posix(), "binding": identity, "tape": tape,
                        "initial_shape": bal.first_shape(rt, tape) if args.synthetic or job["seed"] == 100 else rt.rng_chain[0],
                        "recipe": _epoch_identity(rt, job["epochs"])})
        if args.formal:
            budget_check(state)
    baseline = {} if history is None else {str(seed): {"Best": run["predictions"], "E30": run["e30_predictions"],
                                                       "best": run["best"], "curve": run["curve"]}
                                            for seed, run in history[2].items() if seed in batch["budget"]["seeds"]}
    descriptor = {"plan": batch, "source": src, "environment": environment, "qualification": qualification,
                  "certificate": cert, "arms": entries, "baseline": baseline, "prior": prior,
                  "approval_sha": args.approval_sha, **HOLD}
    atomic(directory / "descriptor.json", descriptor)
    state["qualify"] = "PASS"
    return {"descriptor_sha": sha256_file(directory / "descriptor.json"), "arms": len(entries)}


def target_suite(device, directory, state, max_length):
    from scripts.runtime.multidag_cl_v2_ahr.v100 import jobs as probes
    from scripts.runtime.multidag_cl_chain04.integration import PTrack
    from scripts.runtime.multidag_cl_v2_ahr.v100 import stress
    from scripts.runtime.multidag_cl_chain04.synthetic import causal_and_domain, fixture

    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.are_deterministic_algorithms_enabled())
    receipts = {}
    try:
        input_jobs = probes(device)
        for mode in MODES:
            budget_check(state)
            root = directory / ("qualification_" + mode.lower())
            rt = bal.make_runtime(mode, 100, bal.HEAD, "TARGET_SYNTHETIC_ONLY", device=device)
            rt.before_update = lambda *_: budget_check(state)
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) = flags[:4]
            torch.use_deterministic_algorithms(flags[4])
            records = {"training_probe": bal.device_probe(rt, max_length)}
            for endpoint in ("initial", "Best"):
                if endpoint == "initial" and mode != "OFF":
                    continue  # Shared V1 initialization is already bound across every arm.
                result = None
                if endpoint == "Best":
                    budget_check(state)
                    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                     torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) = flags[:4]
                    torch.use_deterministic_algorithms(flags[4])
                    result = train_arm(rt, root, epochs=bal.TINY_EPOCHS)
                configure_online()
                model = rt.model.eval()
                pair = PTrack(model), PTrack(model.deployment())
                reports = {}
                for name, inputs in input_jobs.items():
                    budget_check(state)
                    _, reports[name] = bal.online_batch(*pair, inputs)
                pressure = stress(pair[1])
                domain = causal_and_domain(pair[1], fixture(device)[0])
                budget_check(state)
                records[endpoint] = {"cases": reports, "pressure": pressure, "domain": domain,
                                     "updates": 0 if result is None else result["optimizer_steps"],
                                     "status": "PASS" if not any(r["blockers"] for r in reports.values())
                                     and not any(v["normalized"]["outside"] for v in pressure.values()) else "HOLD"}
            receipts[mode] = records
            records["training_probe"]["tiny_disk_bytes"] = disk_bytes(root, allocated=False)
            atomic(directory / "target_qualification.json", receipts)
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) = flags[:4]
        torch.use_deterministic_algorithms(flags[4])
    return receipts


class Journal:
    def __init__(self, path, arm, runtime, *, resume_sha=None, budget=lambda: None):
        self.path, self.runtime, self.budget = path, runtime, budget
        self.last = Path(arm["path"]) / "checkpoints/last_model.pt"
        self.limit = arm["job"]["updates"]
        self.targets = arm["job"]["targets"] or runtime.pairing["population"]["train"]["utterances"] * arm["job"]["epochs"]
        if resume_sha is None:
            if path.exists() or self.last.exists():
                raise FileExistsError(path)
            self.value = {"binding": arm["binding"], "executed": 0, "targets": 0,
                          "pending": None, "epochs": [], "attempts": 1}
        else:
            self.value = independent(path, resume_sha)
            chain = self.value["epochs"]
            for i, record in enumerate(chain):
                if (record["epoch"] != i + 1 or record["updates"] != (i+1)*runtime.steps_per_epoch
                        or record["targets"] != (i+1)*runtime.pairing["population"]["train"]["utterances"]
                        or record["previous"] != (json_identity(chain[i-1]) if i else None)):
                    raise ValueError("journal epoch chain is invalid")
            committed = chain[-1] if chain else {"updates": 0, "targets": 0}
            if (self.value["binding"] != arm["binding"] or self.value["pending"] is not None
                    or committed["updates"] != self.value["executed"] or committed["targets"] != self.value["targets"]
                    or bool(chain) != self.last.is_file()):
                raise ValueError("uncommitted or ambiguous optimizer updates cannot be replayed")
            if chain:
                exact(sha256_file(self.last), committed["sha"])
            self.value["attempts"] += 1
        atomic(path, self.value)

    def before(self, step, count):
        self.budget()
        if (self.value["pending"] is not None or step != self.value["executed"] + 1
                or step > self.limit or count < 1 or self.value["targets"] + count > self.targets):
            raise CreditHold("update or target budget consumed, ambiguous or out of sequence")
        self.value["pending"] = {"step": step, "targets": count}
        atomic(self.path, self.value)

    def after(self, step, count):
        if self.value["pending"] != {"step": step, "targets": count}:
            raise CreditHold("optimizer completion does not match the durable intent")
        self.value.update(executed=step, targets=self.value["targets"] + count, pending=None)
        atomic(self.path, self.value)

    def observe(self):
        self.runtime.before_update, self.runtime.after_update = self.before, self.after
        native_save = self.runtime.save_epoch

        def save(*args, **kwargs):
            self.budget()
            result = native_save(*args, **kwargs)
            chain = self.value["epochs"]
            if self.runtime.epoch != len(chain) + 1 or self.runtime.optimizer_steps != self.value["executed"]:
                raise CreditHold("native epoch barrier differs from the update journal")
            chain.append({"epoch": self.runtime.epoch, "sha": sha256_file(self.last), "updates": self.value["executed"],
                          "targets": self.value["targets"], "previous": json_identity(chain[-1]) if chain else None})
            atomic(self.path, self.value)
            return result
        self.runtime.save_epoch = save


def disk_bytes(root, *, allocated=True):
    checked(root)
    if not root.exists():
        return 0
    used = 0
    for path in (root, *root.rglob("*")) if root.is_dir() else (root,):
        stat = checked(path).stat()
        logical = stat.st_size if path.is_file() else 0
        used += max(logical, getattr(stat, "st_blocks", 0) * 512) if allocated else logical
    return used


def batch_disk(state):
    return sum(disk_bytes(Path(path)) for path in state["budget_paths"])


def budget_check(state):
    now = time()
    if state["gpu_seconds"] + max(0, now - state["gpu_started"]) >= state["gpu_limit"]:
        raise TimeoutError("registered GPU time cap reached")
    if batch_disk(state) > state["disk_limit"]:
        raise CreditHold("batch disk limit exceeded")


def check_memory(device, qualification):
    free, _ = torch.cuda.mem_get_info(device)
    if free + torch.cuda.memory_reserved(device) < qualification["resource_estimate"]["reserved"]:
        raise ValueError("available V100 memory is below the measured training probe peak")


def run_batch(args, descriptor, directory, state):
    if state.get("p0_sealed"):
        raise ValueError("batch is sealed after a shared P0 failure")
    if (state["qualify"] != "PASS" or state["analysis"] == "COMPLETE"
            or args.formal and descriptor["qualification"].get("training") != "PASS"):
        raise ValueError("training requires a passed preflight and an open analysis lifecycle")
    history = datasets = device = None
    if args.formal:
        device, env = target_environment()
        if json_identity(env) != json_identity(descriptor["environment"]):
            raise ValueError("live target environment differs from preflight")
        datasets, history, certificate = bal.certified_history(HISTORICAL, verify_weights=False)
        bal.validate_history_certificate(certificate, descriptor["certificate"])
    attempts = args.action == "resume-training"
    active = [key for key, value in state["arms"].items()
              if value["training"] in ("RUNNING", "INTERRUPTED", "FAILED")
              or value["training"] == "PENDING" and checked(directory / (key + ".journal.json")).exists()]
    if (attempts and (len(active) != 1 or not args.journal_sha)
            or not attempts and (active or any(value["training"] != "PENDING" for value in state["arms"].values()))):
        raise ValueError("run needs a new batch; recovery needs one interrupted arm and its journal SHA")
    for entry in descriptor["arms"]:
        job_id = entry["job"]["id"]
        record = state["arms"][job_id]
        if record["training"] == "PENDING" and job_id not in active and checked(Path(entry["path"])).exists():
            raise FileExistsError(entry["path"])
    for entry in descriptor["arms"]:
        job = entry["job"]
        record = state["arms"][job["id"]]
        if record["training"] == "COMPLETE":
            continue
        run = checked(Path(entry["path"]))
        journal_path = checked(directory / (job["id"] + ".journal.json"))
        recovering = job["id"] in active
        arm_started = time() - record.get("seconds", 0.)
        check = lambda: budget_check(state) if args.formal else None
        check()
        if args.formal:
            check_memory(device, descriptor["qualification"])
            if not disk_usage(directory).free:
                raise ValueError("no live disk capacity")
        runtime = bal.make_runtime(job["mode"], job["seed"], descriptor["source"]["head"], entry["binding"],
                                   datasets=datasets, history=history)
        bal.audit_tape(runtime, job["epochs"], entry["tape"])
        if json_identity(_epoch_identity(runtime, job["epochs"])) != json_identity(entry["recipe"]):
            raise ValueError("runtime differs from its frozen arm descriptor")
        journal = Journal(journal_path, entry, runtime, resume_sha=args.journal_sha if recovering else None, budget=check)
        record.update(training="RUNNING", started=time(), exit_code=None)
        atomic(directory / "state.json", state)
        journal.observe()
        try:
            existing = (run / "result.json").is_file()
            if existing and not recovering:
                raise FileExistsError(run)
            result = read_completed(runtime, run, epochs=job["epochs"]) if existing else train_arm(
                runtime, run, epochs=job["epochs"], resume=recovering and run.exists(), stop_after=args.stop_after)
            if result is None:
                record.update(training="INTERRUPTED", exit_code=0)
                return {"interrupted": job["id"], "journal_sha": sha256_file(journal_path), "executed": journal.value["executed"]}
            check()
            result_sha = sha256_file(run / "result.json")
            record.update(training="COMPLETE", exit_code=0, result_sha=result_sha)
        except BaseException as exc:
            record.update(training="FAILED", exit_code=1, exception=type(exc).__name__)
            if isinstance(exc, CreditHold) or journal.value["pending"] is not None:
                state["p0_sealed"] = True
            raise
        finally:
            record.update(seconds=max(0, time() - arm_started), executed=journal.value["executed"],
                          targets=journal.value["targets"], pending=journal.value["pending"],
                          journal_sha=sha256_file(journal_path))
            atomic(directory / "state.json", state)
    return {"training": "COMPLETE", "updates": sum(r["executed"] for r in state["arms"].values())}


def completed(entry, directory, record, *, synthetic):
    run = checked(Path(entry["path"]))
    result = independent(checked(run / "result.json"), record["result_sha"])
    validate_hold(result)
    recipe = entry["recipe"]
    if (read(checked(run / "run_identity.json")) != recipe or result["experiment"] != recipe["runtime"]["experiment"]
            or result["initialization"] != recipe["initialization"] or result["optimizer_steps"] != entry["job"]["updates"]):
        raise ValueError("completed native run differs from descriptor")
    checkpoints = ("best_model.pt", "last_model.pt", "deploy_state_dict.pt")
    if set(checkpoints) != set(result["checkpoints"]):
        raise ValueError("checkpoint inventory differs")
    for name in checkpoints:
        path = checked(run / "checkpoints" / name)
        exact(sha256_file(path), result["checkpoints"][name])
        if result["checkpoint_paths"][name] != path.as_posix():
            raise ValueError("checkpoint path differs")
    journal = independent(directory / (entry["job"]["id"] + ".journal.json"), record["journal_sha"])
    job = entry["job"]
    if (journal["pending"] is not None or journal["binding"] != entry["binding"]
            or journal["executed"] != record["executed"] or journal["executed"] != result["optimizer_steps"]
            or journal["targets"] != record["targets"] or not synthetic and journal["targets"] != job["targets"]
            or len(journal["epochs"]) != job["epochs"]
            or journal["epochs"][-1]["sha"] != result["checkpoints"]["last_model.pt"]):
        raise ValueError("committed result differs from the journal")
    analysis.validate_result(result, entry["tape"], mode=entry["job"]["mode"], seed=entry["job"]["seed"],
                             epochs=job["epochs"], synthetic=synthetic)
    return result


def analyze_batch(descriptor, directory, state):
    from collections import defaultdict

    batch = descriptor["plan"]
    synthetic = batch["scope"] == "SYNTHETIC_ONLY"
    tables = {name: [] for name in analysis.COLUMNS}
    by_seed = defaultdict(dict)
    credit = defaultdict(list)
    maps = {}
    endpoints = defaultdict(dict)
    tails = {}
    missing = [j["id"] for j in batch["jobs"] if j["id"] not in {e["job"]["id"] for e in descriptor["arms"]}]
    for entry in descriptor["arms"]:
        job = entry["job"]
        record = state["arms"][job["id"]]
        if record["training"] != "COMPLETE":
            missing.append(job["id"])
            continue
        seed, mode = str(job["seed"]), job["mode"]
        result = completed(entry, directory, record, synthetic=synthetic)
        by_seed[seed][mode] = {}
        public = dict(seed=int(seed), mode=mode)
        for endpoint in ("Best", "E30"):
            value = result[endpoint]
            rows = analysis.add_slots(value["predictions"])
            by_seed[seed][mode][endpoint] = rows
            metrics = analysis.summarize(rows, value["metrics"]["loss"])
            tables["predictions"].extend({**public, "endpoint": endpoint, **row} for row in rows)
            epoch = result["best_epoch"] if endpoint == "Best" else result["endpoint_epoch"]
            tables["endpoints"].append({**public, "endpoint": endpoint, "epoch": epoch, **metrics})
            if endpoint == "Best":
                endpoints[seed][mode] = metrics
        for row in result["history"]:
            ep = row["epoch"]
            for split in ("fit", "dev"):
                metric = {key: row[split][key] for key in (*analysis.FIELDS, "valid_target_count")}
                tables["trajectory"].append({**public, "epoch": ep, "population": split,
                                              "best": ep == result["best_epoch"], **metric})
        for item in analysis.credit_rows(result, entry, maps):
            credit[seed, mode].append((item["epoch"], item))
            tables["credit"].append(item)
        tails[job["id"]] = {k: sum(row["dev"][k] for row in result["history"][-10:]) / min(10, job["epochs"])
                             for k in analysis.FIELDS}
    paired = {}
    mechanisms = {}
    registered = descriptor["baseline"]
    for seed, observed in by_seed.items():
        if seed in registered:
            observed["V1"] = {e: registered[seed][e] for e in ("Best", "E30")}
            for endpoint in ("Best", "E30"):
                rows = analysis.add_slots(observed["V1"][endpoint])
                tables["predictions"].extend({"seed": int(seed), "mode": "V1", "endpoint": endpoint, **r} for r in rows)
            endpoints[seed]["V1"] = analysis.summarize(observed["V1"]["Best"])
        if "BAL" in observed:
            paired[seed] = {mode: {e: analysis.paired(rows[e], observed["BAL"][e]) for e in ("Best", "E30")}
                            for mode, rows in observed.items() if mode != "BAL"}
            rows = credit[seed, "BAL"]
            mechanisms[seed] = {"early": analysis.mechanism([r for e, r in rows if e <= 10], early=True),
                                "late": analysis.mechanism([r for e, r in rows if e > 10], early=False)}
    outcome = {"scientific": "SYNTHETIC_ONLY" if synthetic else "INVALID" if state["p0_sealed"] else "BLOCKED",
               "deployment": "NOT_RUN"}
    if not synthetic and not missing and not state["p0_sealed"] and batch["round"] == "screen":
        outcome.update(analysis.decision(endpoints["100"], mechanisms["100"]["early"]))
    if not synthetic and not missing and not state["p0_sealed"] and batch["round"] == "extension":
        prior = descriptor["prior"]
        pairs = {mode: [(prior["best_rows"]["100"][mode], prior["best_rows"]["100"]["BAL"]),
                        *((by_seed[str(seed)][mode]["Best"], by_seed[str(seed)]["BAL"]["Best"])
                          for seed in batch["budget"]["seeds"])] for mode in ("V1", "REV", "SCALE")}
        contrasts = {mode: analysis.cross_seed(rows, primary=mode == "V1") for mode, rows in pairs.items()}
        mechanism_pass = sum(m["early"]["pass"] for m in mechanisms.values()) + int(prior["mechanism"]["100"]["early"]["pass"]) >= 4
        outcome.update(contrasts=contrasts, mechanism_pass=mechanism_pass,
                       scientific="BEST_ONLINE_ELIGIBLE" if mechanism_pass and all(v["pass"] for v in contrasts.values()) else "STOP_CLOSED")
    best_rows = {seed: {mode: rows["Best"] for mode, rows in variants.items()} for seed, variants in by_seed.items()}
    summary = {"task": bal.TASK, "schema": bal.SCHEMA, "head": descriptor["source"]["head"],
               "round": batch["round"], "scope": batch["scope"], "descriptor_sha": state["descriptor_sha"],
               "history_sources_sha": json_identity(descriptor["certificate"].get("archives", {})),
               "decision": outcome, "mechanism": mechanisms, "paired": paired, "best_rows": best_rows,
               "endpoints": endpoints, "last_ten_mean": tails, "incomplete_arms": missing,
               "states": {"training": "INCOMPLETE" if missing else "COMPLETE", "analysis": "COMPLETE",
                          "verification": "PENDING", "publication": "PENDING"},
               "p2": ["Historical AHR archive status ANALYSIS_FAILED retained", "Historical raw WARN retained",
                      "Windows inherited online floating-point HOLD retained"], **HOLD}
    return summary, tables


def online(args, descriptor, directory, state):
    if args.synthetic:
        from scripts.runtime.multidag_cl_chain04.integration import PTrack
        from scripts.runtime.multidag_cl_chain04.synthetic import fixture
        entry = next(item for item in descriptor["arms"] if item["job"]["mode"] == "BAL")
        result = completed(entry, directory, state["arms"][entry["job"]["id"]], synthetic=True)
        rt = bal.make_runtime("BAL", 100, descriptor["source"]["head"], entry["binding"])
        read_completed(rt, Path(entry["path"]), epochs=entry["job"]["epochs"])
        inputs, _ = fixture(rt.device, lengths=(1, 2, 3, 17))
        rt.model.eval()
        _, report = bal.online_batch(PTrack(rt.model), PTrack(rt.model.deployment()), inputs)
        return {"scope": "CPU_SYNTHETIC_ONLY", "deployment": "V100_REQUIRED", "result_sha": json_identity(result), "native": report}
    device, environment = target_environment()
    if json_identity(environment) != json_identity(descriptor["environment"]):
        raise ValueError("online target environment differs")
    check = lambda: budget_check(state)
    datasets, history, certificate = bal.certified_history(HISTORICAL, verify_weights=False)
    bal.validate_history_certificate(certificate, descriptor["certificate"])
    receipts = {}
    for entry in descriptor["arms"]:
        job = entry["job"]
        if job["mode"] != "BAL":
            continue
        check()
        seed = str(job["seed"])
        result = completed(entry, directory, state["arms"][job["id"]], synthetic=False)
        rt = bal.make_runtime("BAL", job["seed"], args.approved_head, entry["binding"], datasets=datasets, history=history)
        configure_online()
        receipts[seed] = bal.best_online(rt, Path(entry["path"]), result, entry["tape"], job["seed"], history,
                                         descriptor["certificate"], check)
        receipts[seed]["history"] = analysis.history_effect(result["Best"]["predictions"], receipts[seed]["arms"]["BAL"]["00"],
                                                            descriptor["baseline"][seed]["Best"], receipts[seed]["arms"]["V1"]["00"])
        atomic(directory / "best-online-progress.json", receipts)
    deployment = "PASS" if all(r["deployment"] == "PASS" for r in receipts.values()) else "HOLD"
    if descriptor["plan"]["round"] == "screen":
        passed = receipts["100"]["history"]["pass"]
        verdict = "AWAITING_EXTENSION_REVIEW" if passed and deployment == "PASS" else ("DEPLOYMENT_HOLD" if passed else "STOP_CLOSED")
    else:
        prior = descriptor["prior"]["online_history"]["100"]
        all_history = [prior, *(r["history"] for r in receipts.values())]
        passed = (sum(r["pass"] for r in all_history) >= 4
                  and all(sum(r["BAL"][k] for r in all_history) > 0 for k in ("delta_correct", "delta_wf")))
        verdict = "FIXED_POPULATION_DIRECTION" if passed and deployment == "PASS" else ("DEPLOYMENT_HOLD" if passed else "STOP_CLOSED")
    return {"scope": "FORMAL_BEST_DEV_ONLY", "deployment": deployment, "scientific": verdict, "history_pass": passed,
            "controls_online": "NOT_RUN", "seeds": receipts, **HOLD}


def archive_files(descriptor, directory, state):
    summary_raw = checked(directory / "analysis.json").read_bytes()
    exact(digest(summary_raw), state["analysis_sha"])
    files = {"descriptor.json": (directory / "descriptor.json").read_bytes(),
             "state.json": analysis.encode(state), "analysis.json": summary_raw}
    if (directory / "best-online.json").is_file():
        raw = checked(directory / "best-online.json").read_bytes()
        exact(digest(raw), state["best_sha"])
        files["best-online.json"] = raw
    for name in ("best-online-progress.json", "target_qualification.json"):
        evidence = directory / name
        if evidence.is_file():
            files["arms/qualification/" + name] = checked(evidence).read_bytes()
    qualification = descriptor["qualification"]
    if isinstance(qualification, dict) and qualification.get("legacy_sha256"):
        if qualification.get("reuse"):
            files["arms/qualification/reuse-proof.json"] = checked(directory / "reuse-proof.json").read_bytes()
        for name, sha in qualification["legacy_sha256"].items():
            raw = checked(directory.parent / name).read_bytes()
            exact(digest(raw), sha)
            archived_name = name if name == "target_qualification.json" else "legacy_" + name
            files["arms/qualification/" + archived_name] = raw
    if "inheritance" in descriptor:
        for name in ("descriptor.json", "state.json"):
            files["arms/qualification/fix01-" + name] = checked(directory.parent / "fix-01" / name).read_bytes()
        for name in ("fix01-run-approval.json", "run-approval.json"):
            files["arms/qualification/" + name] = checked(directory / name).read_bytes()
    for name in analysis.COLUMNS:
        files[f"tables/{name}.csv"] = checked(directory / (name + ".csv")).read_bytes()
    files["plot_index.json"] = analysis.encode({"trajectory": "tables/trajectory.csv", "endpoints": "tables/endpoints.csv",
                                               "mechanism": "tables/credit.csv", "paired": "analysis.json"})
    for entry in descriptor["arms"]:
        key = entry["job"]["id"]
        journal = directory / (key + ".journal.json")
        run = checked(Path(entry["path"]))
        for path in (journal, run / "run_identity.json", run / "result.json"):
            if path.is_file():
                files[f"arms/{key}/{path.name}"] = checked(path).read_bytes()
    return files


def dispatch(args):
    if Path.cwd().resolve() != bal.ROOT:
        raise ValueError("run the BAL entry point at the repository root")
    torch.set_num_threads(2 if args.synthetic else 24)
    batch = plan(args)
    if args.action == "plan":
        templates = {}
        for action in GPU_ACTIONS:
            if (args.round == "screen" and action in ("preflight", "resume-preflight")) or (
                    args.round == "extension" and action == "resume-preflight"):
                continue
            stage = copy(args)
            stage.action = action
            stage.receipt = None if action in ("preflight", "resume-preflight") else args.receipt
            stage.journal_sha = args.journal_sha if action == "resume-training" else None
            stage.analysis_sha = args.analysis_sha if action == "best-online" else None
            stage.reuse_proof_sha = args.reuse_proof_sha if action == "resume-preflight" else None
            templates[action] = approval(stage, batch)
        return {"plan": batch, "plan_sha": json_identity(batch), "formal_commands": commands(args),
                "approval_templates": templates, "git_whitelist": list(FIX02_FILES),
                "archive_only": ["descriptors", "receipts", "journals", "logs", "tables", "zip"],
                "real_permission": "SEPARATE_REVIEW_REQUIRED"}
    base = paths(args)
    manifest = checked(base.manifest_root)
    output = checked(base.analysis_root / (args.batch_id + ".zip"))
    continuing = args.formal and args.round == "screen"
    if continuing and ((args.experiment_date, args.batch_id) != LEGACY_BATCH or args.action == "preflight"):
        raise ValueError("the approved screen continues only with resume-preflight on the original date and batch")
    gpu_action = args.formal and args.action in GPU_ACTIONS
    preflight_action = args.action in ("preflight", "resume-preflight")
    if gpu_action:
        authorization = independent(args.approval_file or Path("__missing_BAL_approval__"), args.approval_sha)
        if json_identity(authorization) != json_identity(approval(args, batch)):
            raise ValueError("stage approval differs from the exact scope and budget")
    if args.formal:
        subprocess.run([sys.executable, "-B", GUARD, "multidag"], check=True, stdout=sys.stderr)
    src = sources(args, batch)
    fix02_screen = continuing and src["head"] != FIX01_HEAD
    directory = checked(manifest / ("fix-02" if fix02_screen else "fix-01")) if continuing else manifest
    if args.action == "inherit":
        if not fix02_screen:
            raise ValueError("inheritance requires the approved FIX-02 commit")
        return inherit_fix01(args, batch, src, manifest, directory, output)
    if fix02_screen:
        if args.action == "resume-preflight":
            raise ValueError("FIX-02 uses the audited FIX-01 qualification through inherit")
        if not (directory / "state.json").exists():
            if args.action != "status":
                raise ValueError("the FIX-02 screen first needs qualification inheritance")
            before = independent(checked(manifest / "fix-01/state.json"), FIX01_EVIDENCE["state.json"])
            validate_hold(before)
            return {**before, "fix_02": "INHERIT_PENDING"}
    legacy = legacy_evidence(args, batch, manifest) if args.action == "resume-preflight" else None
    if continuing and args.action == "status" and not directory.exists():
        state = independent(checked(manifest / "state.json"), LEGACY_SHA["state.json"])
        validate_hold(state)
        exact(state["plan_sha"], json_identity(batch))
        return {**state, "fix_01": "RESUME_PREFLIGHT_PENDING"}
    if args.action == "preflight":
        directory.mkdir(parents=True, exist_ok=False)
    elif legacy:
        directory.mkdir(exist_ok=True)
    with lock(directory):
        state_path = checked(directory / "state.json")
        if preflight_action and not state_path.exists():
            state = initial_state(args, batch, output, legacy)
            atomic(state_path, state)
        state = read(state_path)
        validate_hold(state)
        exact(state["plan_sha"], json_identity(batch))
        if (state["gpu_limit"] != batch["budget"]["gpu_hours"] * 3600
                or state["disk_limit"] != batch["budget"]["disk_gib"] << 30
                or state["archive_path"] != output.as_posix()
                or state["budget_paths"] != budget_paths(args, batch)):
            raise ValueError("persisted paths or budget differ from the canonical plan")
        if args.action == "status":
            for job, record in state["arms"].items():
                journal = checked(directory / (job + ".journal.json"))
                if journal.is_file():
                    raw = journal.read_bytes()
                    value = decode(raw)
                    record["live_journal"] = {k: value[k] for k in ("executed", "targets", "pending")}
                    record["live_journal"]["sha256"] = digest(raw)
            if args.formal:
                state["disk_bytes_current"] = batch_disk(state)
            return state
        if preflight_action and (state["qualify"] == "PASS" or state["analysis"] != "PENDING"):
            raise ValueError("preflight is already sealed")
        descriptor = None
        if not preflight_action:
            # Bad receipts are recorded by the transaction. They never reach GPU setup.
            if args.receipt == state["descriptor_sha"]:
                descriptor = independent(checked(directory / "descriptor.json"), args.receipt)
                validate_hold(descriptor)
                if descriptor["plan"] != batch:
                    raise ValueError("descriptor plan differs")
                if state["qualify"] == "PASS" and json_identity(src) != json_identity(descriptor["source"]):
                    raise ValueError("source closure differs from preflight")
                if descriptor["source"]["head"] != src["head"]:
                    raise ValueError("descriptor HEAD differs")
        if descriptor is not None and gpu_action and state["qualify"] != "PASS":
            raise ValueError("GPU execution requires a passed preflight")
        return transaction(args, batch, src, directory, output, state, descriptor, legacy, gpu_action, preflight_action)


def initial_state(args, batch, output, legacy):
    if legacy and legacy[0]["gpu_seconds"] <= 0:
        raise ValueError("original GPU usage is absent")
    return {"task": bal.TASK, "schema": bal.SCHEMA, "plan_sha": json_identity(batch), "failures": [],
            "qualify": "PENDING", "analysis": "PENDING", "verification": "PENDING", "publication": "PENDING",
            "gpu_started": None, "gpu_seconds": legacy[0]["gpu_seconds"] if legacy else 0.,
            "gpu_limit": batch["budget"]["gpu_hours"] * 3600,
            "disk_limit": batch["budget"]["disk_gib"] << 30, "p0_sealed": False,
            "archive_path": output.as_posix(),
            "original_gpu_seconds": legacy[0]["gpu_seconds"] if legacy else None,
            "budget_paths": budget_paths(args, batch),
            "arms": {j["id"]: {"training": "PENDING", "executed": 0, "targets": 0, "exit_code": None} for j in batch["jobs"]},
            **HOLD}


def transaction(args, batch, src, directory, output, state, descriptor, legacy, gpu_action, preflight_action):
    timing = False
    try:
        if not preflight_action:
            exact(state["descriptor_sha"], args.receipt or "")
        if gpu_action:
            if state["gpu_started"] is not None:
                state["gpu_seconds"] += max(0., time() - state["gpu_started"])
            state["gpu_started"] = time()
            timing = True
            atomic(directory / "state.json", state)
            budget_check(state)
        if preflight_action:
            result = preflight(args, batch, directory, state, src, legacy_receipts=legacy[1] if legacy else None)
            state["descriptor_sha"] = result["descriptor_sha"]
            return result
        if args.action in ("run", "resume-training"):
            return run_batch(args, descriptor, directory, state)
        if args.action in ("analyze", "resume-analysis"):
            expected = "FAILED" if args.action == "resume-analysis" else "PENDING"
            if state["analysis"] != expected:
                raise ValueError("analysis is sealed or requires a recorded failed attempt")
            summary, tables = analyze_batch(descriptor, directory, state)
            summary["table_sha256"] = {}
            for name, rows in tables.items():
                raw = analysis.csv_bytes(rows, analysis.COLUMNS[name])
                atomic_bytes(checked(directory / (name + ".csv")), raw)
                summary["table_sha256"][name] = digest(raw)
            atomic(directory / "analysis.json", summary)
            state.update(analysis="COMPLETE", analysis_sha=sha256_file(directory / "analysis.json"))
            return {"analysis_sha": state["analysis_sha"], "decision": summary["decision"], "incomplete_arms": summary["incomplete_arms"]}
        if args.action == "best-online":
            if (state.get("best_attempted") or state["analysis"] != "COMPLETE" or state["p0_sealed"]
                    or state["publication"] != "PENDING"):
                raise ValueError("Best qualification needs sealed analysis and an unused authorization")
            if not args.synthetic:
                exact(state["analysis_sha"], args.analysis_sha or "")
                summary = independent(checked(directory / "analysis.json"), args.analysis_sha)
                if summary["decision"]["scientific"] != "BEST_ONLINE_ELIGIBLE" or summary["descriptor_sha"] != args.receipt:
                    raise ValueError("the independently bound scientific result is ineligible for Best qualification")
            state["best_attempted"] = True
            state["best_status"] = "RUNNING"
            atomic(directory / "state.json", state)
            try:
                value = online(args, descriptor, directory, state)
                if args.formal:
                    budget_check(state)
                value.update(descriptor_sha=args.receipt, analysis_sha=state["analysis_sha"],
                             arm_results_sha={entry["job"]["id"]: state["arms"][entry["job"]["id"]]["result_sha"]
                                              for entry in descriptor["arms"] if entry["job"]["mode"] == "BAL"})
                atomic(directory / "best-online.json", value)
                state["best_sha"] = sha256_file(directory / "best-online.json")
            except BaseException:
                state.update(best_status="FAILED", deployment="HOLD")
                raise
            state["best_status"] = "COMPLETE"
            state["deployment"] = value["deployment"]
            return {k: value[k] for k in ("scope", "deployment")}
        if args.action == "collect":
            if state["analysis"] != "COMPLETE" or state["publication"] != "PENDING":
                raise ValueError("collect requires completed analysis and an unpublished archive")
            summary = independent(checked(directory / "analysis.json"), state["analysis_sha"])
            if (args.formal and summary["decision"]["scientific"] == "BEST_ONLINE_ELIGIBLE"
                    and state.get("best_status") not in ("COMPLETE", "FAILED")):
                raise ValueError("Best-online decision is pending its separate authorization or a recorded outcome")
            output.parent.mkdir(parents=True, exist_ok=True)
            sealed = {**state, "publication": "ARCHIVED"}
            raw = analysis.bundle(archive_files(descriptor, directory, sealed))
            analysis.verify_bundle(raw, digest(raw), args.receipt)
            if args.formal and batch_disk(state) + (0 if output.exists() else len(raw)) > state["disk_limit"]:
                raise CreditHold("archive would exceed the original batch disk limit")
            if output.exists():
                exact(sha256_file(output), digest(raw))  # Recover publication after a durable write.
            else:
                atomic_bytes(output, raw)
            state.update(publication="ARCHIVED", archive_sha=digest(raw))
            return {"path": output.as_posix(), "archive_sha": state["archive_sha"]}
        if state["publication"] != "ARCHIVED":
            raise ValueError("verify requires a published archive")
        exact(state["archive_sha"], args.archive_sha or "")
        result = analysis.verify_bundle(output.read_bytes(), args.archive_sha, args.receipt)
        state["verification"] = "PASS"
        return {"verification": "PASS", "scientific": result["decision"]["scientific"], "archive_sha": args.archive_sha}
    except BaseException as exc:
        if args.action in ("analyze", "resume-analysis") and state["analysis"] != "COMPLETE":
            state["analysis"] = "FAILED"
        phase = "P0" if state["p0_sealed"] or preflight_action else "P1"
        state["failures"].append({"priority": phase, "stage": args.action, "exit_code": 1,
                                  "error": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
        if preflight_action:
            state["qualify"] = "FAILED"
            atomic(directory / "descriptor.json", {"plan": batch, "source": {"head": git("rev-parse", "HEAD")},
                   "arms": [], "certificate": {}, "baseline": {}, "qualification": "FAILED", **HOLD})
            state["descriptor_sha"] = sha256_file(directory / "descriptor.json")
        raise
    finally:
        if timing:
            state["gpu_seconds"] += max(0., time() - state["gpu_started"])
            state["gpu_started"] = None
        atomic(directory / "state.json", state)


def main(argv=None):
    args = arguments(argv)
    try:
        with redirect_stdout(sys.stderr):
            result = dispatch(args)
        print(analysis.encode(result).decode(), end="")
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
