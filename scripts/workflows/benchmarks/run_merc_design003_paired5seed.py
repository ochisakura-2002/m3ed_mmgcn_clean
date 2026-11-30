"""Versioned DESIGN_003 paired confirmation, from plan through verified return."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from uuid import uuid4

import torch

from scripts.analysis.models.multidag_cl.deep_integrated_003_multiseed_analysis import export, verify
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, PROJECTION_MANIFEST, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import read_completed
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import certify_seed100, certify_fusion, require
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import (
    ARMS, BASE_HEAD, BATCH_ID, CONFIG, DATE, ENDPOINT, FUSION_GROUP, GROUP, JOBS, REUSE, ROOT,
    SEED100_ARCHIVE, SEEDS, STEPS, TASK, UPDATES, job_key, recipe,
)
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import load_inputs
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR as FROZEN_CONFIG, read_frozen, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import runtime_provenance, source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical, process_diagnostics
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import causal_probe, population, profile_shape
from scripts.workflows.benchmarks.run_original_dev_alignment import environment_details
from scripts.workflows.benchmarks.run_pil_screen import PROJECTION_SHA
from utils.output_paths import resolve_output_paths

STATE = "deep_integrated_003_paired_batch_v1"
DEFAULT_FUSION = "tmp/merc_history/fusion_20261123.tar.gz"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def source_identity(formal):
    fixed = (CONFIG, ROOT / recipe()["source_config"], ROOT / FROZEN_CONFIG / "fold_identities.json",
             ROOT / F0_CONFIG, ROOT / "scripts/dev/check_workstream.py")
    inventory = source_hashes(ROOT, (Path(__file__).resolve(), *fixed))
    head = git("rev-parse", "HEAD")
    if formal:
        paths = sorted(inventory)
        require(set(git("ls-files", "--", *paths).splitlines()) == set(paths)
                and not git("diff", "--name-only", "HEAD", "--", *paths),
                "candidate import closure must be tracked and identical to its approved HEAD")
        subprocess.run(["git", "merge-base", "--is-ancestor", BASE_HEAD, head], cwd=ROOT, check=True)
    return {"git_head": head, "files_sha256": inventory}


@dataclass
class Prepared:
    identity: dict
    datasets: dict
    entries: dict
    historical: dict = None
    f0: dict = None

    def runtime(self, seed, arm, state, tape=None):
        experiment = {**HOLD, "task": TASK, "seed": seed, "arm": arm, "batch_id": state["batch_id"],
                      "mode": state["mode"], "experiment_date": state["experiment_date"],
                      "prepared_identity_sha256": state["identity_sha256"]}
        return PairedRuntime(arm, self.datasets, seed=seed, experiment=experiment, tape=tape,
                             data_identity=self.identity["data_identity"], git_head=self.identity["git_head"],
                             synthetic=state["mode"] == "synthetic")


def formal_environment(historical):
    require(os.name == "posix" and sys.platform.startswith("linux") and os.environ.get("CONDA_DEFAULT_ENV") == "m3ed_mmgcn"
            and torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "formal preflight requires Ubuntu, the registered conda environment and one visible CUDA device")
    require(torch.__version__ == "2.6.0+cu118" and torch.version.cuda == "11.8"
            and sys.version_info[:3] == (3, 9, 25) and "V100" in torch.cuda.get_device_name(0)
            and 15 * (1 << 30) <= torch.cuda.get_device_properties(0).total_memory < 17 * (1 << 30)
            and torch.get_num_threads() == 24, "formal Python/Torch/CUDA/V100/threads differ from the reviewed run")
    seed_everything("cuda:0", REUSE)
    env = {**runtime_provenance(ROOT, "cuda", (CONFIG,))["environment"], **environment_details("cuda")}
    expected = historical["environment"]
    flags = ("cublas_workspace_config", "cuda_visible_devices", "cuda_matmul_allow_tf32", "cudnn",
             "cudnn_allow_tf32", "cudnn_benchmark", "cudnn_deterministic", "gpu",
             "gpu_compute_capability", "gpu_driver", "packages", "torch_deterministic_algorithms", "torch_threads")
    diagnostics = process_diagnostics()
    require(all(canonical(env[k]) == canonical(expected[k]) for k in flags)
            and diagnostics["math_environment"] == historical["math_environment"],
            "numeric CUDA/math environment differs from the reviewed DESIGN_003 history")
    return {**env, "process_diagnostics": diagnostics, "cuda_total_bytes": torch.cuda.get_device_properties(0).total_memory}


def prepare(mode, *, paths=None, approved_head=None):
    formal = mode == "formal"
    identity = {**HOLD, **source_identity(formal), "task": TASK, "recipe": recipe(), "mode": mode}
    if not formal:
        datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
        observed = population(datasets)
        identity.update(data_identity={"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(observed)},
                        environment={"python": sys.version, "torch": str(torch.__version__), "threads": torch.get_num_threads()})
        return Prepared(identity, datasets, observed)
    require(approved_head == identity["git_head"], "approved HEAD differs from the full current HEAD")
    subprocess.run([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"], cwd=ROOT, check=True)
    hist = certify_seed100(Path(paths["seed100_archive"]))
    identity["environment"] = formal_environment(hist)
    identity["frozen_f0_source"] = verify_frozen_source()
    f0 = certify_fusion(Path(paths["fusion_archive"]), hist, runs_root=Path(paths["f0_runs_root"]))
    projection_dir = Path(paths["projection_dir"])
    require(read_json(projection_dir / PROJECTION_MANIFEST)["sha256"] == PROJECTION_SHA,
            "projection input SHA differs from the frozen Train/Dev asset")
    frozen, _ = read_frozen(ROOT)
    history_ref = {"data_identity": hist["data_identity"], "batch_pairing": hist["ids"][ARMS[0]]["batch_pairing"]}
    datasets, observed, projection, _ = load_inputs(
        projection_dir, frozen, history_ref, {"predictions": hist["f0_bridge"]["predictions"]})
    require(list(observed["dev"]) == hist["entries"], "loaded Dev IDs/gold differ from the historical four-arm archive")
    identity.update(data_identity=hist["data_identity"], projection=projection, inputs=paths,
                    seed100_history=hist["certificate"],
                    f0_history={str(s): {k: r[k] for k in ("status", "reason", "best_sha256", "head") if k in r}
                                for s, r in f0.items()})
    # Serialize tuple-compatible metadata once so a later receipt compares by value.
    return Prepared(json.loads(canonical(identity)), datasets, observed, hist, f0)


def state_for(args, prepared, epochs):
    jobs = {job_key(s, a): {"status": "CERTIFIED_REUSE" if s == REUSE and args.mode == "formal" else "PENDING"}
            for s in SEEDS for a in ARMS}
    return {**HOLD, "schema": STATE, "task": TASK, "mode": args.mode, "batch_id": args.batch_id,
            "experiment_date": args.experiment_date, "identity": prepared.identity,
            "identity_sha256": json_identity(prepared.identity), "jobs": jobs, "epochs": epochs,
            "events": [], "phase": "prepared", "planned_formal_updates": UPDATES if args.mode == "formal" else 0}


def validate_state(state, args):
    validate_hold(state)
    require(state["schema"] == STATE and state["task"] == TASK and state["mode"] == args.mode
            and state["batch_id"] == args.batch_id and state["experiment_date"] == args.experiment_date
            and state["identity_sha256"] == json_identity(state["identity"])
            and set(state["jobs"]) == {job_key(seed, arm) for seed in SEEDS for arm in ARMS},
            "batch state identity or job grid differs")
    require(state["mode"] != "formal" or (
        state["epochs"] == ENDPOINT and state["planned_formal_updates"] == UPDATES
        and all(state["jobs"][job_key(REUSE, a)]["status"] == "CERTIFIED_REUSE" for a in ARMS)),
        "formal seed100 or optimizer budget state differs")
    return state


def locate(args):
    formal = args.mode == "formal"
    base = ROOT / ("outputs" if formal else "tmp/design003_paired5seed")
    paths = resolve_output_paths(output_base=base, experiment_date=args.experiment_date,
                                 experiment_group=GROUP if formal else GROUP + "_cpu", batch_id=args.batch_id)
    for path in (base, paths.runs_root, paths.manifest_root, paths.analysis_root):
        require(path.resolve() == path, f"refusing redirected output path {path}")
    return paths


def job_path(paths, seed, arm):
    return paths.runs_root / f"{arm.lower().replace('-', '_')}_s{seed}_{paths.manifest_root.name}"


def archive_path(paths):
    return paths.analysis_root.with_name(paths.manifest_root.name + ".tar.gz")


def read_state(paths, args):
    return validate_state(read_json(paths.manifest_root / "state.json"), args)


def write_event(state, path, phase, **details):
    state["phase"] = phase
    state["events"].append({"phase": phase, "utc": datetime.now(timezone.utc).isoformat(), **details})
    write_json_atomic(path, state)


def failure(state, file, phase, exc, *, job=None):
    if job is not None:
        state["jobs"][job]["status"] = "INTERRUPTED"
    write_event(state, file, phase, job=job, error_type=type(exc).__name__, error=str(exc), trace=traceback.format_exc())


def inspect_pairs(prepared, state, *, profile=False):
    tapes, initial, probes, resources = {}, {}, {}, {}
    formal = state["mode"] == "formal"
    lengths = Counter(did for _, did, _ in prepared.entries["train"])
    maximal = max(Counter(did for _, did, _ in prepared.entries["dev"]).values())
    profile_lengths = max(max(lengths.values()), maximal)
    for seed in SEEDS:
        if formal and seed == REUSE:
            tapes[str(seed)] = prepared.historical["tape"]
            continue
        left_parameters = None
        for arm in ARMS:
            key = job_key(seed, arm)
            runtime = prepared.runtime(seed, arm, state)
            tape = runtime.audit_sampler(epochs=state["epochs"])
            probes[key] = causal_probe(runtime)
            initial[key] = runtime.initialization
            actual = {name: tensor.detach().cpu().clone() for name, tensor in runtime.model.named_parameters()}
            if left_parameters is None:
                left_parameters = actual
            else:
                require(left_parameters.keys() == actual.keys()
                        and all(torch.equal(value, actual[name]) for name, value in left_parameters.items()),
                        f"N0/P initial tensors differ for seed {seed}")
            if str(seed) in tapes:
                require(tapes[str(seed)] == tape and initial[job_key(seed, ARMS[0])] == initial[key],
                        f"paired initialization or sampler differs for seed {seed}")
            tapes[str(seed)] = tape
            if profile and arm not in resources:
                typical = [lengths[d] for d in tape["train"]["1"][0]["dialogue_ids"]]
                shapes = {"padded_full_upper_bound": [profile_lengths] * 16, "representative_full": typical,
                          "padded_remainder_upper_bound": [profile_lengths] * 4}
                measured, failed = {}, None
                for name, lengths_to_test in shapes.items():
                    try:
                        measurement = profile_shape(runtime, lengths_to_test)
                    except torch.cuda.OutOfMemoryError as error:
                        failed = {"shape": name, "error": str(error), "type": "OutOfMemoryError"}
                        break
                    measured[name] = measurement
                    if not measurement["resource_pass"]:
                        failed = {"shape": name, "type": "ESTIMATED_MEMORY_LIMIT"}
                        break
                resources[arm] = {"profile_seed": seed, "measurements": measured,
                                  "covered_seeds": [s for s in SEEDS if s != REUSE],
                                  "scope": "shape-only FP32 fwd/bwd/eval; AdamW memory estimated; zero updates",
                                  "status": "PASS" if failed is None else "FAIL", "failure": failed}
            del runtime
            if formal:
                gc.collect()
                torch.cuda.empty_cache()
    hashes = {row["all_sha256"] for row in initial.values()}
    if formal:
        hashes.add(prepared.historical["ids"][ARMS[0]]["initialization"]["all_sha256"])
    require(len(hashes) == len(SEEDS) and len({json_identity(t["train"]) for t in tapes.values()}) == len(SEEDS),
            "distinct registered seeds must produce distinct initialization and Train sampler")
    if formal:
        for seed, record in prepared.f0.items():
            if "pairing" in record:
                sampler = tapes[str(seed)]
                pairing = record["pairing"]
                match = all([b["sha256"] for b in rows] == pairing["train"][epoch]["batch_sha256"]
                            for epoch, rows in sampler["train"].items())
                match &= [b["sha256"] for b in sampler["dev"]["1"]] == pairing["dev"]["batch_sha256"]
                if not match:
                    record.update(status="INVALID", reason="same-seed historical tape differs from the frozen loader")
                record["tape_match"] = bool(match)
    return tapes, initial, probes, resources


def input_paths(args):
    return {key: str(Path(getattr(args, key)).resolve()) for key in (
        "projection_dir", "seed100_archive", "fusion_archive", "f0_runs_root")}


def preflight(args, paths):
    require(os.name == "posix" and sys.platform.startswith("linux"), "formal preflight requires the registered Ubuntu host")
    base = paths.manifest_root
    paths.experiment_root.mkdir(parents=True, exist_ok=True)
    file = base / "state.json"
    with batch_lock(paths.experiment_root / ".gpu.lock"):
        require(not any(os.path.lexists(job_path(paths, s, a)) for s, a in JOBS),
                "a formal run already uses this batch ID")
        base.mkdir(parents=True, exist_ok=False)
        pending = {**HOLD, "task": TASK, "batch_id": args.batch_id, "phase": "preflight_running", "events": []}
        write_json_atomic(file, pending)
        state = pending
        try:
            approved = args.approved_head
            prepared = prepare("formal", paths=input_paths(args), approved_head=approved)
            state = state_for(args, prepared, ENDPOINT)
            tapes, initial, causal, resources = inspect_pairs(prepared, state, profile=True)
            status = "PASS"
            if any(row["status"] != "PASS" for row in resources.values()):
                status = "FAIL"
            elif any(row["status"] == "INVALID" for row in prepared.f0.values()):
                status = "PARTIAL"
            history = {str(s): {k: r[k] for k in ("status", "reason", "tape_match", "best_sha256") if k in r}
                       for s, r in prepared.f0.items()}
            receipt = {**HOLD, "task": TASK, "batch_id": args.batch_id, "experiment_date": args.experiment_date,
                       "status": status, "git_head": approved, "identity_sha256": state["identity_sha256"],
                       "optimizer_updates": 0, "tape_sha256": json_identity(tapes), "initialization": initial,
                       "causality": causal, "resources": resources, "f0_disposition": history,
                       "seed100_history": prepared.historical["certificate"]}
            write_json_atomic(base / "sampler_tapes.json", tapes)
            write_json_atomic(base / "preflight.json", receipt)
            state["preflight_sha256"] = sha256_file(base / "preflight.json")
            state["preflight_status"] = status
            write_event(state, file, "preflight_passed" if status == "PASS" else "preflight_review")
            print(canonical(receipt))
            return 0 if status == "PASS" else 2
        except (Exception, KeyboardInterrupt) as exc:
            failure(state, file, "preflight_failed", exc)
            raise


def approve_receipt(args, paths, state):
    file = paths.manifest_root / "preflight.json"
    receipt = read_json(file)
    validate_hold(receipt)
    require(args.approved_head == receipt["git_head"] == state["identity"]["git_head"]
            and args.preflight_sha == state["preflight_sha256"] == sha256_file(file)
            and receipt["status"] == "PASS" and receipt["optimizer_updates"] == 0
            and receipt["task"] == TASK and receipt["batch_id"] == args.batch_id
            and receipt["experiment_date"] == args.experiment_date
            and receipt["identity_sha256"] == state["identity_sha256"],
            "formal execution requires the reviewed full HEAD and exact matching PASS preflight SHA")
    return receipt


def publish(paths, state, prepared, tapes, results, receipt):
    archive = archive_path(paths)
    if not archive.exists():
        require(not os.path.lexists(paths.analysis_root), "analysis directory already exists without its verified archive")
        staging = paths.analysis_root.with_name(f".{paths.manifest_root.name}.staging-{uuid4().hex}")
        pending = staging.with_suffix(staging.suffix + ".tar.gz")
        try:
            export(staging, pending, results=results, expected=prepared.entries["dev"], dev=prepared.datasets["dev"],
                   state=state, tapes=tapes, historical=prepared.historical, f0=prepared.f0,
                   receipt=paths.manifest_root / "preflight.json" if receipt else None)
            verified = verify(pending)
            require(verified["identity_sha256"] == state["identity_sha256"], "published archive identity differs")
            os.link(pending, archive)
        finally:
            pending.unlink(missing_ok=True)
            # Failed exports keep their unique staging path for audit.
        staging.rename(paths.analysis_root)
    result = verify(archive)
    require(result["identity_sha256"] == state["identity_sha256"] and result["batch_id"] == state["batch_id"],
            "existing archive belongs to another batch")
    state.update(archive={**result, "path": str(archive)}, analysis_export="COMPLETE", analysis_bundle="PASS",
                 plot_ready="YES")
    return state["archive"]


def execute(args, paths):
    formal = args.mode == "formal"
    fresh = args.command == "smoke"
    initial_run = args.command == "run"
    analysis_only = args.command == "resume-analysis"
    base = paths.manifest_root
    file = base / "state.json"
    if fresh:
        base.mkdir(parents=True, exist_ok=False)
    active = None
    with batch_lock(paths.experiment_root / ".gpu.lock" if formal else base / ".smoke.lock"), batch_lock(base / ".lock"):
        if fresh:
            prepared = prepare("synthetic")
            state = state_for(args, prepared, args.epochs)
            tapes, init, causal, _ = inspect_pairs(prepared, state)
            write_json_atomic(base / "sampler_tapes.json", tapes)
            write_json_atomic(base / "synthetic_preflight.json", {**HOLD, "task": TASK, "initialization": init,
                              "causality": causal, "optimizer_updates": 0, "tape_sha256": json_identity(tapes)})
            write_json_atomic(file, state)
        else:
            state = read_state(paths, args)
            require(state["phase"] != "complete", "batch already complete; use collect")
            jobs = [row["status"] for row in state["jobs"].values()]
            if initial_run:
                require(state["phase"] == "preflight_passed" and all(s in ("PENDING", "CERTIFIED_REUSE") for s in jobs)
                        and not any(os.path.lexists(job_path(paths, s, a)) for s, a in JOBS),
                        "batch was already started or has an existing run; use the appropriate resume entry")
            if analysis_only:
                require(all(s in ("COMPLETE", "CERTIFIED_REUSE") for s in jobs), "analysis resume needs every run complete")
            if not initial_run and not analysis_only:
                require(state["phase"] in ("training", "training_interrupted"),
                        "batch is not in an interrupted training phase")
        receipt = approve_receipt(args, paths, state) if formal else None
        if not fresh:
            prepared = prepare(args.mode, paths=state["identity"].get("inputs"), approved_head=args.approved_head)
            require(json_identity(prepared.identity) == state["identity_sha256"], "prepared identity changed since launch")
            tapes = read_json(base / "sampler_tapes.json")
            if not formal:
                init = read_json(base / "synthetic_preflight.json")["initialization"]
        if formal:
            require(json_identity(tapes) == receipt["tape_sha256"], "approved sampler tape changed")
            init = receipt["initialization"]
            free, _ = torch.cuda.mem_get_info(0)
            required = max(shape["estimated_required_bytes"] for profile in receipt["resources"].values()
                           for shape in profile["measurements"].values())
            require(free >= required, "current GPU memory is below the reviewed preflight resource requirement")
            for seed, record in prepared.f0.items():
                approved = receipt["f0_disposition"][str(seed)]
                require(record["status"] == approved["status"] and record.get("best_sha256") == approved.get("best_sha256"),
                        f"F0 seed {seed} evidence differs from preflight")
                if "tape_match" in approved:
                    record["tape_match"] = approved["tape_match"]
        results = {}
        new_jobs = JOBS if formal else tuple((seed, arm) for seed in SEEDS for arm in ARMS)
        try:
            write_event(state, file, "analysis" if analysis_only else "training")
            for seed, arm in new_jobs:
                key, run = job_key(seed, arm), job_path(paths, seed, arm)
                status = state["jobs"][key]["status"]
                runtime = prepared.runtime(seed, arm, state, tapes[str(seed)])
                require(runtime.initialization == init[key], "runtime initialization differs from preflight")
                if status == "COMPLETE" or (status in ("RUNNING", "INTERRUPTED") and (run / "result.json").is_file()):
                    if status == "COMPLETE":
                        require(state["jobs"][key]["result_sha256"] == sha256_file(run / "result.json"),
                                "completed result differs from the committed batch identity")
                    result = read_completed(runtime, run, epochs=state["epochs"])
                else:
                    active = key
                    require(not analysis_only and status in ("PENDING", "RUNNING", "INTERRUPTED")
                            and not (status == "PENDING" and os.path.lexists(run)),
                            "unexpected job identity or existing unclaimed run directory")
                    state["jobs"][key]["status"] = "RUNNING"
                    write_json_atomic(file, state)
                    stop = args.interrupt_after_epoch if fresh else None
                    result = train_arm(runtime, run, epochs=state["epochs"],
                                       resume=status != "PENDING" and run.exists(), stop_after=stop)
                    if result is None:
                        state["jobs"][key].update(status="INTERRUPTED", committed_epoch=runtime.epoch)
                        write_event(state, file, "training_interrupted", job=key, synthetic_injection=True)
                        return 0
                    result = read_completed(runtime, run, epochs=state["epochs"])
                state["jobs"][key] = {"status": "COMPLETE", "best_epoch": result["best_epoch"],
                                      "updates": result["optimizer_steps"], "result_sha256": sha256_file(run / "result.json")}
                require(result["history"][0]["steps"][0]["rng_before_sha256"] ==
                        json_identity(init[key]["first_update_rng"]), "first optimizer update RNG differs from preflight")
                write_json_atomic(file, state)
                results[seed, arm] = result
                active = None
                del runtime
            require(not formal or sum(r["optimizer_steps"] for r in results.values()) == UPDATES,
                    "total new formal optimizer updates differ")
            write_event(state, file, "analysis")
        except (Exception, KeyboardInterrupt) as exc:
            failure(state, file, "analysis_failed" if analysis_only else "training_interrupted", exc, job=active)
            raise
        if fresh and args.defer_analysis:
            return 0
        try:
            print(canonical(publish(paths, state, prepared, tapes, results, receipt)))
            write_event(state, file, "complete")
        except (Exception, KeyboardInterrupt) as exc:
            failure(state, file, "analysis_failed", exc)
            raise
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    check = sub.add_parser("history")
    check.add_argument("--seed100-archive", type=Path, required=True)
    check.add_argument("--fusion-archive", type=Path)
    check.add_argument("--f0-runs-root", type=Path)
    check.add_argument("--report", type=Path)
    check = sub.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("--redraw-dir", type=Path)
    for command in ("smoke", "preflight", "run", "status", "resume-training", "resume-analysis", "collect"):
        cli = sub.add_parser(command)
        cli.add_argument("--experiment-date", default=DATE)
        cli.add_argument("--batch-id", default=BATCH_ID)
        if command in ("status", "resume-training", "resume-analysis", "collect"):
            cli.add_argument("--mode", choices=("formal", "synthetic"), default="formal")
        else:
            cli.set_defaults(mode="synthetic" if command == "smoke" else "formal")
        if command == "preflight":
            cli.add_argument("--projection-dir", type=Path, required=True)
            cli.add_argument("--seed100-archive", type=Path, default=ROOT / SEED100_ARCHIVE)
            cli.add_argument("--fusion-archive", type=Path, default=ROOT / DEFAULT_FUSION)
            cli.add_argument("--f0-runs-root", type=Path, default=ROOT / FUSION_GROUP / "runs")
        if command in ("preflight", "run", "resume-training", "resume-analysis"):
            cli.add_argument("--approved-head")
        if command in ("run", "resume-training", "resume-analysis"):
            cli.add_argument("--preflight-sha")
        if command == "smoke":
            cli.add_argument("--epochs", type=int, choices=(1, 2, 3), default=2)
            cli.add_argument("--interrupt-after-epoch", type=int)
            cli.add_argument("--defer-analysis", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(canonical({**HOLD, "recipe": recipe(), "formal_jobs": [job_key(*job) for job in JOBS],
                         "formal_updates": UPDATES, "epochs": ENDPOINT, "steps_per_epoch": STEPS,
                         "archive_seed100_only": REUSE, "batch_id": BATCH_ID}))
        return 0
    if args.command == "history":
        hist = certify_seed100(args.seed100_archive)
        fusion = certify_fusion(args.fusion_archive, hist, runs_root=args.f0_runs_root)
        report = {**HOLD, "task": TASK, "seed100": hist["certificate"],
                  "f0": {str(seed): {**{k: v for k, v in result.items() if k not in ("trajectory", "Best", "pairing")},
                                     **({"metrics": result["Best"]["metrics"], "best_epoch": result["Best"]["epoch"],
                                         "sampler_evidence_sha256": json_identity(result["pairing"])}
                                        if "Best" in result else {})} for seed, result in fusion.items()}}
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(args.report, report)
        print(canonical(report))
        return 2 if any(r["status"] == "INVALID" for r in fusion.values()) else 0
    if args.command == "verify":
        print(canonical(verify(args.archive, redraw=args.redraw_dir)))
        return 0
    if args.mode == "synthetic":
        torch.set_num_threads(1)
    elif args.command in ("preflight", "run", "resume-training", "resume-analysis"):
        if not re.fullmatch("[0-9a-f]{40}", args.approved_head or ""):
            parser.error("formal execution requires --approved-head with a full Git SHA")
        if args.command != "preflight" and not re.fullmatch("[0-9a-f]{64}", args.preflight_sha or ""):
            parser.error("formal run or resume requires the reviewed --preflight-sha")
    if args.command == "smoke" and args.interrupt_after_epoch is not None:
        if not 1 <= args.interrupt_after_epoch < args.epochs or args.defer_analysis:
            parser.error("inject an interruption before the final fixture epoch, or defer analysis")
    paths = locate(args)
    if args.command in ("status", "collect"):
        base = paths.manifest_root
        state = read_json(base / "state.json")
        if args.command == "collect":
            validate_state(state, args)
            require(state["phase"] == "complete", "collect requires the completed verified archive")
            checked = verify(archive_path(paths))
            require(checked["archive_sha256"] == state["archive"]["archive_sha256"], "collected archive differs from state")
            state = {**checked, "path": str(archive_path(paths))}
        else:
            for seed in SEEDS:
                for arm in ARMS:
                    job = state.get("jobs", {}).get(job_key(seed, arm), {})
                    mark = job_path(paths, seed, arm) / "progress.json"
                    if job.get("status") in ("RUNNING", "INTERRUPTED") and mark.is_file():
                        progress = read_json(mark)
                        if progress["seed"] == seed and progress["arm"] == arm:
                            job["last_reported_commit"] = progress
        print(canonical(state))
        return 0
    if args.command == "preflight":
        return preflight(args, paths)
    require(args.mode == "synthetic" or (os.name == "posix" and sys.platform.startswith("linux")),
            "formal execution requires the registered Ubuntu host")
    return execute(args, paths)


if __name__ == "__main__":
    raise SystemExit(main())
