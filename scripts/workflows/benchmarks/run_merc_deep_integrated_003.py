"""Plan, preflight, train, recover and verify the DESIGN_003 seed100 batch."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4

import torch

from datasets.iemocap.tav_full_audit_dataset import DIMS, collate
from models.multidag_cl.deep_integrated_003.model import ADDITIVE, ARMS, ORIGINAL, PRODUCT
from scripts.analysis.models.multidag_cl.deep_integrated_003_analysis import export_bundle, render_figures, verify_bundle
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import (
    HistoryUnavailable, certify_d_archive, certify_e1, certify_f0, read_registered_history, verify_frozen_source,
)
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input, objectives, read_completed
from scripts.runtime.multidag_cl_deep_integrated_003.spec import (
    CONFIG_PATH, ENDPOINT, GROUP, PARAMETERS, ROOT, SEED, STEPS, TASK, load_recipe,
)
from scripts.runtime.multidag_cl_e1.history import failure_class
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical
from utils.output_paths import resolve_output_paths

STATE_SCHEMA = "deep_integrated_003_batch_v1"
SMOKE_GROUP = GROUP + "_synthetic"
GIB = 1 << 30


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def source_identity(*, formal):
    inventory = source_hashes(ROOT, (Path(__file__).resolve(), CONFIG_PATH))
    paths = tuple(sorted(inventory))
    head = git("rev-parse", "HEAD")
    if formal and (set(git("ls-files", "--", *paths).splitlines()) != set(paths)
                   or git("diff", "--name-only", "HEAD", "--", *paths)):
        raise ValueError("candidate import closure must be tracked and match the approved HEAD")
    return {"git_head": head, "files_sha256": inventory}


def population(datasets):
    return {split: [(uid, sample["dialogue_id"], int(label)) for sample in dataset
                    for uid, label in zip(sample["utterance_ids"], sample["labels"])]
            for split, dataset in datasets.items()}


@dataclass
class Prepared:
    datasets: dict
    entries: dict
    identity: dict
    historical_pairing: dict = None
    historical: dict = None

    def runtime(self, arm, args):
        synthetic = self.identity["mode"] == "synthetic"
        experiment = {**HOLD, "task": TASK, "arm": arm, "batch_id": args.batch_id,
                      "experiment_date": args.experiment_date, "mode": self.identity["mode"],
                      "prepared_identity_sha256": json_identity(self.identity)}
        return CandidateRuntime(arm, self.datasets, experiment=experiment,
                                data_identity=self.identity["data_identity"], git_head=self.identity["git_head"],
                                device="cpu" if synthetic else "cuda", synthetic=synthetic,
                                historical_pairing=self.historical_pairing)


def prepare(args, recipe, *, formal):
    identity = {**HOLD, **source_identity(formal=formal), "task": TASK, "recipe": recipe,
                "mode": "formal" if formal else "synthetic",
                "environment": {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
                                "threads": torch.get_num_threads()}}
    if not formal:
        datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
        entries = population(datasets)
        identity["data_identity"] = {"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)}
        return Prepared(datasets, entries, identity)
    if os.name != "posix" or not torch.cuda.is_available():
        raise ValueError("formal modes require the registered Ubuntu CUDA environment")
    if args.approved_head != identity["git_head"]:
        raise ValueError("--approved-head does not match the full current Git HEAD")
    subprocess.run([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"], cwd=ROOT, check=True)
    datasets, entries, reference, baseline, certificate = certify_f0(args.projection_dir, git_head=args.approved_head)
    identity.update(data_identity=reference["data_identity"], history_certificate=certificate,
                    f0_trajectory_sha256=json_identity(baseline["history"]),
                    old_original={"status": "UNAVAILABLE_UNCERTIFIED"})
    historical = {"F0/D0": baseline}
    if args.e1_archive is None or not args.e1_archive.exists():
        if args.e1_archive is not None and os.path.lexists(args.e1_archive):
            raise ValueError("E1 archive path is invalid")
        identity["e1_b0"] = {"status": "ASSET_UNAVAILABLE", "reviewed_summary_wf1": .7055277932627784}
    else:
        receipt, historical["E1 B0"] = certify_e1(args.e1_archive, expected_dev=entries["dev"])
        identity["e1_b0"] = {"status": "CERTIFIED_ARCHIVE", **receipt}
    return Prepared(datasets, entries, identity, reference["batch_pairing"], historical)


def synthetic_batch(lengths, *, seed=SEED):
    rng = torch.Generator().manual_seed(seed)
    samples = []
    for i, length in enumerate(lengths):
        did = f"probe_dialogue_{i}"
        samples.append({"dialogue_id": did, "utterance_ids": [f"{did}_{j}" for j in range(length)],
            **{key: torch.randn(length, width, generator=rng) for key, width in DIMS.items()},
            "speaker_ids_int": torch.arange(length) % 2, "labels": torch.arange(length) % 6, "split": "train"})
    return collate(samples)


@torch.no_grad()
def causal_probe(runtime):
    model = runtime.model.eval()
    batch = synthetic_batch([6, 4])
    inputs = checked_input(batch, runtime.device)
    baseline = model(**inputs)
    prefix = {key: tensor[:1, :3].clone() for key, tensor in inputs.items() if key != "lengths"}
    prefix["lengths"] = inputs["lengths"].new_tensor([3])
    future = {k: v.clone() for k, v in inputs.items()}
    for name in DIMS:
        future[name][0, 3:] *= -2
    future["speaker_ids_int"][0, 3:] ^= 1
    changed = model(**future)
    cropped = model(**prefix)
    original = baseline.logits_ta[:1, :3]
    errors = {}
    for label, values in (("prefix", cropped.logits_ta), ("future_perturbation", changed.logits_ta[:1, :3])):
        torch.testing.assert_close(original, values, atol=2e-6, rtol=2e-5)
        errors[label] = float((original - values).abs().max())
    if not torch.isfinite(baseline.logits_ta).all() or torch.count_nonzero(baseline.logits_ta[~baseline.mask]):
        raise ValueError("causality probe produced invalid FP32 padding or logits")
    return {"max_absolute_errors": errors, "fp32": str(baseline.logits_ta.dtype) == "torch.float32"}


def profile_shape(runtime, lengths):
    device = runtime.device
    model = runtime.model
    batch = synthetic_batch(lengths)
    free_before, total = torch.cuda.mem_get_info(device)
    reserved_before = torch.cuda.memory_reserved(device)
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    def sync_elapsed(start):
        wait = perf_counter()
        torch.cuda.synchronize(device)
        return perf_counter() - start, perf_counter() - wait

    start = perf_counter()
    output, hard_ce = runtime.forward_batch(batch, split="train")
    forward, forward_sync = sync_elapsed(start)
    losses, _ = objectives(output, batch["labels"].to(device), hard_ce)
    start = perf_counter()
    losses["objective"].backward()
    backward, backward_sync = sync_elapsed(start)
    parameters = tuple(model.parameters())
    if not torch.isfinite(losses["objective"]) or any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
        raise ValueError("resource probe produced a nonfinite FP32 result")
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    params = sum(p.numel() * p.element_size() for p in parameters)
    adam = 2 * params + 4 * len(parameters)
    transient = 2 * params
    headroom = max(GIB, round(.1 * total))
    available = free_before + reserved_before
    required = max(allocated + adam + transient, reserved) + headroom
    del output, losses, hard_ce
    model.zero_grad(set_to_none=True)
    start = perf_counter()
    with torch.no_grad():
        runtime.model.eval()
        runtime.model(**checked_input(batch, device))
    evaluation, evaluation_sync = sync_elapsed(start)
    if runtime.optimizer_steps or runtime.optimizer.state:
        raise ValueError("resource probe modified optimizer state")
    return {"batch": len(lengths), "max_length": max(lengths), "lengths": lengths, "dtype": "float32",
            "peak_allocated": max(allocated, torch.cuda.max_memory_allocated(device)),
            "peak_reserved": max(reserved, torch.cuda.max_memory_reserved(device)),
            "device_free_before": free_before, "device_total": total, "pytorch_reserved_before": reserved_before,
            "adamw_state_bytes_estimate": adam, "extra_temporary_bytes_estimate": transient,
            "safety_margin_bytes": headroom, "estimated_required_bytes": required,
            "device_budget_bytes": available, "resource_pass": required <= available,
            "forward_seconds": forward, "backward_seconds": backward, "evaluation_seconds": evaluation,
            "forward_sync_seconds": forward_sync, "backward_sync_seconds": backward_sync,
            "evaluation_sync_seconds": evaluation_sync, "optimizer_updates": 0}


def resource_preflight(prepared, args, tape, progress_dir):
    train = Counter(did for _, did, _ in prepared.entries["train"])
    dev = Counter(did for _, did, _ in prepared.entries["dev"])
    fit_batches = [list(train.values())[i:i + 16] for i in range(0, len(train), 16)]
    dev_batches = [list(dev.values())[i:i + 16] for i in range(0, len(dev), 16)]
    real_batches = [[train[did] for did in batch["dialogue_ids"]]
                    for epoch in tape["train"].values() for batch in epoch]
    full_batches = sorted((lengths for lengths in real_batches if len(lengths) == 16), key=max)
    shapes = {"max_full": [max(train.values())] * 16,
              "max_observed": max(full_batches, key=max),
              "typical": full_batches[len(full_batches) // 2],
              "remainder": max((b for b in real_batches if len(b) == 4), key=max)}
    profiles, initialization = {}, {}
    for arm in ARMS:
        runtime = prepared.runtime(arm, args)
        initialization[arm] = runtime.initialization
        causal = causal_probe(runtime)
        measurements = {}
        failure = None
        for name, lengths in shapes.items():
            try:
                measurements[name] = profile_shape(runtime, lengths)
            except torch.cuda.OutOfMemoryError as error:
                failure = {"shape": name, "class": type(error).__name__, "message": str(error),
                           "allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
                break
            if not measurements[name]["resource_pass"]:
                failure = {"shape": name, "class": "ESTIMATED_MEMORY_LIMIT"}
                break
        typical = measurements.get("typical")
        cost = None
        if failure is None and typical is not None:
            worst = measurements["max_full"]
            cost = {"train_epoch_typical_seconds": STEPS * (typical["forward_seconds"] + typical["backward_seconds"]),
                    "train_epoch_max_probe_seconds": STEPS * (worst["forward_seconds"] + worst["backward_seconds"]),
                    "fit_epoch_typical_seconds": len(fit_batches) * typical["evaluation_seconds"],
                    "dev_epoch_typical_seconds": len(dev_batches) * typical["evaluation_seconds"],
                    "fit_epoch_max_lengths": [max(b) for b in fit_batches],
                    "dev_epoch_max_lengths": [max(b) for b in dev_batches]}
            cost["train_fit_dev_total_typical_seconds"] = ENDPOINT * sum(cost[k] for k in (
                "train_epoch_typical_seconds", "fit_epoch_typical_seconds", "dev_epoch_typical_seconds"))
            cost["estimation_scope"] = "FP32 forward/backward and inference; excludes optimizer, diagnostics and I/O"
        profiles[arm] = {"status": "RESOURCE_BLOCKED" if failure else "PASS", "failure": failure,
                         "causality": causal, "measurements": measurements, "cost": cost}
        write_json_atomic(progress_dir / f"resource_{arm.lower()}.json", {**HOLD, "arm": arm, **profiles[arm]})
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
    if (initialization[ADDITIVE] != initialization[PRODUCT]
            or initialization[PRODUCT]["shared_sha256"] != initialization[ORIGINAL]["shared_sha256"]):
        raise ValueError("candidate initialization pairing differs")
    return profiles, initialization


def now():
    return datetime.now(timezone.utc).isoformat()


def make_state(args, prepared, epochs):
    return {**HOLD, "schema": STATE_SCHEMA, "task": TASK, "mode": prepared.identity["mode"],
            "batch_id": args.batch_id, "experiment_date": args.experiment_date, "epochs": epochs,
            "identity": prepared.identity, "identity_sha256": json_identity(prepared.identity),
            "phase": "pending", "arms": dict.fromkeys(ARMS, "PENDING"), "events": [], "created_utc": now()}


def record_error(state, file, phase, error):
    failure = "ASSET_UNAVAILABLE" if isinstance(error, HistoryUnavailable) else failure_class(error)
    state.update(phase=phase, failure={"type": type(error).__name__, "class": failure,
                 "message": str(error), "traceback": traceback.format_exc(), "time_utc": now()})
    write_json_atomic(file, state)


def preflight(args, paths, recipe):
    base = paths.manifest_root
    if any(os.path.lexists(run_path(paths, args, arm)) for arm in ARMS):
        raise ValueError("a candidate run directory already uses this batch ID")
    base.mkdir(parents=True, exist_ok=False)
    state_file = base / "state.json"
    with batch_lock(base / ".lock"):
        state = {**HOLD, "schema": STATE_SCHEMA, "task": TASK, "mode": "formal", "batch_id": args.batch_id,
                 "experiment_date": args.experiment_date, "phase": "preflight_running",
                 "epochs": ENDPOINT, "arms": dict.fromkeys(ARMS, "PENDING")}
        write_json_atomic(state_file, state)
        try:
            prepared = prepare(args, recipe, formal=True)
            state = make_state(args, prepared, ENDPOINT)
            runtime = prepared.runtime(ARMS[0], args)
            tape = runtime.audit_sampler()
            del runtime
            tape_path = base / "sampler_tape.json"
            write_json_atomic(tape_path, tape)
            profiles, initialization = resource_preflight(prepared, args, tape, base)
            blocked = {arm for arm, row in profiles.items() if row["status"] != "PASS"}
            status = "PASS" if not blocked else "PARTIAL" if blocked == {ORIGINAL} else "FAIL"
            if blocked:
                for arm in blocked:
                    state["arms"][arm] = "RESOURCE_BLOCKED"
            receipt = {**HOLD, "task": TASK, "batch_id": args.batch_id, "experiment_date": args.experiment_date,
                       "identity_sha256": state["identity_sha256"], "git_head": args.approved_head,
                       "status": status, "optimizer_updates": 0, "sampler_sha256": sha256_file(tape_path),
                       "profiling": profiles, "initialization": initialization,
                       "remaining_plan_if_approved": {"arms": list(ARMS[:3]), "updates": 630}
                       if status == "PARTIAL" else None}
            receipt_path = base / "preflight.json"
            write_json_atomic(receipt_path, receipt)
            state.update(phase="preflight_passed" if status == "PASS" else "preflight_review",
                         preflight_sha256=sha256_file(receipt_path), preflight_status=status)
            write_json_atomic(state_file, state)
            print(canonical(receipt))
            return 0 if status == "PASS" else 2
        except (Exception, KeyboardInterrupt) as error:
            record_error(state, state_file, "preflight_failed", error)
            raise


def run_path(paths, args, arm):
    return paths.runs_root / f"{arm.lower().replace('-', '_')}_s100_{args.batch_id}"


def archive_path(paths, args):
    return paths.analysis_root.with_name(args.batch_id + ".tar.gz")


def read_batch(args, paths):
    state = read_json(paths.manifest_root / "state.json")
    validate_hold(state)
    if (state["schema"] != STATE_SCHEMA or state["task"] != TASK or state["batch_id"] != args.batch_id
            or state["experiment_date"] != args.experiment_date or state["mode"] != args.mode):
        raise ValueError("batch manifest identity differs from CLI arguments")
    if "identity" in state and state["identity_sha256"] != json_identity(state["identity"]):
        raise ValueError("batch manifest identity digest mismatch")
    return state


def check_preflight(args, paths, state, prepared):
    receipt_path = paths.manifest_root / "preflight.json"
    receipt = read_json(receipt_path)
    validate_hold(receipt)
    if (sha256_file(receipt_path) != args.preflight_sha or args.preflight_sha != state["preflight_sha256"]
            or receipt["status"] != "PASS" or receipt["optimizer_updates"] != 0
            or receipt["git_head"] != args.approved_head or receipt["batch_id"] != args.batch_id
            or receipt["identity_sha256"] != json_identity(prepared.identity)
            or state["identity_sha256"] != receipt["identity_sha256"]
            or receipt["sampler_sha256"] != sha256_file(paths.manifest_root / "sampler_tape.json")):
        raise ValueError("formal execution requires the approved, matching PASS preflight receipt")


def publish(args, paths, prepared, state, state_file, results):
    archive = archive_path(paths, args)
    if not archive.exists():
        staging = paths.analysis_root.with_name(f".{args.batch_id}.staging-{uuid4().hex}")
        pending_archive = staging.with_name(staging.name + ".tar.gz")
        evidence = {"sampler_tape.json": paths.manifest_root / "sampler_tape.json"}
        if args.mode == "formal":
            evidence["preflight.json"] = paths.manifest_root / "preflight.json"
        try:
            if os.path.lexists(paths.analysis_root):
                prior = read_json(paths.analysis_root / "batch_state.json")
                manifest = read_json(paths.analysis_root / MANIFEST_NAME)
                if prior["identity_sha256"] != state["identity_sha256"] or prior["batch_id"] != args.batch_id:
                    raise ValueError("existing analysis directory belongs to another batch")
                pack_verified(paths.analysis_root, pending_archive, manifest["files"])
            else:
                export_bundle(staging, pending_archive, results=results, dev=prepared.datasets["dev"],
                              expected=prepared.entries["dev"], state=state, historical=prepared.historical,
                              evidence=evidence)
            ready = verify_bundle(pending_archive)
            if ready["identity_sha256"] != state["identity_sha256"] or ready["batch_id"] != args.batch_id:
                raise ValueError("pending archive belongs to a different batch identity")
            if staging.is_dir():
                staging.rename(paths.analysis_root)
            os.link(pending_archive, archive)
        finally:
            pending_archive.unlink(missing_ok=True)
    verified = verify_bundle(archive)
    if verified["identity_sha256"] != state["identity_sha256"] or verified["batch_id"] != args.batch_id:
        raise ValueError("existing analysis archive belongs to a different batch identity")
    state.update(phase="complete", archive={**verified, "path": archive.as_posix()},
                 analysis_export="COMPLETE", analysis_bundle="PASS", plot_ready="YES")
    state.pop("failure", None)
    write_json_atomic(state_file, state)
    print(canonical(state["archive"]))


def execute(args, paths, recipe):
    formal = args.mode == "formal"
    base, archive = paths.manifest_root, archive_path(paths, args)
    state_file = base / "state.json"
    if args.action == "smoke":
        if archive.exists() or any(run_path(paths, args, a).exists() for a in ARMS):
            raise ValueError("batch or candidate run already exists")
        base.mkdir(parents=True, exist_ok=False)
    elif not state_file.is_file():
        raise FileNotFoundError(state_file)
    with batch_lock(base / ".lock"):
        prepared = prepare(args, recipe, formal=formal)
        if args.action == "smoke":
            state = make_state(args, prepared, args.epochs)
            tape = prepared.runtime(ARMS[0], args).audit_sampler(epochs=args.epochs)
            write_json_atomic(base / "sampler_tape.json", tape)
            write_json_atomic(state_file, state)
        else:
            state = read_batch(args, paths)
        if json_identity(prepared.identity) != state["identity_sha256"]:
            raise ValueError("current source, data, recipe or environment differs from the registered batch")
        if formal:
            check_preflight(args, paths, state, prepared)
        if state["phase"] == "complete":
            raise ValueError("batch is complete; use collect to verify its existing archive")
        if args.action == "run" and state["phase"] != "preflight_passed":
            raise ValueError("fresh run requires a previously unused PASS preflight")
        if args.action == "resume-training" and state["phase"] not in ("training", "interrupted", "training_failed"):
            raise ValueError("training resume requires interrupted or failed training state")
        if args.action == "resume-analysis" and (not all(v == "COMPLETE" for v in state["arms"].values())):
            raise ValueError("analysis recovery requires all committed arms")
        results = {}
        phase = "analysis" if args.action == "resume-analysis" else "training"
        state["phase"] = phase
        state["events"].append({"action": args.action, "utc": now()})
        write_json_atomic(state_file, state)
        try:
            for arm in ARMS:
                runtime = prepared.runtime(arm, args)
                run = run_path(paths, args, arm)
                progress = state["arms"][arm]
                if (run / "result.json").is_file() and progress in ("RUNNING", "COMPLETE"):
                    results[arm] = read_completed(runtime, run, epochs=state["epochs"])
                elif progress == "COMPLETE" or phase == "analysis":
                    raise ValueError(f"committed result missing for {arm}")
                else:
                    resume = progress == "RUNNING" and run.is_dir()
                    state["arms"][arm] = "RUNNING"
                    write_json_atomic(state_file, state)
                    result = train_arm(runtime, run, epochs=state["epochs"], resume=resume,
                                       stop_after=getattr(args, "stop_after", None))
                    if result is None:
                        state["phase"] = "interrupted"
                        write_json_atomic(state_file, state)
                        return 0
                    results[arm] = read_completed(runtime, run, epochs=state["epochs"])
                state["arms"][arm] = "COMPLETE"
                write_json_atomic(state_file, state)
                del runtime
            phase = state["phase"] = "analysis"
            write_json_atomic(state_file, state)
            publish(args, paths, prepared, state, state_file, results)
        except (Exception, KeyboardInterrupt) as error:
            record_error(state, state_file, phase + "_failed", error)
            raise
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan", help="Validate YAML and show the locked recipe without data access")
    history = sub.add_parser("history", help="Read-only E1 archive and F0 source certification")
    history.add_argument("--e1-archive", type=Path, required=True)
    history.add_argument("--d-stage-b-archive", type=Path)
    history.add_argument("--projection-dir", type=Path)
    verify = sub.add_parser("verify", help="Independently verify a sealed analysis archive")
    verify.add_argument("archive", type=Path)
    replot = sub.add_parser("replot", help="Rebuild PNG/SVG figures using exported CSVs")
    replot.add_argument("directory", type=Path)
    for action in ("smoke", "preflight", "run", "status", "resume-training", "resume-analysis", "collect"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--experiment-date", required=True)
        cmd.add_argument("--batch-id", required=True)
        if action in ("preflight", "run"):
            cmd.set_defaults(mode="formal")
        elif action == "smoke":
            cmd.set_defaults(mode="synthetic")
            cmd.add_argument("--epochs", type=int, default=2)
            cmd.add_argument("--stop-after", type=int)
        else:
            cmd.add_argument("--mode", choices=("synthetic", "formal"), required=True)
        if action not in ("status", "collect"):
            cmd.add_argument("--projection-dir", type=Path)
            cmd.add_argument("--e1-archive", type=Path)
            cmd.add_argument("--approved-head")
            if action != "preflight":
                cmd.add_argument("--preflight-sha")
    args = parser.parse_args(argv)
    recipe = load_recipe(args.config)
    if args.action == "plan":
        print(canonical({"recipe": recipe, "parameters": PARAMETERS, "formal_optimizer_updates": 4 * ENDPOINT * STEPS}))
        return 0
    if args.action == "verify":
        print(canonical(verify_bundle(args.archive)))
        return 0
    if args.action == "replot":
        render_figures(args.directory)
        return 0
    if args.action == "history":
        receipt, endpoints = certify_e1(args.e1_archive)
        evidence = {"e1": receipt, "f0_source": verify_frozen_source()}
        if args.d_stage_b_archive is not None:
            dev_entries = [(r["utterance_id"], r["dialogue_id"], r["true_label"])
                           for r in endpoints["Best"]["predictions"]]
            evidence["d_stage_b"] = certify_d_archive(args.d_stage_b_archive, dev_entries)
        if args.projection_dir is not None:
            registered = read_registered_history(args.projection_dir)
            evidence["registered_projection"] = registered[6]
            evidence["registered_baseline"] = registered[9]
        print(canonical(evidence))
        return 0
    if args.action == "smoke" and (not 1 <= args.epochs <= ENDPOINT or (
            args.stop_after is not None and not 1 <= args.stop_after < args.epochs)):
        parser.error("smoke requires 1..30 epochs and a positive stop-after smaller than the epoch count")
    if args.action not in ("status", "collect"):
        if args.mode == "formal" and (not args.projection_dir or not args.approved_head
                or args.action != "preflight" and not args.preflight_sha):
            parser.error("formal execution requires --projection-dir, --approved-head and, after preflight, --preflight-sha")
        if args.mode == "synthetic" and any(getattr(args, field, None) for field in (
                "projection_dir", "e1_archive", "approved_head", "preflight_sha")):
            parser.error("synthetic mode takes no real asset or formal receipt arguments")
        if args.mode == "formal" and (os.name != "posix" or not torch.cuda.is_available()):
            parser.error("formal execution requires the registered Ubuntu CUDA environment")
    if args.mode == "synthetic":
        torch.set_num_threads(1)
    base = ROOT / ("tmp/deep_integrated_003" if args.mode == "synthetic" else "outputs")
    paths = resolve_output_paths(output_base=base, experiment_date=args.experiment_date,
                                 experiment_group=SMOKE_GROUP if args.mode == "synthetic" else GROUP, batch_id=args.batch_id)
    if args.action in ("status", "collect"):
        state = read_batch(args, paths)
        if args.action == "collect":
            if state["phase"] != "complete":
                raise ValueError("analysis archive is pending")
            verified = verify_bundle(archive_path(paths, args))
            if any(state["archive"][key] != value for key, value in verified.items()):
                raise ValueError("archive differs from the recorded completion receipt")
            state = state["archive"]
        print(canonical(state))
        return 0
    if args.action == "preflight":
        return preflight(args, paths, recipe)
    return execute(args, paths, recipe)


if __name__ == "__main__":
    raise SystemExit(main())
