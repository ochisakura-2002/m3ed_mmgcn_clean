"""Native I007 P-R lifecycle for independent formal and synthetic scopes."""

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
import sys
import tempfile
from time import perf_counter, process_time
import traceback
from uuid import uuid4

import torch
import yaml

from scripts.analysis.models.multidag_cl.merc_i007_pr import artifacts, plot_curves
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import ROOT
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_merc_a006.binding import check_paths, check_scratch
from scripts.runtime.multidag_cl_merc_a006.evidence import R1
from scripts.runtime.multidag_cl_merc_i007.binding import (
    FIX01_COHORT, bound_files, c_same_slot_coverage, certify, closure_guard, probe_rng_signature, source_evidence,
    synthetic_data, validate_tape,
    verify_package, verify_receipt, verify_revision, verify_state,
)
from scripts.runtime.multidag_cl_merc_i007_pr.runtime import Runtime, read_completed
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest, exact
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_c004 import (
    CHARTS, CHECKPOINTS, EPOCHS, GUARD, RUN_RECORDS, TABLES, Screen as NativeScreen, git,
)
from scripts.workflows.benchmarks.run_merc_c005 import approval
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch
from utils.output_paths import resolve_output_paths, validate_experiment_date

TASK = "MERC-ASTRA-007-INTEGRATION"
GROUP = "I007"
COHORT = FIX01_COHORT
ARM = "P-R"
KEY = "pr"
BATCH = f"{COHORT}__{ARM}"
CONFIG = ROOT / "configs/multidag_cl/merc_i007_pr/seed100.yaml"
CONFIG_SHA = "177af4faa54cfc78ec556f352374e14cdfd775e142c560fde5ccc8f808b42db3"
PARAMETERS = (2175686, 2174522)
R1_SHA = "7aa43642c02badf227a2c3a5698e94658fb34be0f7878a758eb495e22a4c3751"
SYNTHETIC_ROOT = "tmp/I007/synthetic"
REQUIRED = (
    CONFIG.relative_to(ROOT).as_posix(),
    "scripts/runtime/multidag_cl_merc_i007/recipe.py",
    "scripts/runtime/multidag_cl_merc_i007/binding.py",
    "scripts/runtime/multidag_cl_merc_i007_pr/runtime.py",
    "scripts/analysis/models/multidag_cl/merc_i007_pr.py",
    "scripts/workflows/benchmarks/run_merc_i007_pr.py",
    "models/experimental/merc_i007_pr/model.py",
)
ACTIONS = ("plan", "status", "audit-source", "audit-prepare", "preflight", "audit-bind",
           "run", "analyze", "collect", "verify")
PREPARING = ("audit-prepare", "preflight", "audit-bind", "run", "analyze")
PARTIAL_STAGES = ("PREFLIGHT_PASS", "RUNNING", "RESUMING", "INTERRUPTED", "TRAINING_COMPLETE")


def configuration():
    raw = CONFIG.read_bytes()
    exact(digest(raw), CONFIG_SHA)
    data = yaml.safe_load(raw)
    expected = {"schema": f"merc_i007_{KEY}_v1", "task": TASK, "arm": ARM, "seed": 100,
                "enabled": True, "cohort_id": COHORT}
    if not isinstance(data, dict) or any(type(data.get(k)) is not type(v) or data[k] != v for k, v in expected.items()):
        raise ValueError("I007 configuration differs from the frozen arm identity")
    if data["model"]["parameters"] != list(PARAMETERS):
        raise ValueError("I007 parameter inventory differs from the arm contract")
    return data


def sources(args):
    return source_evidence(CONFIG, required=REQUIRED, formal=args.formal, approved_head=args.approved_head)


class Screen(NativeScreen):
    def __init__(self, args):
        self.args = args
        self.recipe = configuration()
        self.epochs = EPOCHS if args.formal else args.epochs
        self.scope = "formal" if args.formal else "synthetic"
        self.run_id = args.batch_id
        if args.formal:
            if args.batch_id != BATCH:
                raise ValueError("wrong formal batch for this I007 arm")
        elif re.fullmatch(rf"syn_{KEY}_[a-z0-9][a-z0-9_]{{0,51}}", args.batch_id) is None:
            raise ValueError("synthetic batch must name this arm and an independent case")
        paths = resolve_output_paths(output_base="outputs" if args.formal else SYNTHETIC_ROOT,
                                     experiment_date=args.experiment_date, experiment_group=GROUP,
                                     batch_id=args.batch_id, run_id=self.run_id)
        self.directory, self.analysis, self.run_dir = paths.manifest_root, paths.analysis_root, paths.run_root
        self.logs = paths.launcher_log_root
        self.archive = self.analysis.with_suffix(".partial.zip" if args.partial else ".zip")
        self.preflight_file = self.directory / "preflight.json"
        self.baseline_file = self.directory / "baseline.json"
        self.state_file = self.directory / "state.json"
        self.ledger = self.run_dir / "last_possible_update.json"
        self.head, self.tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
        if args.approved_head is not None and self.head != args.approved_head:
            raise ValueError("approved HEAD differs from the actual worktree")
        if args.formal:
            verify_revision(self.head, self.tree, formal=True, approved_head=args.approved_head)
        self.check_paths()

    def check_paths(self):
        check_paths(self.directory, self.run_dir, self.logs, self.analysis, self.archive,
                    self.analysis.with_suffix(".zip"), self.analysis.with_suffix(".partial.zip"),
                    self.analysis.with_suffix(".pending"), self.archive.with_suffix(".zip.tmp"))

    def identity(self):
        return {**HOLD, "task": TASK, "arm": ARM, "seed": 100, "scope": self.scope, "group": GROUP,
                "cohort_id": COHORT, "batch_id": self.args.batch_id, "experiment_date": self.args.experiment_date,
                "run_id": self.run_id, "head": self.head, "tree": self.tree, "config_sha256": sha256_file(CONFIG)}

    def check_live(self, source):
        if (git("rev-parse", "HEAD") != source["head"] or git("rev-parse", "HEAD^{tree}") != source["tree"]
                or bound_files(CONFIG, required=REQUIRED) != source["files_sha256"]):
            raise ValueError("live I007 source or Git identity differs from its binding")

    def experiment(self, source):
        return {**self.recipe, **self.identity(), "source_sha256": json_identity(source), "endpoint_epoch": self.epochs,
                "synthetic_only": not self.args.formal}

    def status(self):
        status = super().status()
        if not self.state_file.is_file():
            paths = (self.preflight_file, self.baseline_file, self.directory / "approval.json", self.run_dir,
                     self.analysis, self.analysis.with_suffix(".pending"), self.analysis.with_suffix(".zip"),
                     self.analysis.with_suffix(".partial.zip"))
            if any(path.exists() for path in paths):
                raise ValueError("orphaned evidence without committed I007 state")
            return status
        source = decode(self.preflight_file.read_bytes())["source"]
        self.check_live(source)
        return verify_state(status, identity=self.identity(), directory=self.directory, run_dir=self.run_dir,
                            analysis=self.analysis, archive=self.analysis.with_suffix(".zip"),
                            experiment=self.experiment(source), parameters=PARAMETERS)

    def stage(self, status, **fields):
        if status == "INTERRUPTED":
            fields["interrupted_last_sha256"] = sha256_file(self.run_dir / "checkpoints/last_model.pt")
        if status == "TRAINING_COMPLETE":
            fields.update(run_sha256={name: sha256_file(self.run_dir / name) for name in RUN_RECORDS},
                          checkpoints={name: sha256_file(self.run_dir / "checkpoints" / name) for name in CHECKPOINTS},
                          disk_bytes=sum(path.stat().st_size for path in self.run_dir.rglob("*") if path.is_file()),
                          run_seconds=fields["run_action_wall_seconds"])
        write_json_atomic(self.state_file, {**super().status(), **self.identity(), "status": status, **fields})

    def prepare(self):
        check_scratch()
        source = sources(self.args)
        check = closure_guard(CONFIG, REQUIRED, source, diagnostic=self.args.action in ("audit-prepare", "audit-bind"))
        check("sources")
        if self.args.formal:
            check_paths(R1)
            data, ref, live, baseline, _, _ = certify(self.args, check)
            identity = ref.original["data_identity"]
        else:
            data = synthetic_data(self.epochs)
            ref, baseline, live = None, {}, {"historical_assets": "REMOTE_REQUIRED", "synthetic_only": True}
            identity = {"kind": "synthetic_train_dev_only", "seed": 100, "endpoint_epoch": self.epochs}
        check("before_Runtime")
        runtime = Runtime(data, experiment=self.experiment(source), data_identity=identity, git_head=source["head"],
                          synthetic=not self.args.formal, reference=ref, ledger=self.ledger)
        check("after_Runtime")
        self.check_live(source)
        runtime.check_optimizer()
        return runtime, ref, live, baseline, source

    def preflight(self):
        if self.status()["status"] != "NOT_STARTED":
            raise ValueError("preserve the existing qualification and update ledger")
        started, cpu = perf_counter(), process_time()
        runtime, ref, live, baseline, source = self.prepare()
        tape = runtime.audit_sampler(epochs=self.epochs)
        if ref is not None and json_identity(tape) != json_identity(ref.paired["tape"]):
            raise ValueError("formal sampler tape differs from the historical population and order")
        rng_chain = runtime.audit_rng(tape)
        rng_chain_sha256 = json_identity(rng_chain)
        dataset = runtime.dataset("train")
        gru_coverage = c_same_slot_coverage(tape, dataset) if ARM == "C-N" else None
        by_dialogue = {dataset[index]["dialogue_id"]: index for index in range(len(dataset))}
        lengths = {key: len(dataset[index]["labels"]) for key, index in by_dialogue.items()}
        chronological = (row["dialogue_ids"] for epoch in range(1, self.epochs + 1)
                         for row in tape["train"][str(epoch)])
        longest = max(chronological, key=lambda ids: len(ids) * max(lengths[did] for did in ids))
        first = synthetic_batch([lengths[did] for did in tape["train"]["1"][0]["dialogue_ids"]], seed=873)
        largest = synthetic_batch([lengths[did] for did in longest], seed=873)
        if self.args.formal and [(list(batch["attention_mask"].shape), int(batch["lengths"].sum()))
                                 for batch in (first, largest)] != [([16, 78], 682), ([16, 110], 801)]:
            raise ValueError("formal zero-update probes do not match the frozen first and largest padded batches")
        probes = {}
        for name, batch in (("first", first), ("largest_padded", largest)):
            shape = list(batch["attention_mask"].shape)
            model = runtime.experiment["model"]
            replay = probe_rng_signature(runtime.device, [*shape, model["dropout_width"]], model["dropout"])
            gpu = None
            if self.args.formal:
                torch.cuda.synchronize(runtime.device)
                torch.cuda.reset_peak_memory_stats(runtime.device)
                free, total = torch.cuda.mem_get_info(runtime.device)
                gpu = {"allocated_before": torch.cuda.memory_allocated(runtime.device),
                       "reserved_before": torch.cuda.memory_reserved(runtime.device),
                       "free_before": free, "total": total}
            probe_start = perf_counter()
            probe = runtime.audit_probe(batch, match_rng=name == "first")
            if gpu is not None:
                torch.cuda.synchronize(runtime.device)
                gpu.update(allocated_after=torch.cuda.memory_allocated(runtime.device),
                           reserved_after=torch.cuda.memory_reserved(runtime.device),
                           allocated_peak=torch.cuda.max_memory_allocated(runtime.device),
                           reserved_peak=torch.cuda.max_memory_reserved(runtime.device),
                           free_after=torch.cuda.mem_get_info(runtime.device)[0])
            if probe["signature"] != replay:
                raise ValueError(f"I007 {name} probe differs from independent Dropout replay")
            probes[name] = {**probe, "shape": shape, "targets": int(batch["lengths"].sum()),
                            "replay_signature": replay, "wall_seconds": perf_counter() - probe_start,
                            "gpu_memory": gpu}
        runtime.check_optimizer()
        if (training_rng_identity(runtime.device) != runtime.initialization["first_update_rng"]
                or runtime.optimizer_steps or runtime.optimizer.state or self.ledger.exists()
                or self.run_dir.exists() or any(p.grad is not None for p in runtime.model.parameters())):
            raise ValueError("zero-update probe changed optimizer, ledger, RNG, gradients or sources")
        self.check_live(source)
        params = state_digest({k: p.detach().cpu() for k, p in runtime.model.named_parameters()})
        write_json_atomic(self.baseline_file, baseline)
        receipt = {**self.identity(), "status": "PASS", "configuration": runtime.experiment,
                   "source": source, "history": live, "tape": tape, "tape_sha256": json_identity(tape),
                   "rng_chain": rng_chain, "rng_chain_sha256": rng_chain_sha256,
                   "c_same_slot_train_batches": gru_coverage,
                   "initialization": runtime.initialization, "parameter_sha256_after": params,
                   "parameters": list(PARAMETERS), "first_shape_signature": probes["first"]["signature"],
                   "probes": probes, "baseline_sha256": sha256_file(self.baseline_file),
                   "optimizer_updates": 0, "training_authorized": False, "synthetic_only": not self.args.formal,
                   "free_disk_bytes": disk_usage(self.directory).free, "cpu_seconds": process_time() - cpu,
                   "wall_seconds": perf_counter() - started, "threads": torch.get_num_threads()}
        verify_receipt(receipt, identity=self.identity(), experiment=runtime.experiment, parameters=PARAMETERS)
        write_json_atomic(self.preflight_file, receipt)
        self.stage("PREFLIGHT_PASS", preflight_sha256=sha256_file(self.preflight_file))

    def bind(self):
        receipt = decode(self.preflight_file.read_bytes())
        runtime, _, live, baseline, source = self.prepare()
        verify_receipt(receipt, identity=self.identity(), experiment=runtime.experiment, parameters=PARAMETERS)
        tape = runtime.audit_sampler(epochs=self.epochs)
        for field, actual in (("source", source), ("initialization", runtime.initialization), ("tape", tape),
                              ("rng_chain", runtime.audit_rng(tape))):
            exact(json_identity(receipt[field]), json_identity(actual))
        coverage = c_same_slot_coverage(tape, runtime.dataset("train")) if ARM == "C-N" else None
        exact(json_identity(receipt["c_same_slot_train_batches"]), json_identity(coverage))
        model = runtime.experiment["model"]
        for probe in receipt["probes"].values():
            replay = probe_rng_signature(runtime.device, [*probe["shape"], model["dropout_width"]], model["dropout"])
            exact(json_identity(probe["replay_signature"]), json_identity(replay))
        recorded = receipt["history"]
        if set(recorded) != set(live):
            raise ValueError("live history fields differ from preflight")
        for name, value in live.items():
            if name == "environment":
                flags = ("cublas_workspace_config", "cuda_visible_devices", "cuda_matmul_allow_tf32", "cudnn",
                         "cudnn_allow_tf32", "cudnn_benchmark", "cudnn_deterministic", "gpu",
                         "gpu_compute_capability", "gpu_driver", "packages", "torch_deterministic_algorithms",
                         "torch_threads", "cuda_total_bytes")
                for flag in flags:
                    exact(json_identity(recorded[name][flag]), json_identity(value[flag]))
            else:
                exact(json_identity(recorded[name]), json_identity(value))
        exact(sha256_file(self.baseline_file), receipt["baseline_sha256"])
        exact(json_identity(decode(self.baseline_file.read_bytes())), json_identity(baseline))
        return runtime, receipt

    def run(self):
        started = perf_counter()
        state = self.status()
        args = self.args
        last = self.run_dir / "checkpoints/last_model.pt"
        if args.resume:
            if (state["status"] not in ("RUNNING", "RESUMING", "INTERRUPTED")
                    or not all(p.is_file() for p in (last, self.run_dir / "run_identity.json", self.ledger))
                    or (self.run_dir / "result.json").exists() or any(self.run_dir.rglob("*.tmp"))
                    or self.state_file.with_suffix(".json.tmp").exists()):
                raise ValueError("no intact interrupted transaction to resume")
            if state["status"] == "INTERRUPTED":
                exact(sha256_file(last), state["interrupted_last_sha256"])
        elif state["status"] != "PREFLIGHT_PASS" or self.run_dir.exists() or (self.directory / "approval.json").exists():
            raise ValueError("run requires a fresh qualification and unused run ID")
        if any(path.exists() for path in (self.analysis, self.analysis.with_suffix(".pending"),
                                          self.analysis.with_suffix(".zip"), self.analysis.with_suffix(".partial.zip"))):
            raise ValueError("run requires unused analysis and archives")
        preflight_sha = sha256_file(self.preflight_file)
        check_paths(args.approval)
        approved, raw = approval(args, preflight_sha, decode(self.preflight_file.read_bytes()))
        if args.resume and state.get("approval_sha256") != args.approval_sha256:
            raise ValueError("resume requires the original approval")
        runtime, receipt = self.bind()
        consumed = 0.0
        if args.resume:
            checkpoint = load_checkpoint(last, torch.device("cpu"))
            runtime.validate_last(checkpoint)
            epoch, steps = checkpoint["epoch"], checkpoint["optimizer_steps"]
            if not 0 < epoch < self.epochs or steps != runtime.steps_per_epoch * epoch:
                raise ValueError("resume requires a committed, unfinished epoch")
            portion = {**receipt["tape"], "train": {str(i): receipt["tape"]["train"][str(i)] for i in range(1, epoch + 1)}}
            validate_tape(checkpoint, portion)
            ledger = {"recipe": json_identity(runtime.experiment), "step": steps}
            if (json_identity(decode(self.ledger.read_bytes())) != json_identity(ledger)
                    or state["status"] == "INTERRUPTED" and state["optimizer_updates"] != steps):
                raise ValueError("possible uncommitted optimizer update")
            consumed = max(float(state.get("run_action_wall_seconds", 0.0)),
                           sum(row["seconds"] for row in checkpoint["history"]))
            if args.stop_after is not None and args.stop_after <= epoch:
                raise ValueError("new interruption point must follow the committed epoch")
        if args.formal:
            used = sum(path.stat().st_size for path in self.run_dir.rglob("*") if path.is_file())
            disk_remaining = approved["disk_budget_bytes"] - used
            if disk_remaining <= 0 or disk_usage(self.directory).free < disk_remaining:
                raise ValueError("available disk cannot satisfy the remaining approval")
            runtime.deadline = started + approved["gpu_budget_seconds"] - consumed
            runtime.disk_budget_bytes = approved["disk_budget_bytes"]
            if runtime.deadline <= perf_counter():
                raise ValueError("run has exhausted the approved time budget")
        self.check_live(receipt["source"])
        saved = self.directory / "approval.json"
        if not args.resume:
            with saved.open("xb") as handle:
                handle.write(raw)
        exact(sha256_file(saved), args.approval_sha256)
        self.stage("RESUMING" if args.resume else "RUNNING", approval_sha256=args.approval_sha256,
                   preflight_sha256=preflight_sha)
        result = train_arm(runtime, self.run_dir, epochs=self.epochs, resume=args.resume, stop_after=args.stop_after)
        self.check_live(receipt["source"])
        wall = consumed + perf_counter() - started
        if result is None:
            self.stage("INTERRUPTED", optimizer_updates=runtime.optimizer_steps, run_action_wall_seconds=wall)
            return
        count = validate_tape(result, receipt["tape"])
        self.stage("TRAINING_COMPLETE", optimizer_updates=count,
                   elapsed_epoch_seconds=sum(row["seconds"] for row in result["history"]), run_action_wall_seconds=wall)

    def analyze(self):
        state = self.status()
        if state["status"] != "TRAINING_COMPLETE" or self.analysis.exists():
            raise ValueError("analysis requires a committed training endpoint")
        runtime, receipt = self.bind()
        result = read_completed(runtime, self.run_dir, epochs=self.epochs)
        validate_tape(result, receipt["tape"])
        result = dict(result, disk_bytes=state["disk_bytes"], run_seconds=state["run_seconds"])
        report, tables = artifacts(result, decode(self.baseline_file.read_bytes()), synthetic=not self.args.formal)
        if set(tables) != set(TABLES):
            raise ValueError("analysis must return exactly the six contracted tables")
        pending = self.analysis.with_suffix(".pending")
        pending.mkdir(parents=True, exist_ok=False)
        for name, raw in tables.items():
            (pending / name).write_bytes(raw)
        plot_curves(pending, synthetic=not self.args.formal)
        write_json_atomic(pending / "analysis.json", report)
        sums = {name: sha256_file(pending / name) for name in (*TABLES, *CHARTS)}
        self.check_live(receipt["source"])
        pending.rename(self.analysis)
        self.stage("ANALYZED", scientific=report["gate"]["decision"], artifact_sha256=sums,
                   analysis_sha256=sha256_file(self.analysis / "analysis.json"))

    def collect(self):
        if self.args.partial and self.status()["status"] not in PARTIAL_STAGES:
            raise ValueError("partial archive requires an eligible unfinished state")
        super().collect()

    def verify_archive(self, path, sha):
        state = self.status()
        source = decode(self.preflight_file.read_bytes())["source"]
        verify_package(path, sha, identity=self.identity(), experiment=self.experiment(source), parameters=PARAMETERS,
                       partial=self.args.partial, artifacts=artifacts, external=state, run_dir=self.run_dir)

    def verify(self):
        state = self.status()
        if self.args.partial:
            if state["status"] not in PARTIAL_STAGES:
                raise ValueError("partial archive requires an eligible unfinished state")
        else:
            if state["status"] not in ("COLLECTED", "VERIFIED"):
                raise ValueError("verification requires a collected archive")
            exact(self.args.archive_sha256, state["archive_sha256"])
        super().verify()


def cli(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=ACTIONS)
    scopes = parser.add_mutually_exclusive_group(required=True)
    scopes.add_argument("--formal", action="store_true")
    scopes.add_argument("--synthetic", action="store_true")
    parser.add_argument("--experiment-date", required=True, type=validate_experiment_date)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--approved-head")
    parser.add_argument("--epochs", type=int, choices=(2, 30), help="synthetic only (default 2)")
    parser.add_argument("--stop-after", type=int, help="synthetic run only, after a committed epoch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--historical-evidence", type=Path)
    parser.add_argument("--evidence-sha256")
    parser.add_argument("--verify-weights", action="store_true")
    repeated = [flag for flag, count in Counter(arg.partition("=")[0] for arg in argv if arg.startswith("-")).items()
                if count > 1]
    if repeated:
        parser.error(f"duplicate options: {', '.join(repeated)}")
    args = parser.parse_args(argv)
    if args.formal and (args.epochs is not None or args.stop_after is not None):
        parser.error("--epochs and --stop-after require --synthetic")
    args.epochs = args.epochs or 2
    if args.stop_after is not None and (args.action != "run" or not 1 <= args.stop_after < args.epochs):
        parser.error("--stop-after requires a synthetic run and an unfinished epoch boundary")
    if args.resume and args.action != "run" or args.partial and args.action not in ("collect", "verify"):
        parser.error("invalid use of --resume or --partial")
    if args.verify_weights and args.action != "audit-prepare":
        parser.error("--verify-weights is restricted to audit-prepare")
    if args.formal:
        if args.batch_id != BATCH or re.fullmatch(r"[0-9a-f]{40}", args.approved_head or "") is None:
            parser.error("formal scope requires this arm's exact batch and --approved-head")
    elif args.approved_head is not None or re.fullmatch(rf"syn_{KEY}_[a-z0-9][a-z0-9_]{{0,51}}", args.batch_id) is None:
        parser.error("synthetic scope requires its own case batch and has no approved HEAD")
    if args.formal and args.action in PREPARING:
        if args.historical_evidence != R1 or args.evidence_sha256 != R1_SHA:
            parser.error("formal preparation requires the registered R1 path and frozen independent SHA256")
    elif args.historical_evidence is not None or args.evidence_sha256 is not None:
        parser.error("historical evidence is reserved for formal preparation actions")
    if args.action == "run":
        if args.approval is None or re.fullmatch(r"[0-9a-f]{64}", args.approval_sha256 or "") is None:
            parser.error("run requires --approval and its independently recorded --approval-sha256")
    elif args.approval is not None or args.approval_sha256 is not None:
        parser.error("approval options are reserved for run")
    if args.action == "verify":
        if re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256 or "") is None:
            parser.error("verify requires the independently recorded --archive-sha256")
    elif args.archive_sha256 is not None:
        parser.error("--archive-sha256 is reserved for verify")
    args.original_archive, args.paired_archive, args.projection_dir = HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
    return args


@contextmanager
def isolated_scratch():
    check_scratch()
    keys = ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
    previous = {key: os.environ.get(key) for key in keys}
    old_tempdir = tempfile.tempdir
    # Retain the isolated directory for diagnostics. Some Windows sandboxes allow
    # allocation but deny directory removal, which can mask the original error.
    directory = tempfile.mkdtemp(prefix=f"i007_{KEY}_")
    for key in keys:
        os.environ[key] = directory
    tempfile.tempdir = directory
    try:
        yield
    finally:
        tempfile.tempdir = old_tempdir
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def execute(job):
    args = job.args
    if args.action == "plan":
        return {**job.identity(), "recipe": job.recipe, "epochs": job.epochs, "run": str(job.run_dir),
                "preflight": str(job.preflight_file), "archive": str(job.archive), "source_status": "UNVERIFIED"}
    if args.action == "status":
        with batch_lock(job.directory / ".lock", readonly=True):
            return job.status()
    if args.action == "audit-source":
        return sources(args)
    if args.action in ("audit-prepare", "audit-bind"):
        with batch_lock(job.directory / ".lock", readonly=True):
            if args.action == "audit-bind":
                if job.status()["status"] != "PREFLIGHT_PASS" or job.run_dir.exists():
                    raise ValueError("audit-bind requires a fresh unused qualification")
                runtime, receipt = job.bind()
                source = receipt["source"]
            else:
                runtime, _, _, _, source = job.prepare()
            if (runtime.optimizer_steps or runtime.optimizer.state or job.ledger.exists()
                    or source["files_sha256"] != bound_files(CONFIG, required=REQUIRED)):
                raise ValueError("zero-update audit detected an optimizer transaction or source drift")
            return {**job.identity(), "action": args.action, "verify_weights_argument": args.verify_weights,
                    "source_sha256": json_identity(source), "initialization": json_identity(runtime.initialization),
                    "optimizer_updates": 0, "training_authorized": False, "synthetic_only": not args.formal}
    job.directory.mkdir(parents=True, exist_ok=True)
    with batch_lock(job.directory / ".lock"):
        job.check_paths()
        old_mpl = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = str((job.directory / "mpl").resolve())
        try:
            getattr(job, args.action)()
            fields = {}
            if args.partial:
                fields = {"action": args.action, "partial": True, "partial_archive_sha256": sha256_file(job.archive)}
                if args.action == "verify":
                    fields["partial_archive_verification"] = "PASS"
            return {**job.status(), **fields}
        except Exception as error:
            failure = job.directory / "failure.json"
            previous = decode(failure.read_bytes()) if failure.exists() else []
            prior = decode(job.state_file.read_bytes()).get("status") if job.state_file.exists() else "NOT_STARTED"
            write_json_atomic(failure, [*previous, {"action": args.action, "message": str(error),
                                                    "type": type(error).__name__, "prior": prior}])
            raise
        finally:
            if old_mpl is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old_mpl


class Transcript:
    """Preserve the action streams while still sending progress to the caller."""

    def __init__(self, stream, record):
        self.stream = stream
        self.record = record

    def write(self, text):
        self.record.write(text)
        return self.stream.write(text)

    def flush(self):
        self.record.flush()
        self.stream.flush()


def logged_execute(job, argv):
    if job.args.action in ("plan", "status"):
        print(json.dumps(execute(job), ensure_ascii=False, indent=2, allow_nan=False))
        return
    location = job.logs / f"{job.args.action}_{uuid4().hex}"
    check_paths(location)
    location.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    wall = perf_counter()
    exit_code = 1
    environment = {key: os.environ.get(key) for key in (
        "CONDA_DEFAULT_ENV", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TMPDIR", "XDG_CACHE_HOME",
    )}
    try:
        with (location / "stdout.log").open("x", encoding="utf-8") as output, (
                location / "stderr.log").open("x", encoding="utf-8") as errors:
            try:
                with redirect_stdout(Transcript(sys.stdout, output)), redirect_stderr(Transcript(sys.stderr, errors)):
                    print(json.dumps(execute(job), ensure_ascii=False, indent=2, allow_nan=False))
                exit_code = 0
            except BaseException:
                traceback.print_exc(file=errors)
                raise
    finally:
        write_json_atomic(location / "action.json", {**job.identity(), "action": job.args.action,
                          "argv": argv, "environment": environment, "started": started,
                          "ended": datetime.now(timezone.utc).isoformat(), "exit_code": exit_code,
                          "wall_seconds": perf_counter() - wall})


def check_formal_entry(args):
    if sys.platform != "linux":
        raise RuntimeError("REMOTE_REQUIRED: formal I007 requires the registered Ubuntu worktree")
    subprocess.run([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, check=True, stdout=sys.stderr)
    if args.action not in PREPARING:
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("formal scope requires the frozen CUDA visibility and cuBLAS workspace settings")
    processes = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                               check=True, text=True, capture_output=True, timeout=20).stdout.splitlines()
    if any(pid.strip() and pid.strip() != str(os.getpid()) for pid in processes):
        raise ValueError("another compute process owns the visible training GPU")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = cli(argv)
    if args.formal and args.action not in ("plan", "status"):
        check_formal_entry(args)
    if args.action in PREPARING:
        torch.set_num_threads(24 if args.formal else 1)
        with isolated_scratch():
            logged_execute(Screen(args), argv)
    else:
        logged_execute(Screen(args), argv)


if __name__ == "__main__":
    main()
