"""Native Protocol A lifecycle for the sole C005 seed100 candidate."""

import argparse
import json
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
import yaml

from models.experimental.merc_c005.model import ARM, CONDITIONAL_WEIGHT
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.merc_c005 import artifacts, plot_curves
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_co_design.history import INPUT_SHA, load_evidence
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as NATIVE_CONFIG, load_recipe
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_merc_c005.runtime import Runtime, read_completed
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import historical_inputs
from scripts.runtime.multidag_cl_v2_ahr.reference import MANIFEST, decode, digest, exact, freeze
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_c004 import (
    ACTIONS, CHARTS, CHECKPOINTS, EPOCHS, FOLDS, GUARD, RECORDS, RUN_RECORDS, TABLES, TARGETS, UPDATES,
    Screen as NativeScreen, git,
)
from scripts.workflows.benchmarks.run_merc_co_design import check_archive_maps
from utils.output_paths import resolve_output_paths

TASK = "MERC-C005-SOL-001"
GROUP = "merc_c005_sol_001"
CONFIG = ROOT / "configs/multidag_cl/merc_c005/seed100.yaml"
SYNTHETIC_ROOT = "tmp/MERC-C005-SOL-001/synthetic"


def sources(*, tracked, formal=False, approved_head=None):
    head = git("rev-parse", "HEAD")
    if approved_head is not None and approved_head != head:
        raise ValueError("candidate HEAD does not match the approved identity")
    files = source_hashes(ROOT, (CONFIG, NATIVE_CONFIG, ROOT / MANIFEST, GUARD, FOLDS))
    paths = sorted(files)
    if tracked and (set(git("ls-files", "--", *paths).splitlines()) != set(paths)
                    or git("diff", "--name-only", "HEAD", "--", *paths)):
        raise ValueError("actual loaded source closure must be tracked and match HEAD")
    frozen = verify_frozen_source()
    inventory = freeze(synthetic=not formal)
    return {"head": head, "tree": git("rev-parse", "HEAD^{tree}"), "files_sha256": files,
            "tracked_closure_required": tracked, "frozen_f0": frozen, "historical_inventory": inventory}


def recipe():
    expected = {"schema": "merc_c005_sol_001_v1", "protocol": PROTOCOL, "arm": ARM, "enabled": True,
                "conditional_weight": CONDITIONAL_WEIGHT, "seed": 100, "epochs": EPOCHS,
                "updates": UPDATES, "targets": TARGETS, "edges": 138900, "test": "HOLD",
                "screen": {"minimum_correct": 701, "minimum_weighted_f1": .7109162689688828, "ideal_correct": 706}}
    observed = yaml.safe_load(CONFIG.read_bytes())
    if json_identity(observed) != json_identity(expected):
        raise ValueError("C005 YAML differs from the scientific recipe")
    load_recipe()
    return observed


def approval(args, preflight_sha, receipt):
    if args.approval is None or args.approval_sha256 is None:
        raise ValueError("run requires an approval JSON and its SHA256")
    raw = args.approval.read_bytes()
    exact(digest(raw), args.approval_sha256)
    record = validate_approval(raw, receipt, preflight_sha)
    if record["approved_head"] != (args.approved_head or git("rev-parse", "HEAD")):
        raise ValueError("approval HEAD differs from the requested HEAD")
    return record, raw


def validate_approval(raw, receipt, preflight_sha):
    record = decode(raw)
    batches = [batch for epoch in receipt["tape"]["train"].values() for batch in epoch]
    expected = {**{k: receipt[k] for k in ("task", "arm", "scope", "batch_id", "experiment_date")},
                "seed": 100, "approved": True, "approved_head": receipt["source"]["head"],
                "preflight_sha256": preflight_sha, "max_updates": len(batches),
                "max_targets": sum(row["valid_targets"] for row in batches)}
    limits = ("gpu_budget_seconds", "disk_budget_bytes")
    if (set(record) != set(expected).union(limits)
            or any(type(record[k]) is not type(v) or record[k] != v for k, v in expected.items())
            or any(type(record[k]) is not int or record[k] <= 0 for k in limits)):
        raise ValueError("approval differs from the C005 scope, batch, receipt or budget")
    return record


class Screen(NativeScreen):
    def __init__(self, args):
        self.args, self.recipe = args, recipe()
        self.epochs = EPOCHS if args.formal else args.epochs
        self.scope = "formal" if args.formal else "synthetic"
        paths = resolve_output_paths(output_base="outputs" if args.formal else SYNTHETIC_ROOT,
                                     experiment_date=args.experiment_date, experiment_group=GROUP, batch_id=args.batch_id)
        self.directory, self.analysis = paths.manifest_root, paths.analysis_root
        self.run_dir = paths.runs_root / f"{args.batch_id}_c005"
        self.archive = self.analysis.with_suffix(".partial.zip" if args.partial else ".zip")
        self.preflight_file = self.directory / "preflight.json"
        self.baseline_file = self.directory / "baseline.json"
        self.state_file = self.directory / "state.json"
        self.ledger = self.run_dir / "last_possible_update.json"

    def identity(self):
        return {**HOLD, "task": TASK, "arm": ARM, "scope": self.scope, "batch_id": self.args.batch_id,
                "experiment_date": self.args.experiment_date}

    def prepare(self, *, verify_weights=False):
        args = self.args
        source = sources(tracked=args.formal, formal=args.formal, approved_head=args.approved_head)
        if args.formal:
            if not args.astra_input.is_file():
                raise FileNotFoundError("REMOTE_REQUIRED: original Astra 003 input is absent")
            exact(sha256_file(args.astra_input), INPUT_SHA)
            data, ref, live = historical_inputs(args, verify_weights=verify_weights)
            baseline, recorded, maps = load_evidence(args.astra_input, native=ref.paired["references"][PRODUCT])
            if (live["projection"] != recorded["projection"]
                    or live["v1_analysis_reference_sha256"] != recorded["v1_analysis_reference_sha256"]
                    or verify_weights and live["weight_certificates"] != recorded["weight_certificates"]):
                raise ValueError("native Train/Dev or V1 certificate differs from historical evidence")
            check_archive_maps(args.paired_archive, recorded)
            live["evidence_digests"] = maps
            identity = ref.original["data_identity"]
        else:
            data = {split: SyntheticDialogues(split) for split in ("train", "dev")}
            ref, baseline, live = None, {}, {"historical_assets": "REMOTE_REQUIRED"}
            identity = {"kind": "synthetic_train_dev_only", "seed": 100}
        experiment = {**self.recipe, **self.identity(), "source_sha256": json_identity(source),
                      "endpoint_epoch": self.epochs}
        runtime = Runtime(data, experiment=experiment, data_identity=identity, git_head=source["head"],
                          synthetic=not args.formal, reference=ref, ledger=self.ledger)
        if sources(tracked=args.formal, formal=args.formal, approved_head=args.approved_head) != source:
            raise ValueError("C005 preparation changed the bound source closure")
        return runtime, ref, live, baseline, source

    def run(self):
        args = self.args
        requested_at = perf_counter()
        approval_sha = args.approval_sha256
        preflight_sha = sha256_file(self.preflight_file)
        approved, raw = approval(args, preflight_sha, decode(self.preflight_file.read_bytes()))
        runtime, receipt = self.bind()
        state = self.status()
        exists = self.run_dir.exists()
        if (state.get("approval_sha256") not in (None, approval_sha)
                or (self.run_dir / "result.json").exists()
                or exists != args.resume or self.archive.exists()):
            raise ValueError("run or approval already exists, or resume does not match on-disk state")
        saved = self.directory / "approval.json"
        if not saved.exists():
            with saved.open("xb") as handle:
                handle.write(raw)
        exact(sha256_file(saved), approval_sha)
        seconds = 0.
        if exists:
            last = self.run_dir / "checkpoints/last_model.pt"
            checkpoint = load_checkpoint(last, torch.device("cpu")) if last.is_file() else None
            expected = ({"recipe": json_identity(runtime.experiment), "step": checkpoint["optimizer_steps"]}
                        if checkpoint else None)
            if (decode(self.ledger.read_bytes()) if self.ledger.exists() else None) != expected:
                raise ValueError("an uncommitted optimizer update is possible; preserve the interrupted run")
            if checkpoint:
                runtime.validate_checkpoint(checkpoint)
                seconds = sum(r["seconds"] for r in checkpoint["history"])
        if args.formal:
            used = sum(p.stat().st_size for p in self.run_dir.rglob("*") if p.is_file()) if exists else 0
            disk_remaining = approved["disk_budget_bytes"] - used
            if disk_remaining <= 0 or disk_usage(self.directory).free < disk_remaining:
                raise ValueError("available disk does not satisfy the remaining user-approved budget")
            runtime.deadline = perf_counter() + approved["gpu_budget_seconds"] - seconds
        self.stage("RESUMING" if exists else "RUNNING", approval_sha256=approval_sha, preflight_sha256=preflight_sha)
        result = train_arm(runtime, self.run_dir, epochs=self.epochs, resume=args.resume, stop_after=args.stop_after)
        if result is None:
            self.stage("INTERRUPTED", optimizer_updates=runtime.optimizer_steps)
            return
        count = validate_tape(result, receipt["tape"])
        self.stage("TRAINING_COMPLETE", optimizer_updates=count,
                   elapsed_epoch_seconds=sum(row["seconds"] for row in result["history"]),
                   run_action_wall_seconds=perf_counter() - requested_at)

    def analyze(self):
        if self.status()["status"] != "TRAINING_COMPLETE":
            raise ValueError("analysis requires the committed training endpoint")
        runtime, receipt = self.bind()
        result = read_completed(runtime, self.run_dir, epochs=self.epochs)
        validate_tape(result, receipt["tape"])
        report, tables = artifacts(result, decode(self.baseline_file.read_bytes()), synthetic=not self.args.formal)
        self.analysis.mkdir(parents=True, exist_ok=True)
        for name, raw in tables.items():
            (self.analysis / name).write_bytes(raw)
        plot_curves(self.analysis, synthetic=not self.args.formal)
        write_json_atomic(self.analysis / "analysis.json", report)
        self.stage("ANALYZED", scientific=report["gate"]["decision"],
                   analysis_sha256=sha256_file(self.analysis / "analysis.json"))

    def verify_archive(self, path, sha):
        exact(sha256_file(path), sha)
        required = {"TASK_STATE.json", "checkpoint_inventory.json", "SHA256SUMS"}
        base = required | set(RECORDS) | {f"run/{name}" for name in RUN_RECORDS}
        complete = {"analysis.json", *TABLES, *CHARTS}
        with ZipFile(path) as package:
            names = package.namelist()
            if not required <= set(names) <= base | complete or len(names) != len(set(names)):
                raise ValueError("unexpected or duplicate archive member")
            files = {name: package.read(name) for name in names if name != "SHA256SUMS"}
            expected = "".join(f"{digest(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
            if package.read("SHA256SUMS") != expected:
                raise ValueError("archive inventory or member SHA differs")
        state = decode(files["TASK_STATE.json"])
        if any(state.get(k) != v for k, v in self.identity().items()):
            raise ValueError("archive task, scope or batch differs")
        if state.get("approval_sha256"):
            exact(digest(files["approval.json"]), state["approval_sha256"])
        if not self.args.partial:
            mandatory = required | complete | {"preflight.json", "baseline.json", "approval.json",
                                               *(f"run/{name}" for name in RUN_RECORDS)}
            if not mandatory <= set(names) or state["status"] != "ANALYZED":
                raise ValueError("archive is missing committed analysis evidence")
            exact(digest(files["analysis.json"]), state["analysis_sha256"])
            exact(digest(files["preflight.json"]), state["preflight_sha256"])
            receipt = decode(files["preflight.json"])
            validate_hold(receipt)
            validate_approval(files["approval.json"], receipt, state["preflight_sha256"])
            exact(digest(files["baseline.json"]), receipt["baseline_sha256"])
            result, identity = (decode(files[f"run/{name}.json"]) for name in ("result", "run_identity"))
            if (set(result["checkpoints"]) != set(CHECKPOINTS)
                    or result["checkpoints"] != decode(files["checkpoint_inventory.json"])
                    or result["experiment"] != identity["runtime"]["experiment"]
                    or result["experiment"] != receipt["configuration"]
                    or result["initialization"] != receipt["initialization"]
                    or result["experiment"]["source_sha256"] != json_identity(receipt["source"])
                    or identity["git_head"] != receipt["source"]["head"]
                    or state["optimizer_updates"] != result["optimizer_steps"]
                    or decode(files["run/last_possible_update.json"]) != {
                        "recipe": json_identity(result["experiment"]), "step": result["optimizer_steps"]}):
                raise ValueError("checkpoint, run and preflight identities differ")
            validate_tape(result, receipt["tape"])
            report, tables = artifacts(result, decode(files["baseline.json"]), synthetic=not self.args.formal)
            if (decode(files["analysis.json"]) != report or any(files[k] != raw for k, raw in tables.items())
                    or any(not files[k] for k in CHARTS)):
                raise ValueError("independent archive analysis or CSV reconstruction differs")
        exact(sha256_file(path), sha)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    scopes = parser.add_mutually_exclusive_group(required=True)
    scopes.add_argument("--formal", action="store_true")
    scopes.add_argument("--synthetic", action="store_true")
    parser.add_argument("--experiment-date", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--approved-head")
    parser.add_argument("--epochs", type=int, default=None, help="synthetic-only epoch count (default: 2)")
    parser.add_argument("--stop-after", type=int, help="synthetic interruption after a committed epoch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--astra-input", type=Path, help="historical MERC-ASTRA-TOPLEVEL-003_INPUT.zip")
    parser.add_argument("--original-archive", type=Path, default=HISTORY_ORIGINAL)
    parser.add_argument("--paired-archive", type=Path, default=HISTORY_PAIRED)
    parser.add_argument("--projection-dir", type=Path, default=PROJECTION)
    args = parser.parse_args(argv)
    if (args.resume and args.action != "run" or args.partial and args.action not in ("collect", "verify")
            or args.formal and (args.stop_after is not None or args.epochs is not None)):
        parser.error("invalid resume, partial or synthetic epoch options")
    args.epochs = 2 if args.epochs is None else args.epochs
    if (not 1 <= args.epochs <= 2 or args.stop_after is not None
            and (args.action != "run" or not 1 <= args.stop_after < args.epochs)):
        parser.error("invalid synthetic epoch schedule")
    if (args.formal and args.action in ("preflight", "run", "analyze")
            and (not re.fullmatch(r"[0-9a-f]{40}", args.approved_head or "") or args.astra_input is None)):
        parser.error("formal preflight, run and analyze require --approved-head and --astra-input")
    if args.action == "verify" and not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256 or ""):
        parser.error("verify requires the independently retained --archive-sha256")
    if args.formal and args.action not in ("plan", "status"):
        # The original guard validates the registered platform-specific worktree.
        subprocess.run([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, check=True, stdout=sys.stderr)
        if sys.platform != "linux":
            parser.error("formal execution requires the authorized Ubuntu worktree")
    torch.set_num_threads(24 if args.formal else 1)
    return args


def main(argv=None):
    args = cli(argv)
    job = Screen(args)
    if args.action == "plan":
        result = {**job.identity(), "recipe": job.recipe, "epochs": job.epochs, "run": str(job.run_dir),
                  "preflight": str(job.preflight_file), "archive": str(job.archive), "source_status": "UNVERIFIED"}
    elif args.action == "status":
        result = job.status()
    elif args.action == "audit-source":
        result = sources(tracked=args.formal, formal=args.formal, approved_head=args.approved_head)
    else:
        job.directory.mkdir(parents=True, exist_ok=True)
        with batch_lock(job.directory / ".lock"):
            try:
                getattr(job, args.action)()
            except Exception as error:
                failure = job.directory / "failure.json"
                previous = decode(failure.read_bytes()) if failure.exists() else []
                write_json_atomic(failure, [*previous, {"action": args.action, "message": str(error),
                                                        "type": type(error).__name__, "prior": job.status()["status"]}])
                raise
        result = {**job.status(), **({"partial_archive_sha256": sha256_file(job.archive)} if args.partial else {})}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
