"""Native A006-B Protocol A lifecycle. Synthetic CPU and formal evidence are disjoint."""

import argparse
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
import sys
from time import perf_counter, process_time

import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.merc_a006_b.model import ARM, PARAMETERS
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.merc_a006_b import artifacts, plot_curves
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_co_design.history import INPUT_SHA, load_evidence
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING, load_recipe
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_merc_a006 import evidence
from scripts.runtime.multidag_cl_merc_a006.binding import (
    check_scratch, closure_guard,
    bound_files, check_paths, source_evidence, verify_package, verify_receipt, verify_state,
)
from scripts.runtime.multidag_cl_merc_a006_b.runtime import Runtime, read_completed
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import historical_inputs, shape_probe
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest, exact
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_c004 import (
    ACTIONS, CHARTS, CHECKPOINTS, EPOCHS, GUARD, RUN_RECORDS, TABLES, audit_batch, git,
)
from scripts.workflows.benchmarks.run_merc_c005 import Screen as NativeScreen
from scripts.workflows.benchmarks.run_merc_co_design import check_archive_maps
from utils.output_paths import resolve_output_paths

TASK = "MERC-A006-SOL-001"
GROUP = "merc_a006_b_sol_001"
BATCH = "a006_b_sol_001_seed100_02"
CONFIG = ROOT / "configs/multidag_cl/merc_a006_b/seed100.yaml"
SYNTHETIC_ROOT = "tmp/MERC-A006-SOL-001/synthetic"
REQUIRED = (CONFIG.relative_to(ROOT).as_posix(), "models/experimental/merc_a006_b/model.py",
            "scripts/runtime/multidag_cl_merc_a006/binding.py",
            "scripts/runtime/multidag_cl_merc_a006/evidence.py",
            "scripts/runtime/multidag_cl_merc_a006_b/runtime.py",
            "scripts/analysis/models/multidag_cl/merc_a006_b.py",
            "scripts/workflows/benchmarks/run_merc_a006_b.py")


def recipe(path=CONFIG):
    raw = path.read_bytes()
    exact(digest(raw.replace(b"\r\n", b"\n")), "97300a2bc2eb10da1cbee8cdb591c7bbf628afde044c7d85929b0bf175762812")
    observed = yaml.safe_load(raw)
    load_recipe()
    if (observed["arm"] != ARM or observed["protocol"] != PROTOCOL or observed["enabled"] is not True
            or observed["model"]["parameters"] != list(PARAMETERS)
            or json_identity(observed["training"]) != json_identity(TRAINING)):
        raise ValueError("YAML differs from native A006-B training contract")
    return observed


def sources(args):
    return source_evidence(CONFIG, required=REQUIRED, formal=args.formal, approved_head=args.approved_head)


class Screen(NativeScreen):
    def __init__(self, args):
        self.args, self.recipe = args, recipe()
        self.epochs = EPOCHS if args.formal else args.epochs
        self.scope = "formal" if args.formal else "synthetic"
        if (not re.fullmatch("[a-z0-9_]{1,48}", args.batch_id)
                or args.formal and args.batch_id != BATCH):
            raise ValueError("invalid batch for this arm")
        self.run_id = f"{args.batch_id}_a006_b"
        paths = resolve_output_paths(output_base="outputs" if args.formal else SYNTHETIC_ROOT,
                                     experiment_date=args.experiment_date, experiment_group=GROUP,
                                     batch_id=args.batch_id, run_id=self.run_id)
        self.directory, self.analysis = paths.manifest_root, paths.analysis_root
        self.run_dir = paths.runs_root / self.run_id
        self.archive = self.analysis.with_suffix(".partial.zip" if args.partial else ".zip")
        self.preflight_file = self.directory / "preflight.json"
        self.baseline_file = self.directory / "baseline.json"
        self.state_file = self.directory / "state.json"
        self.ledger = self.run_dir / "last_possible_update.json"
        self.head, self.tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
        if args.approved_head and args.approved_head != self.head:
            raise ValueError("approved HEAD differs")
        self.check_paths()

    def check_paths(self):
        check_paths(self.run_dir, self.directory, self.analysis, self.archive, self.analysis.with_suffix(".zip"),
                    self.analysis.with_suffix(".partial.zip"), self.analysis.with_suffix(".pending"))

    def identity(self):
        return {**HOLD, "task": TASK, "arm": ARM, "seed": 100, "scope": self.scope, "group": GROUP,
                "batch_id": self.args.batch_id, "experiment_date": self.args.experiment_date,
                "run_id": self.run_id, "head": self.head, "tree": self.tree, "config_sha256": sha256_file(CONFIG)}

    def experiment(self, source):
        return {**self.recipe, **self.identity(), "source_sha256": json_identity(source), "endpoint_epoch": self.epochs}

    def status(self):
        state = super().status()
        if not self.state_file.is_file():
            if any(p.exists() for p in (self.preflight_file, self.baseline_file, self.run_dir, self.analysis, self.archive)):
                raise ValueError("orphaned evidence without committed state")
            return state
        source = decode(self.preflight_file.read_bytes())["source"]
        if bound_files(CONFIG, required=REQUIRED) != source["files_sha256"]:
            raise ValueError("live source closure differs from preflight")
        return verify_state(state, identity=self.identity(), directory=self.directory, run_dir=self.run_dir,
                            analysis=self.analysis, archive=self.analysis.with_suffix(".zip"),
                            experiment=self.experiment(source), parameters=PARAMETERS)

    def stage(self, status, **fields):
        if status == "INTERRUPTED":
            fields["interrupted_last_sha256"] = sha256_file(self.run_dir / "checkpoints/last_model.pt")
        if status == "TRAINING_COMPLETE":
            fields.update(run_sha256={n: sha256_file(self.run_dir / n) for n in RUN_RECORDS},
                          checkpoints={n: sha256_file(self.run_dir / "checkpoints" / n) for n in CHECKPOINTS},
                          disk_bytes=sum(p.stat().st_size for p in self.run_dir.rglob("*") if p.is_file()),
                          run_seconds=fields["run_action_wall_seconds"])
        # Only mutate the stage after the preceding transaction has returned.
        write_json_atomic(self.state_file, {**super().status(), **self.identity(), "status": status, **fields})

    def prepare(self, *, verify_weights=False):
        args = self.args
        check_scratch()
        source = sources(args)
        check = closure_guard(CONFIG, REQUIRED, source, diagnostic=args.action in ("audit-prepare", "audit-bind"))
        if args.formal and args.historical_evidence:
            data, ref, live, baseline, records, _ = evidence.certify(args, source, check)
            self.previous = records[ARM]
            identity = ref.original["data_identity"]
        elif args.formal:
            if not args.astra_input.is_file():
                raise FileNotFoundError("REMOTE_REQUIRED: original Astra 003 input is absent")
            exact(sha256_file(args.astra_input), INPUT_SHA)
            data, ref, live = historical_inputs(args, verify_weights=verify_weights)
            check(f"historical_inputs_{verify_weights}")
            baseline, recorded, maps = load_evidence(args.astra_input, native=ref.paired["references"][PRODUCT])
            if (live["projection"] != recorded["projection"]
                    or live["v1_analysis_reference_sha256"] != recorded["v1_analysis_reference_sha256"]
                    or verify_weights and live["weight_certificates"] != recorded["weight_certificates"]):
                raise ValueError("native Train/Dev or V1 certificate differs from historical evidence")
            check("load_evidence")
            check_archive_maps(args.paired_archive, recorded)
            check("check_archive_maps")
            live.update(evidence_digests=maps, astra_input_sha256=INPUT_SHA)
            identity = ref.original["data_identity"]
        else:
            data = {split: SyntheticDialogues(split) for split in ("train", "dev")}
            ref, baseline, live = None, {}, {"historical_assets": "REMOTE_REQUIRED"}
            identity = {"kind": "synthetic_train_dev_only", "seed": 100}
        check("before_Runtime")
        runtime = Runtime(data, experiment=self.experiment(source), data_identity=identity, git_head=source["head"],
                          synthetic=not args.formal, reference=ref, ledger=self.ledger)
        check("after_Runtime")
        if bound_files(CONFIG, required=REQUIRED) != source["files_sha256"] or self.head != source["head"]:
            raise ValueError("preparation changed the bound source closure")
        return runtime, ref, live, baseline, source

    def preflight(self):
        if self.status()["status"] != "NOT_STARTED" or (self.directory / "approval.json").exists():
            raise FileExistsError("preserve the existing qualification or run evidence")
        start, cpu = perf_counter(), process_time()
        runtime, ref, live, baseline, source = self.prepare(verify_weights=self.args.formal)
        tape = runtime.audit_sampler(epochs=self.epochs)
        if ref is not None and tape != ref.paired["tape"]:
            raise ValueError("live Train/Dev tape differs from V1")
        first = next(iter(runtime.loader("train", epoch=1)))
        by_id = {sample["dialogue_id"]: sample for sample in runtime.dataset("train")}
        longest = max((row["dialogue_ids"] for steps in tape["train"].values() for row in steps),
                      key=lambda ids: len(ids) * max(len(by_id[did]["labels"]) for did in ids))
        initial = shape_probe(runtime, first["lengths"].tolist(), ref.paired["rng_chain"][0] if ref else None)
        probes = {}
        for name, batch in (("first", first), ("largest_padded", collate([by_id[k] for k in longest]))):
            probes[name] = {**audit_batch(runtime, batch, match_rng=name == "first"),
                            "shape": list(batch["attention_mask"].shape), "targets": int(batch["lengths"].sum())}
        runtime.check_optimizer()
        if (training_rng_identity(runtime.device) != runtime.initialization["first_update_rng"]
                or any(p.grad is not None for p in runtime.model.parameters())
                or bound_files(CONFIG, required=REQUIRED) != source["files_sha256"]):
            raise ValueError("probe changed RNG, gradients or source closure")
        params = state_digest({k: p.detach().cpu() for k, p in runtime.model.named_parameters()})
        write_json_atomic(self.baseline_file, baseline)
        receipt = {**self.identity(), "status": "PASS", "configuration": runtime.experiment,
                   "source": source, "history": live, "tape": tape, "tape_sha256": json_identity(tape),
                   "initialization": runtime.initialization, "parameter_sha256_after": params,
                   "parameters": list(PARAMETERS), "first_shape_signature": initial, "probes": probes,
                   "baseline_sha256": sha256_file(self.baseline_file), "optimizer_updates": runtime.optimizer_steps,
                   "free_disk_bytes": disk_usage(self.directory).free, "cpu_seconds": process_time() - cpu,
                   "wall_seconds": perf_counter() - start, "threads": torch.get_num_threads(),
                   "synthetic_only": not self.args.formal, "training_authorized": False}
        verify_receipt(receipt, identity=self.identity(), experiment=runtime.experiment, parameters=PARAMETERS)
        if self.args.historical_evidence:
            evidence.compare_preflight(receipt, self.previous)
        write_json_atomic(self.preflight_file, receipt)
        self.stage("PREFLIGHT_PASS", preflight_sha256=sha256_file(self.preflight_file))

    def bind(self):
        runtime, receipt = super().bind()
        verify_receipt(receipt, identity=self.identity(), experiment=runtime.experiment, parameters=PARAMETERS)
        if self.args.historical_evidence:
            evidence.compare_preflight(receipt, self.previous)
        if self.args.resume:
            last = self.run_dir / "checkpoints/last_model.pt"
            checkpoint = load_checkpoint(last, torch.device("cpu"))
            runtime.validate_last(checkpoint)
            portion = {**receipt["tape"], "train": {str(i): receipt["tape"]["train"][str(i)]
                                                     for i in range(1, checkpoint["epoch"] + 1)}}
            validate_tape(checkpoint, portion)
            if not 0 < checkpoint["epoch"] < self.epochs:
                raise ValueError("resume requires a committed, unfinished epoch")
            expected = {"recipe": json_identity(runtime.experiment), "step": checkpoint["optimizer_steps"]}
            if json_identity(decode(self.ledger.read_bytes())) != json_identity(expected):
                raise ValueError("possible uncommitted optimizer update")
        return runtime, receipt

    def run(self):
        state = self.status()
        if self.args.resume:
            last = self.run_dir / "checkpoints/last_model.pt"
            if (state["status"] not in ("RUNNING", "RESUMING", "INTERRUPTED")
                    or not all(p.is_file() for p in (last, self.run_dir / "run_identity.json", self.ledger))
                    or (self.run_dir / "result.json").exists() or any(self.run_dir.rglob("*.tmp"))
                    or (self.directory / "state.json.tmp").exists()):
                raise ValueError("no intact interrupted transaction to resume")
            if state["status"] == "INTERRUPTED":
                exact(sha256_file(last), state["interrupted_last_sha256"])
                if json_identity(decode(self.ledger.read_bytes())["step"]) != json_identity(state["optimizer_updates"]):
                    raise ValueError("possible uncommitted optimizer update")
        elif state["status"] != "PREFLIGHT_PASS" or self.run_dir.exists():
            raise ValueError("run requires a fresh qualification and unused run ID")
        if self.analysis.exists() or self.archive.exists():
            raise ValueError("prior analysis or archive exists")
        # C005's native approval, budget, ledger and E1 train_arm dispatch are polymorphic.
        super().run()

    def analyze(self):
        state = self.status()
        if state["status"] != "TRAINING_COMPLETE" or self.analysis.exists():
            raise ValueError("analysis requires the committed training endpoint")
        runtime, receipt = self.bind()
        result = read_completed(runtime, self.run_dir, epochs=self.epochs)
        validate_tape(result, receipt["tape"])
        report, tables = artifacts(dict(result, disk_bytes=state["disk_bytes"], run_seconds=state["run_seconds"]),
                                   decode(self.baseline_file.read_bytes()), synthetic=not self.args.formal)
        pending = self.analysis.with_suffix(".pending")
        pending.mkdir(parents=True, exist_ok=False)
        for name, raw in tables.items():
            (pending / name).write_bytes(raw)
        plot_curves(pending, synthetic=not self.args.formal)
        write_json_atomic(pending / "analysis.json", report)
        sums = {name: sha256_file(pending / name) for name in (*TABLES, *CHARTS)}
        pending.rename(self.analysis)
        self.stage("ANALYZED", scientific=report["gate"]["decision"], artifact_sha256=sums,
                   analysis_sha256=sha256_file(self.analysis / "analysis.json"))

    def collect(self):
        if self.args.partial and self.status()["status"] in ("ANALYZED", "COLLECTED", "VERIFIED"):
            raise ValueError("partial cannot replace complete analysis")
        super().collect()

    def verify_archive(self, path, sha):
        state = self.status()
        source = decode(self.preflight_file.read_bytes())["source"]
        verify_package(path, sha, identity=self.identity(), experiment=self.experiment(source), parameters=PARAMETERS,
                       partial=self.args.partial, artifacts=artifacts, external=state, run_dir=self.run_dir)

    def verify(self):
        state = self.status()
        if not self.args.partial:
            if state["status"] not in ("COLLECTED", "VERIFIED"):
                raise ValueError("verify requires a collected archive")
            exact(self.args.archive_sha256, state["archive_sha256"])
        super().verify()


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=(*ACTIONS, "rebuild-history", "audit-prepare", "audit-bind"))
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
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--astra-input", type=Path, help="historical MERC-ASTRA-TOPLEVEL-003_INPUT.zip")
    inputs.add_argument("--historical-evidence", type=Path, help="approved reconstructed R1 ZIP")
    inputs.add_argument("--fix-input", type=Path, help="original FIX-01 input, only for rebuild-history")
    parser.add_argument("--evidence-sha256", help="independently retained SHA256 of the approved R1")
    parser.add_argument("--verify-weights", action="store_true", help="audit-prepare in preflight mode")
    parser.add_argument("--original-archive", type=Path, default=HISTORY_ORIGINAL)
    parser.add_argument("--paired-archive", type=Path, default=HISTORY_PAIRED)
    parser.add_argument("--projection-dir", type=Path, default=PROJECTION)
    args = parser.parse_args(argv)
    if (args.resume and args.action != "run" or args.partial and args.action not in ("collect", "verify")
            or args.formal and (args.stop_after is not None or args.epochs is not None)):
        parser.error("invalid resume, partial or synthetic epoch options")
    args.epochs = 2 if args.epochs is None else args.epochs
    if (args.epochs != 2 or args.stop_after is not None
            and (args.action != "run" or not 1 <= args.stop_after < args.epochs)):
        parser.error("invalid synthetic epoch schedule")
    preparing = args.action in ("preflight", "run", "analyze", "audit-prepare", "audit-bind")
    building = args.action == "rebuild-history"
    if args.verify_weights and args.action != "audit-prepare":
        parser.error("--verify-weights only applies to audit-prepare")
    if building != (args.fix_input is not None) or building and not args.formal:
        parser.error("rebuild-history requires --formal and --fix-input")
    if args.synthetic and any(x is not None for x in (args.astra_input, args.historical_evidence, args.evidence_sha256)):
        parser.error("synthetic runs cannot use historical input")
    if args.historical_evidence is not None:
        if (not re.fullmatch(r"[0-9a-f]{64}", args.evidence_sha256 or "")
                or args.historical_evidence != evidence.R1):
            parser.error("R1 requires the registered path and an independent --evidence-sha256")
        check_paths(evidence.R1)
    elif args.evidence_sha256 is not None:
        parser.error("--evidence-sha256 requires --historical-evidence")
    if args.formal and (building or preparing):
        if not re.fullmatch(r"[0-9a-f]{40}", args.approved_head or ""):
            parser.error("formal historical certification requires --approved-head")
        if preparing and args.astra_input is None and args.historical_evidence is None:
            parser.error("choose --astra-input or --historical-evidence")
    if args.action == "verify" and not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256 or ""):
        parser.error("verify requires the independently retained --archive-sha256")
    if args.formal and args.action not in ("plan", "status"):
        # The original guard validates the registered platform-specific worktree.
        subprocess.run([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, check=True, stdout=sys.stderr)
        if sys.platform != "linux":
            parser.error("formal execution requires the authorized Ubuntu worktree")
    if args.formal and args.action == "audit-source" and not args.approved_head:
        parser.error("audit-source requires --approved-head for formal evidence")
    torch.set_num_threads(24 if args.formal else 1)
    return args


def main(argv=None):
    args = cli(argv)
    job = Screen(args)
    if args.action == "plan":
        result = {**job.identity(), "recipe": job.recipe, "epochs": job.epochs, "run": str(job.run_dir),
                  "preflight": str(job.preflight_file), "archive": str(job.archive), "source_status": "UNVERIFIED"}
    elif args.action == "status":
        with batch_lock(job.directory / ".lock", readonly=True):
            result = job.status()
    elif args.action == "audit-source":
        result = sources(args)
    elif args.action == "rebuild-history":
        check_scratch()
        check_paths(evidence.R1)
        source = sources(args)
        check = closure_guard(CONFIG, REQUIRED, source, diagnostic=True)
        *_, raw = evidence.certify(args, source, check)
        check("before_publication")
        result = evidence.publish(raw)
    elif args.action in ("audit-prepare", "audit-bind"):
        with batch_lock(job.directory / ".lock", readonly=True):
            if args.action == "audit-bind":
                if job.status()["status"] != "PREFLIGHT_PASS" or job.run_dir.exists():
                    raise ValueError("audit-bind requires a fresh, unused qualification")
                runtime, receipt = job.bind()
                source = receipt["source"]
            else:
                runtime, _, _, _, source = job.prepare(verify_weights=args.verify_weights)
            if runtime.optimizer_steps or runtime.optimizer.state or source["files_sha256"] != bound_files(
                    CONFIG, required=REQUIRED):
                raise ValueError("read-only audit changed optimizer or source closure")
            result = {**job.identity(), "action": args.action, "verify_weights_argument": args.verify_weights,
                      "source_sha256": json_identity(source), "initialization": json_identity(runtime.initialization),
                      "optimizer_updates": 0, "training_authorized": False}
    else:
        job.directory.mkdir(parents=True, exist_ok=True)
        with batch_lock(job.directory / ".lock"):
            job.check_paths()
            os.environ["MPLCONFIGDIR"] = str((job.directory / "mpl").resolve())
            try:
                getattr(job, args.action)()
                result = {**job.status(), **({"partial_archive_sha256": sha256_file(job.archive)} if args.partial else {})}
            except Exception as error:
                failure = job.directory / "failure.json"
                previous = decode(failure.read_bytes()) if failure.exists() else []
                write_json_atomic(failure, [*previous, {"action": args.action, "message": str(error),
                                                        "type": type(error).__name__}])
                raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
