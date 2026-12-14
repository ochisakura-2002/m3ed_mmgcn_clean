"""MERC-CO-DESIGN-SOL-001 seed100 screen, using the native DESIGN_003 run transaction."""

import argparse
import csv
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
import sys
import tarfile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.co_design.model import A, LAMBDA, MODES, TAU
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.co_design import ARMS, analyze, metric_csv, performance_gate, write_tables
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_co_design.history import INPUT_SHA, load_evidence, validate_certificate
from scripts.runtime.multidag_cl_co_design.runtime import Runtime, train_population
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import observe_dropout, read_completed
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as NATIVE_CONFIG, load_recipe
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import historical_inputs
from scripts.runtime.multidag_cl_v2_ahr.reference import MANIFEST, decode, digest, exact, freeze
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths

TASK = "MERC-CO-DESIGN-SOL-001"
GROUP = "merc_co_design_sol_001"
CONFIG = ROOT / "configs/multidag_cl/co_design/seed100.yaml"
GUARD = ROOT / "scripts/dev/check_workstream.py"
UBUNTU = Path("/home/zhiyuan/research_lh/m3ed_mmgcn_clean")
EPOCHS = 30
SCREEN = {"minimum_correct": 701, "dev_targets": 980, "minimum_weighted_f1": .7109162689688828,
          "ideal_correct": 706, "max_arms": 5, "max_updates": 1050, "max_targets": 724500}
SUFFIXES = dict(zip(ARMS, ("ab", "a", "b", "s_plus_b", "a_plus_u")))
CHECKPOINTS = ("best_model.pt", "last_model.pt", "deploy_state_dict.pt")


def recipe():
    observed = yaml.safe_load(CONFIG.read_bytes())
    expected = {"schema": "merc_co_design_sol_001_v1", "protocol": PROTOCOL, "seed": 100, "test": "HOLD",
                "arms": {key: list(value) for key, value in MODES.items()}, "a": A, "tau": TAU,
                "lambda": LAMBDA, "epochs": EPOCHS, "steps": 210, "targets": 144900, "screen": SCREEN}
    if observed != expected:
        raise ValueError("co-design YAML differs from the approved experiment contract")
    load_recipe()
    return observed


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def sources(args):
    head = git("rev-parse", "HEAD")
    files = source_hashes(ROOT, (CONFIG, NATIVE_CONFIG, ROOT / MANIFEST, GUARD,
                                ROOT / "configs/multidag_cl/tav_full_audit_v1/group_isolated_protocol_b/fold_identities.json"))
    if args.formal:
        if args.approved_head != head or ROOT.resolve() != UBUNTU:
            raise ValueError("formal execution requires the exact approved HEAD and authorized Ubuntu root")
        subprocess.run([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, check=True, stdout=sys.stderr)
        paths = sorted(files)
        if set(git("ls-files", "--", *paths).splitlines()) != set(paths) or git("diff", "--name-only", "HEAD", "--", *paths):
            raise ValueError("candidate source closure must be tracked and match the approved HEAD")
    frozen = freeze(synthetic=not args.formal)
    return {"git_head": head, "files_sha256": files, "frozen": frozen}


def check_archive_maps(path, recorded):
    """Check all five serialized tape and update chains using the native archive schema."""
    with tarfile.open(path, "r:gz") as package:
        index = members(package)
        tapes = decode(package.extractfile(index["sampler_tapes.json"]).read())
        updates = csv_rows(package.extractfile(index["tables/optimizer_steps.csv"]).read())
    if set(tapes) != set(recorded["tapes"]):
        raise ValueError("native and certified tape seed sets differ")
    for seed, tape in tapes.items():
        exact(json_identity(tape), recorded["tapes"][seed])
        rows = [row for row in updates if row["seed"] == seed and row["arm"] == PRODUCT]
        if [int(row["step"]) for row in rows] != list(range(1, 211)):
            raise ValueError("archived RNG chain does not have the registered update grid")
        chain = [[r["rng_before_sha256"], r["rng_after_sha256"], decode(r["dropout_json"])] for r in rows]
        exact(json_identity(chain), recorded["rng_chains"][seed])


class Screen:
    def __init__(self, args):
        self.args, self.recipe = args, recipe()
        paths = resolve_output_paths(output_base="outputs" if args.formal else "tmp/merc_co_design",
                                     experiment_date=args.experiment_date, experiment_group=GROUP, batch_id=args.batch_id)
        self.directory = paths.manifest_root
        self.analysis_dir = paths.analysis_root
        self.logs = paths.launcher_log_root
        self.runs = {arm: paths.runs_root / f"{args.batch_id}_{suffix}" for arm, suffix in SUFFIXES.items()}
        self.qualification = self.directory / "preflight.json"
        self.state = self.directory / "state.json"
        self.baseline = self.directory / "baseline.json"
        self.archive = self.analysis_dir.with_suffix(".zip")
        self.epochs = EPOCHS if args.formal else args.epochs
        self.source = None

    def prepare(self, *, verify_weights=False):
        args = self.args
        if args.formal:
            data, reference, live = historical_inputs(args, verify_weights=verify_weights)
            baseline, recorded, digests = load_evidence(args.astra_input, native=reference.paired["references"][PRODUCT])
            if (live["projection"] != recorded["projection"]
                    or live["v1_analysis_reference_sha256"] != recorded["v1_analysis_reference_sha256"]):
                raise ValueError("Astra certificate and live projection or V1 reference differ")
            check_archive_maps(args.paired_archive, recorded)
            if verify_weights and live["weight_certificates"] != recorded["weight_certificates"]:
                raise ValueError("native five-seed weight certification differs from the approved asset")
            live["evidence_digests"] = digests
            data_identity = reference.original["data_identity"]
            self.baseline_data = baseline
        else:
            data = {split: SyntheticDialogues(split) for split in ("train", "dev")}
            reference, live = None, {"synthetic": True, "real_history": "REMOTE_REQUIRED"}
            data_identity = {"kind": "synthetic_train_dev_only", "seed": 100}
        dialogues, support = train_population(data["train"], formal=args.formal)
        self.source = sources(args)
        self.data, self.data_identity, self.reference, self.dialogues, self.support = data, data_identity, reference, dialogues, support
        return live

    def runtime(self, arm, *, ledger=True):
        resolved = {**self.recipe, "task": TASK, "arm": arm, "arm_mode": list(MODES[arm]),
                    "train_support": self.support, "scope": "formal" if self.args.formal else "synthetic",
                    "source_sha256": json_identity(self.source["files_sha256"]),
                    "experiment_date": self.args.experiment_date, "batch_id": self.args.batch_id}
        return Runtime(self.data, arm=arm, recipe=resolved, data_identity=self.data_identity,
                       git_head=self.source["git_head"], synthetic=not self.args.formal, reference=self.reference,
                       ledger=self.runs[arm] / "last_possible_update.json" if ledger and arm != "OFF" else None)

    def stage(self, status, **fields):
        previous = decode(self.state.read_bytes()) if self.state.exists() else {}
        write_json_atomic(self.state, {**previous, **HOLD, "task": TASK, "batch_id": self.args.batch_id,
                                       "experiment_date": self.args.experiment_date, "status": status, **fields})

    def preflight(self):
        if self.qualification.exists() or any(run.exists() for run in self.runs.values()):
            raise ValueError("preflight already exists or the batch already has run evidence")
        live = self.prepare(verify_weights=self.args.formal)
        runtime = self.runtime("AB", ledger=False)
        tape = runtime.audit_sampler(epochs=self.epochs)
        if self.reference is not None and tape != self.reference.paired["tape"]:
            raise ValueError("actual Train/Dev sampling differs from V1")
        first = next(iter(runtime.loader("train", epoch=1)))
        entries = {sample["dialogue_id"]: sample for sample in self.data["train"]}
        candidate = max((row["dialogue_ids"] for steps in tape["train"].values() for row in steps),
                        key=lambda ids: len(ids) * max(len(entries[did]["labels"]) for did in ids))
        longest = collate([entries[did] for did in candidate])
        probe = {"first": probe_update(runtime, first), "largest_padded": probe_update(runtime, longest, resource=True)}
        if not self.args.formal:
            native = self.runtime("OFF", ledger=False)
            native.model.eval()
            baseline = native.endpoint_report()
            self.baseline_data = {endpoint: {"epoch": 0, **baseline} for endpoint in ("Best", "E30")}
        write_json_atomic(self.baseline, self.baseline_data)
        payload = {**HOLD, "status": "PASS", "recipe": self.recipe, "source": self.source,
                   "tape": tape, "history": live, "train_support": self.support, "probe": probe,
                   "baseline_sha256": sha256_file(self.baseline), "free_disk_bytes": disk_usage(self.directory).free,
                   "optimizer_updates": 0}
        write_json_atomic(self.qualification, payload)
        self.stage("PREFLIGHT_PASS", preflight_sha256=sha256_file(self.qualification), training="NOT_STARTED")

    def receipt(self):
        receipt = decode(self.qualification.read_bytes())
        validate_hold(receipt)
        if receipt["status"] != "PASS" or receipt["recipe"] != self.recipe:
            raise ValueError("invalid preflight identity")
        exact(sha256_file(self.baseline), receipt["baseline_sha256"])
        return receipt

    def bind(self):
        receipt = self.receipt()
        live = self.prepare()
        if (self.source != receipt["source"] or self.support != receipt["train_support"]
                or any(json_identity(live[key]) != json_identity(receipt["history"][key])
                       for key in live if key != "environment")):
            raise ValueError("source, population or certified assets differ from preflight")
        if self.runtime("AB", ledger=False).audit_sampler(epochs=self.epochs) != receipt["tape"]:
            raise ValueError("live sampler differs from the qualified tape")
        return receipt

    def approval(self):
        args = self.args
        if not args.formal:
            return None
        if args.approval is None or args.approval_sha256 is None:
            raise ValueError("formal run requires a user-approved resource file and its SHA256")
        exact(sha256_file(args.approval), args.approval_sha256)
        approval = decode(args.approval.read_bytes())
        expected = {"task": TASK, "batch_id": args.batch_id, "experiment_date": args.experiment_date,
                    "approved_head": args.approved_head, "preflight_sha256": sha256_file(self.qualification),
                    "approved": True, "max_updates": 1050, "max_targets": 724500}
        if (set(approval) != set(expected) | {"gpu_budget_seconds", "disk_budget_bytes"}
                or any(approval[k] != v for k, v in expected.items())
                or any(type(approval[k]) is not int or approval[k] <= 0 for k in ("gpu_budget_seconds", "disk_budget_bytes"))):
            raise ValueError("formal approval differs from the registered batch, receipt or budget")
        return approval

    def committed(self, *, strict=True):
        results = {}
        for arm, directory in self.runs.items():
            if (directory / "result.json").exists():
                results[arm] = (read_completed(self.runtime(arm), directory, epochs=self.epochs) if strict
                                else decode((directory / "result.json").read_bytes()))
        return results

    def run(self):
        receipt = self.bind()
        approval = self.approval()
        if self.archive.exists():
            raise ValueError("batch is already archived")
        machine = decode(self.state.read_bytes())
        if self.args.formal and machine.get("approval_sha256") not in (None, self.args.approval_sha256):
            raise ValueError("batch already bound to a different approval")
        if machine["status"] == "RUN_FAILED" and not self.args.resume:
            raise ValueError("an interrupted native run requires explicit resume")
        results = self.committed()
        gpu_seconds = sum(r["seconds"] for result in results.values() for r in result["history"])
        for arm, directory in self.runs.items():
            if arm != "AB" and self.args.formal and not performance_gate(results["AB"])["pass"]:
                if any(self.runs[control].exists() for control in ARMS[1:]):
                    raise ValueError("a control position already exists despite the AB stop decision")
                break
            if arm in results:
                if self.args.formal:
                    validate_tape(results[arm], receipt["tape"])
                continue
            status = "RESUMING" if directory.exists() else "RUNNING"
            if directory.exists() and not self.args.resume:
                raise FileExistsError(f"native run already exists: {directory}")
            runtime = self.runtime(arm)
            if directory.exists():
                last = directory / "checkpoints/last_model.pt"
                checkpoint = load_checkpoint(last, torch.device("cpu")) if last.is_file() else None
                possible = decode(runtime.ledger.read_bytes()) if runtime.ledger.exists() else None
                expected_step = checkpoint["optimizer_steps"] if checkpoint else 0
                bound = {"recipe": json_identity(runtime.experiment), "step": expected_step}
                if possible != (bound if expected_step else None):
                    raise ValueError("uncommitted optimizer work is possible. Preserve the interrupted arm without replay")
                if checkpoint:
                    gpu_seconds += sum(r["seconds"] for r in checkpoint["history"])
            if approval:
                used_disk = sum(file.stat().st_size for run in self.runs.values() if run.is_dir()
                                for file in run.rglob("*") if file.is_file())
                remaining = approval["disk_budget_bytes"] - used_disk
                if remaining <= 0 or disk_usage(self.directory).free < remaining:
                    raise ValueError("remaining disk space or the user-approved disk reservation is insufficient")
                if gpu_seconds >= approval["gpu_budget_seconds"]:
                    raise ValueError("user-approved GPU budget has been consumed")
                runtime.deadline = perf_counter() + approval["gpu_budget_seconds"] - gpu_seconds
            self.stage(status, training="RUNNING", active_arm=arm, approval_sha256=self.args.approval_sha256)
            results[arm] = train_arm(runtime, directory, epochs=self.epochs, resume=directory.exists(),
                                     stop_after=self.args.stop_after)
            if results[arm] is None:
                self.stage("INTERRUPTED", training="INTERRUPTED")
                return
            if self.args.formal:
                validate_tape(results[arm], receipt["tape"])
            gpu_seconds = sum(r["seconds"] for result in results.values() for r in result["history"])
        self.stage("TRAINING_COMPLETE", active_arm=None, training="COMPLETE", arms=list(results),
                   gate=performance_gate(results["AB"]), optimizer_updates=sum(r["optimizer_steps"] for r in results.values()),
                   gpu_seconds=gpu_seconds if self.args.formal else None, elapsed_epoch_seconds=gpu_seconds)

    def analyze(self):
        self.bind()
        results = self.committed()
        if not results:
            raise ValueError("no completed arm to analyze")
        baseline = decode(self.baseline.read_bytes())
        report = write_tables(self.analysis_dir, results, baseline, synthetic=not self.args.formal)
        (self.analysis_dir / "predictions.csv").write_bytes(prediction_csv({"V1": baseline, **results}))
        plot_trajectory(self.analysis_dir)
        self.stage("ANALYZED", scientific=report["scientific"], analysis_sha256=sha256_file(self.analysis_dir / "analysis.json"))

    def collect(self):
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        state = decode(self.state.read_bytes())
        files = {"TASK_STATE.json": self.state}
        for name in ("baseline.json", "preflight.json", "approval.json", "failure.json"):
            path = self.directory / name
            if path.is_file():
                files[name] = path
        for name in ("analysis.json", "trajectory.csv", "predictions.csv", "update_objective.csv",
                     *(f"{plot}.{ext}" for plot in ("accuracy", "weighted_f1", "loss", "objective")
                       for ext in ("png", "svg"))):
            path = self.analysis_dir / name
            if path.is_file():
                files[name if "analysis_sha256" in state else f"partial/{name}"] = path
        for arm, directory in self.runs.items():
            for name in ("result.json", "run_identity.json", "last_possible_update.json"):
                path = directory / name
                if path.is_file():
                    files[f"arms/{SUFFIXES[arm]}/{name}"] = path
        for name in ("plan.log", "preflight.log", "run.log", "analyze.log"):
            path = self.logs / name
            if path.is_file():
                files[f"logs/{name}"] = path
        destination = self.archive.with_suffix(".partial.zip") if self.args.partial else self.archive
        if destination.exists():
            raise FileExistsError(f"preserve the existing archive: {destination}")
        temporary = destination.with_suffix(".zip.tmp")
        sums = {name: sha256_file(path) for name, path in files.items()}
        inventory = {arm: {name: sha256_file(run / "checkpoints" / name) for name in CHECKPOINTS
                           if (run / "checkpoints" / name).is_file()} for arm, run in self.runs.items() if run.exists()}
        checkpoints = json.dumps(inventory, indent=2, sort_keys=True).encode() + b"\n"
        sums["checkpoint_inventory.json"] = digest(checkpoints)
        with ZipFile(temporary, "x", ZIP_DEFLATED) as package:
            for name, path in files.items():
                package.write(path, name)
            package.writestr("checkpoint_inventory.json", checkpoints)
            package.writestr("SHA256SUMS", "".join(f"{sha}  {name}\n" for name, sha in sorted(sums.items())))
        verify_archive(temporary, sha256_file(temporary), synthetic=not self.args.formal)
        temporary.replace(destination)
        self.stage("COLLECTED", archived_status=state["status"], archive_sha256=sha256_file(destination))

    def verify(self):
        if self.args.archive_sha256 is None:
            raise ValueError("verify requires the independently retained archive SHA256")
        archive = self.archive.with_suffix(".partial.zip") if self.args.partial else self.archive
        state, report = verify_archive(archive, self.args.archive_sha256, synthetic=not self.args.formal)
        if (state["batch_id"], state["experiment_date"]) != (self.args.batch_id, self.args.experiment_date):
            raise ValueError("archive belongs to a different batch")
        self.stage("VERIFIED", archive_sha256=self.args.archive_sha256, archive_verification="PASS",
                   evidence="ANALYZED" if report else "FAILURE_OR_PARTIAL",
                   plot_ready=bool(report), partial_archive=self.args.partial)


def probe_update(runtime, batch, *, resource=False):
    device = runtime.device
    devices = [device.index] if device.type == "cuda" else []
    start = perf_counter()
    with torch.random.fork_rng(devices=devices):
        if devices:
            torch.cuda.reset_peak_memory_stats(device)
        runtime.optimizer.zero_grad(set_to_none=True)
        dropout = runtime.model.classifier[4]
        dropout.train()
        reference = training_rng_identity(device)
        x = torch.linspace(.01, 3, batch["labels"].numel() * 300, device=device).reshape(*batch["labels"].shape, 300)
        with torch.random.fork_rng(devices=devices), observe_dropout(dropout) as observed:
            native = dropout(x)
            native_after = training_rng_identity(device)
        if training_rng_identity(device) != reference:
            raise ValueError("dropout shape probe failed to restore RNG")
        with torch.random.fork_rng(devices=devices), observe_dropout(dropout) as shared:
            mask = dropout(torch.ones_like(x))
            torch.testing.assert_close(x * mask, native, rtol=2e-7, atol=0)
            if training_rng_identity(device) != native_after or observed != shared or not torch.equal(mask != 0, native != 0):
                raise ValueError("native/chained dropout mask or RNG differs")
        losses, counts, stats, history, signature = runtime.compute_update(batch, resource_probe=resource)
        losses["objective"].backward()
        gradient = float(history.grad.norm()) if history is not None else 0.
        if stats["support"] and not gradient > 0:
            raise ValueError("strict history received no auxiliary gradient")
        norm = float(torch.nn.utils.clip_grad_norm_(runtime.training_parameters(), 5., error_if_nonfinite=True))
        runtime.optimizer.zero_grad(set_to_none=True)
        return {"seconds": perf_counter() - start, "targets": counts["hard_ce"], "strict_targets": stats["support"],
                "direction_gradient_norm": gradient, "total_gradient_norm": norm, "dropout_signature": signature,
                "allocated_bytes": torch.cuda.max_memory_allocated(device) if devices else None,
                "reserved_bytes": torch.cuda.max_memory_reserved(device) if devices else None,
                "gpu_free_bytes": torch.cuda.mem_get_info(device)[0] if devices else None, "optimizer_updates": 0}


def prediction_csv(entries):
    stream = io.StringIO(newline="")
    fields = ("seed", "mode", "endpoint", "population", "utterance_id", "dialogue_id", "position", "speaker",
              "slot", "true_label", "predicted_label", "logits", "probabilities", "u", "v", "g", "r", "q",
              "fixed_s_logits")
    table = csv.DictWriter(stream, fields)
    table.writeheader()
    for arm, result in sorted(entries.items()):
        for endpoint in ("Best", "E30"):
            report = result[endpoint]
            slots = {}
            for population, rows in (("dev", report["predictions"]), ("fit", report.get("fit_predictions", ()))):
                for row in rows:
                    own = slots.setdefault((population, row["dialogue_id"]), {})
                    slot = own.setdefault(row["speaker"], len(own))
                    if slot >= 2:
                        raise ValueError("prediction table contains an invalid speaker slot")
                    values = {k: row[k] for k in fields if k in row}
                    for key, value in values.items():
                        if isinstance(value, (list, bool)):
                            values[key] = json.dumps(value, allow_nan=False, separators=(",", ":"))
                    table.writerow({"seed": "100", "mode": arm, "endpoint": endpoint, "population": population,
                                    "slot": slot, **values})
    return stream.getvalue().encode("utf-8")


def plot_trajectory(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (directory / "trajectory.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for metric in ("accuracy", "weighted_f1", "loss"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for selection, ax in zip(("fit", "dev"), axes):
            for arm in ("V1", *ARMS):
                data = [r for r in rows if r["arm"] == arm and r["population"].lower() == selection]
                if data:
                    ax.plot([int(r["epoch"]) for r in data], [float(r[metric]) for r in data], label=arm)
            ax.set(xlabel="Epoch", title=selection.title(), ylabel={"loss": "Hard CE"}.get(metric, metric.replace("_", " ")))
        axes[-1].legend()
        for ext in ("png", "svg"):
            fig.savefig(directory / f"{metric}.{ext}", bbox_inches="tight")
        plt.close(fig)
    with (directory / "update_objective.csv").open(encoding="utf-8", newline="") as stream:
        steps = list(csv.DictReader(stream))
    if steps:
        fig, ax = plt.subplots(figsize=(8, 4))
        for arm in ARMS:
            data = [r for r in steps if r["arm"] == arm]
            if data:
                ax.plot([int(r["step"]) for r in data], [float(r["objective"]) for r in data], label=arm)
        ax.set(xlabel="Optimizer step", ylabel="Update objective")
        ax.legend()
        for ext in ("png", "svg"):
            fig.savefig(directory / f"objective.{ext}", bbox_inches="tight")
        plt.close(fig)


def verify_archive(path, sha, *, synthetic):
    exact(sha256_file(path), sha)
    with ZipFile(path) as archive:
        names = archive.namelist()
        if (len(names) != len(set(names)) or any("\\" in n or ":" in n or n.startswith("/")
                or PurePosixPath(n).as_posix() != n or ".." in PurePosixPath(n).parts for n in names)):
            raise ValueError("unexpected or duplicate archive path")
        entries = [line.split("  ", 1) for line in archive.read("SHA256SUMS").decode().splitlines()]
        if len(names) != len(entries) + 1 or {n for _, n in entries} != set(names) - {"SHA256SUMS"}:
            raise ValueError("archive inventory differs")
        files = {}
        for sha256, name in entries:
            files[name] = archive.read(name)
            exact(digest(files[name]), sha256)
    state = decode(files["TASK_STATE.json"])
    validate_hold(state)
    if state["task"] != TASK:
        raise ValueError("archive task differs")
    report = None
    inventory = decode(files["checkpoint_inventory.json"])
    if not synthetic and state.get("approval_sha256"):
        exact(digest(files["approval.json"]), state["approval_sha256"])
    if "analysis.json" in files:
        plots = {f"{metric}.{ext}" for metric in ("accuracy", "weighted_f1", "loss", "objective")
                 for ext in ("png", "svg")}
        if not plots <= set(files):
            raise ValueError("analyzed archive is missing registered plots")
        exact(digest(files["analysis.json"]), state["analysis_sha256"])
        baseline = decode(files["baseline.json"])
        preflight = decode(files["preflight.json"])
        validate_hold(preflight)
        exact(digest(files["baseline.json"]), preflight["baseline_sha256"])
        results = {arm: decode(files[f"arms/{suffix}/result.json"]) for arm, suffix in SUFFIXES.items()
                   if f"arms/{suffix}/result.json" in files}
        for arm, result in results.items():
            validate_hold(result)
            if inventory[arm] != result["checkpoints"]:
                raise ValueError("result and actual checkpoint SHA inventory differ")
            identity = decode(files[f"arms/{SUFFIXES[arm]}/run_identity.json"])
            if identity["runtime"]["experiment"] != result["experiment"]:
                raise ValueError("archived run/result recipe differs")
            if not synthetic:
                validate_tape(result, preflight["tape"])
        if not synthetic and any(arm != "AB" for arm in results) and (
                "AB" not in results or not performance_gate(results["AB"])["pass"]):
            raise ValueError("archived controls lack the same-Best AB performance approval")
        report = analyze(results, baseline, synthetic=synthetic)
        if (decode(files["analysis.json"]) != report
                or files["predictions.csv"] != prediction_csv({"V1": baseline, **results})
                or any(files[name] != raw for name, raw in metric_csv(results, baseline).items())):
            raise ValueError("archive analysis or prediction CSV failed independent reproduction")
    exact(sha256_file(path), sha)
    return state, report


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "preflight", "run", "status", "analyze", "collect", "verify",
                                           "audit-history", "verify-history"))
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--formal", action="store_true")
    scope.add_argument("--synthetic", action="store_true")
    parser.add_argument("--experiment-date", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--approved-head")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--astra-input", type=Path)
    parser.add_argument("--original-archive", type=Path, default=HISTORY_ORIGINAL)
    parser.add_argument("--paired-archive", type=Path, default=HISTORY_PAIRED)
    parser.add_argument("--projection-dir", type=Path, default=PROJECTION)
    args = parser.parse_args(argv)
    if (not 1 <= args.epochs <= EPOCHS or args.formal and (args.stop_after is not None or args.epochs != 2)
            or args.stop_after is not None and (args.action != "run" or not 1 <= args.stop_after < args.epochs)
            or args.resume and args.action != "run" or args.partial and args.action not in ("collect", "verify")):
        parser.error("invalid synthetic stop or epoch options")
    if args.formal and args.action in ("preflight", "run", "analyze") and (
            not re.fullmatch("[0-9a-f]{40}", args.approved_head or "") or args.astra_input is None):
        parser.error("formal execution requires --approved-head and --astra-input")
    torch.set_num_threads(24 if args.formal else 1)
    return args


def main(argv=None):
    args = cli(argv)
    screen = Screen(args)
    if args.action == "plan":
        print(json.dumps({"task": TASK, "recipe": screen.recipe, "order": ARMS, "runs": {k: str(v) for k, v in screen.runs.items()},
                          "preflight": str(screen.qualification), "archive": str(screen.archive), **HOLD}, indent=2))
        return
    if args.action == "status":
        print(screen.state.read_text(encoding="utf-8") if screen.state.exists() else "NOT_STARTED")
        return
    if args.formal and ROOT.resolve() != UBUNTU:
        raise ValueError("formal actions must use the one authorized Ubuntu worktree")
    screen.directory.mkdir(parents=True, exist_ok=True)
    with batch_lock(screen.directory / ".lock"):
        if args.action in ("audit-history", "verify-history"):
            if args.astra_input is None:
                raise ValueError("history audit requires the approved Astra input ZIP")
            baseline, certificate, digests = load_evidence(args.astra_input)
            record = screen.directory / "history-certificate.json"
            predictions = screen.directory / "history-predictions.csv"
            if args.action == "audit-history":
                if record.exists() or predictions.exists():
                    raise FileExistsError("preserve existing history round-trip evidence")
                write_json_atomic(record, {"package_sha256": INPUT_SHA, "certificate": certificate, "digests": digests})
                predictions.write_bytes(prediction_csv({"V1": baseline}))
            else:
                recovered = decode(record.read_bytes())
                exact(recovered["package_sha256"], INPUT_SHA)
                if (validate_certificate(recovered["certificate"]) != digests or recovered["digests"] != digests
                        or recovered["certificate"] != certificate
                        or predictions.read_bytes() != prediction_csv({"V1": baseline})):
                    raise ValueError("historical JSON/CSV round-trip differs from the approved source")
            print(json.dumps({"action": args.action, "seed_digests": digests, "prediction_sha256": sha256_file(predictions)}))
            return
        try:
            if args.action == "run" and args.formal:
                approval = screen.approval()
                target = screen.directory / "approval.json"
                if target.exists() and decode(target.read_bytes()) != approval:
                    raise ValueError("previously retained approval differs")
                if not target.exists():
                    raw = args.approval.read_bytes()
                    exact(digest(raw), args.approval_sha256)
                    temporary = target.with_suffix(".json.tmp")
                    temporary.write_bytes(raw)
                    temporary.replace(target)
                exact(sha256_file(target), args.approval_sha256)
            getattr(screen, args.action)()
        except Exception as error:
            failure = {"action": args.action, "type": type(error).__name__, "reason": str(error)}
            fail_path = screen.directory / "failure.json"
            previous = decode(fail_path.read_bytes()) if fail_path.exists() else []
            write_json_atomic(fail_path, [*previous, failure])
            if args.action in ("preflight", "run", "analyze"):
                fields = {"training": "INTERRUPTED"} if args.action == "run" else {}
                screen.stage(args.action.upper() + "_FAILED", failure=failure, **fields)
            raise
    print(screen.state.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
