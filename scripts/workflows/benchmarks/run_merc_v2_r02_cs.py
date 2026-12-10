"""Independent V2-R02-CS smoke, preflight, and gated Train/Dev lifecycle."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_r02_cs_analysis import export, verify
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import read_completed
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as V1_CONFIG, PARAMETERS
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import load_inputs
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_frozen, read_json
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError, load_reference
from scripts.runtime.multidag_cl_v2_r01_r.runtime import _v1_initialization
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION, PROJECTION_HASHES
from scripts.runtime.multidag_cl_v2_r02_cs.coverage import prior_train_evidence, read_real_inputs, replay
from scripts.runtime.multidag_cl_v2_r02_cs.pairing import Turn
from scripts.runtime.multidag_cl_v2_r02_cs.probe import deployment_probe, qualification
from scripts.runtime.multidag_cl_v2_r02_cs.runtime import Runtime
from scripts.runtime.multidag_cl_v2_r02_cs.spec import (
    ARM, CONFIG, EPOCHS, EXPORTED_TAPE_SHA, GROUP, R01_ARCHIVE, R01_ARCHIVE_SHA, ROOT, TASK, TRAINING, UPDATES, load_recipe,
)
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import population
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from utils.output_paths import resolve_experiment_date, resolve_output_paths

SCHEMA = "multidag_cl_v2_r02_cs_batch_v1"
GUARD = ROOT / "scripts/dev/check_workstream.py"
SYNTHETIC_ROOT = ROOT / "tmp/r2_implementation_002/runs"


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def source_identity(args, recipe, *, formal):
    head = git("rev-parse", "HEAD")
    if formal:
        if not recipe["enabled"] or head != args.approved_head:
            raise ValueError("formal preparation requires the enabled recipe and the approved full HEAD")
        subprocess.run([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, check=True, stdout=sys.stderr)
    # Collect the normal imports below after they are loaded so their exact bytes bind the preflight.
    from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes

    files = source_hashes(ROOT, (Path(__file__).resolve(), args.config.resolve(), GUARD,
                               V1_CONFIG, ROOT / F0_CONFIG, ROOT / CONFIG_DIR / "fold_identities.json"))
    if formal:
        paths = sorted(files)
        if set(git("ls-files", "--", *paths).splitlines()) != set(paths) or git("diff", "--name-only", "HEAD", "--", *paths):
            raise ValueError("formal source closure must match the tracked approved HEAD")
    return {**HOLD, "schema": SCHEMA, "task": TASK, "git_head": head, "files_sha256": files, "recipe": recipe,
            "mode": "formal" if formal else "synthetic", "date": args.experiment_date, "batch_id": args.batch_id}


def synthetic_turns(dataset):
    dialogues = {}
    for i, row in enumerate(dataset):
        session = f"Ses{i % 4 + 1:02d}"
        dialogues[row["dialogue_id"]] = tuple(Turn(uid, label, session, session + "FM"[slot], t)
            for t, (uid, label, slot) in enumerate(zip(row["utterance_ids"], row["labels"].tolist(),
                                                       row["speaker_ids_int"].tolist()), 1))
    return dialogues


def reference_for(args):
    receipt, reference = load_reference(args.paired_archive, args.original_archive)
    if reference is None:
        raise FileNotFoundError(canonical(receipt))
    return reference


def _trace(coverage):
    return [{k: v for k, v in row.items() if k not in ("epoch", "batch", "dialogues", "batch_sha256")}
            for row in coverage["batches"]]


def _trace_sha(coverage):
    return json_identity([row["trajectory_sha256"] for row in coverage["batches"]])


def _state(identity, phase):
    return {**HOLD, "schema": SCHEMA, "task": TASK, "date": identity["date"], "batch_id": identity["batch_id"],
            "mode": identity["mode"], "git_head": identity["git_head"], "source_sha256": json_identity(identity), "phase": phase}


def _record_failure(state, path, phase, error):
    status = status_for(error)
    invalid = state["mode"] == "formal" and phase == "training" and status not in ("ASSET_UNAVAILABLE", "INTERRUPTED")
    state.update(phase=f"{phase}_failed", failure={"status": status, "detail": str(error)},
                 classification={"status": "INVALID" if invalid else "NOT_EVALUATED"})
    write_json_atomic(path, state)


def pairing_preflight(args, paths, identity):
    manifest = paths.manifest_root
    manifest.mkdir(parents=True, exist_ok=False)
    state = _state(identity, "pairing_running")
    state_path = manifest / "state.json"
    with batch_lock(manifest / ".lock"):
        write_json_atomic(state_path, state)
        try:
            dialogues, train_tape = read_real_inputs(args.projection_dir, args.r01_archive)
            coverage = replay(dialogues, train_tape, formal=True)
            coverage.update(source_sha256=json_identity(identity), projection_sha256=PROJECTION_HASHES,
                            exported_tape_sha256=EXPORTED_TAPE_SHA, prior_archive_sha256=R01_ARCHIVE_SHA,
                            model_forwards=0, optimizer_updates=0)
            output = manifest / "pairing_coverage.json"
            write_json_atomic(output, coverage)
            state.update(phase="pairing_passed" if coverage["status"] == "PASS" else "pairing_below_target",
                         pairing_sha256=sha256_file(output))
            write_json_atomic(state_path, state)
            return {"status": coverage["status"], "overall": coverage["overall"], "classes": coverage["classes"],
                    "sessions": coverage["sessions"], "gates": coverage["gates"], "pairing_sha256": state["pairing_sha256"],
                    "report": output.as_posix()}
        except (Exception, KeyboardInterrupt) as error:
            _record_failure(state, state_path, "pairing", error)
            raise


def _coverage_receipt(paths, state, identity):
    path = paths.manifest_root / "pairing_coverage.json"
    if state.get("pairing_sha256") != sha256_file(path):
        raise ValueError("registered pairing receipt hash differs")
    coverage = read_json(path)
    validate_hold(coverage)
    if (coverage["status"] != "PASS" or coverage["mode"] != "formal" or not all(coverage["gates"].values())
            or coverage["source_sha256"] != json_identity(identity) or len(coverage["batches"]) != UPDATES):
        raise ValueError("formal pairing coverage has not passed")
    return coverage


def _prepared_synthetic(args, identity, *, epochs, tape=None):
    torch.set_num_threads(1)
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    entries = population(datasets)
    dialogues = synthetic_turns(datasets["train"])
    run_identity = {**identity, "data_identity": {"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)},
                    "environment": {"python": sys.version, "torch": str(torch.__version__), "threads": 1,
                                    "matplotlib": version("matplotlib")}}
    runtime = _runtime(run_identity, datasets, dialogues)
    checked_tape = runtime.audit_sampler(epochs=epochs)
    if tape is not None and checked_tape != tape:
        raise ValueError("synthetic tape changed on resume")
    coverage = replay(dialogues, checked_tape["train"], formal=False)
    if args.recipe["enabled"]:
        runtime.pair_trace = _trace(coverage)
    return runtime, entries, checked_tape, coverage, run_identity


def _runtime(identity, datasets, dialogues, reference=None, coverage=None):
    experiment = {**HOLD, "task": TASK, "arm": ARM, "seed": TRAINING["seed"], "batch_id": identity["batch_id"],
                  "experiment_date": identity["date"], "mode": identity["mode"], "prepared_sha256": json_identity(identity)}
    return Runtime(datasets, experiment=experiment, data_identity=identity["data_identity"], git_head=identity["git_head"],
                   synthetic=identity["mode"] == "synthetic", enabled=identity["recipe"]["enabled"], dialogues=dialogues,
                   reference=reference, pair_trace=_trace(coverage) if coverage is not None else None)


def _prepared_formal(args, identity, coverage, receipt):
    reference = reference_for(args)
    environment = formal_environment(reference.original)
    dialogues, train_tape = read_real_inputs(args.projection_dir, args.r01_archive)
    if train_tape != reference.paired["tape"]["train"] or json_identity(environment) != json_identity(receipt["environment"]):
        raise ValueError("source tape or formal runtime environment differs from preflight")
    frozen, _ = read_frozen(ROOT)
    history = {"data_identity": reference.original["data_identity"], "batch_pairing": reference.paired["pairing"]}
    datasets, entries, projection, summary = load_inputs(args.projection_dir, frozen, history, reference.original["f0_bridge"])
    if (list(entries["dev"]) != reference.paired["dev"] or projection != reference.paired["projection"]
            or len(entries["train"]) != 4830 or len(entries["dev"]) != 980):
        raise ValueError("projected Train/Dev population differs from P")
    run_identity = {**identity, "data_identity": reference.original["data_identity"], "environment": environment,
                    "population": summary, "projection": projection, "history": reference.receipt,
                    "pairing_sha256": receipt["pairing_sha256"]}
    runtime = _runtime(run_identity, datasets, dialogues, reference, coverage)
    tape = runtime.audit_sampler()
    if tape != reference.paired["tape"] or runtime.initialization != receipt["initialization"]:
        raise ValueError("actual loader or initialization differs from the certified V1 preflight")
    return runtime, entries, tape, run_identity, reference


def _gpu_preflight(args, paths, identity, state, coverage):
    reference = reference_for(args)
    tape, _, projection = prior_train_evidence(args.r01_archive)
    if tape != reference.paired["tape"]["train"] or projection != reference.paired["projection"]:
        raise ValueError("exported tape or projection does not match the original V1 reference")
    environment = formal_environment(reference.original)
    device = torch.device("cuda:0")
    initialization = _v1_initialization(training_rng_identity(device))
    if json_identity(initialization) != json_identity(reference.paired["p"]["initialization"]):
        raise ValueError("V100 preflight initialization or main RNG differs from V1")
    probe = qualification(device, measure=True)
    receipt = {**HOLD, "status": "PASS", "mode": "formal", "source_sha256": json_identity(identity),
               "pairing_sha256": state["pairing_sha256"], "pair_trajectory_sha256": _trace_sha(coverage),
               "environment": environment, "initialization": initialization,
               "history": reference.receipt, "optimizer_updates": 0, "probe": probe}
    path = paths.manifest_root / "preflight.json"
    write_json_atomic(path, receipt)
    state.update(phase="preflight_passed", preflight_sha256=sha256_file(path))
    state.pop("failure", None)
    write_json_atomic(paths.manifest_root / "state.json", state)
    return {"status": "PASS", "preflight_sha256": state["preflight_sha256"], "receipt": path.as_posix()}


def batch(args, paths, identity):
    action, synthetic = args.action, args.synthetic
    manifest, run = paths.manifest_root, paths.run_root
    state_file, receipt_file, tape_file = (manifest / name for name in ("state.json", "preflight.json", "sampler_tape.json"))
    archive = paths.analysis_root.with_name(paths.analysis_root.name + ".tar.gz")
    fresh = action == "smoke"
    if fresh:
        if any(p.exists() for p in (run, archive, paths.analysis_root)):
            raise ValueError("run or analysis ID already exists")
        manifest.mkdir(parents=True, exist_ok=False)
    if not manifest.is_dir():
        raise FileNotFoundError("batch has no registered preflight")
    with batch_lock(manifest / ".lock"):
        state = _state(identity, "preflight_running") if fresh else read_json(state_file)
        validate_hold(state)
        if state["source_sha256"] != json_identity(identity):
            raise ValueError("registered batch source, config or HEAD differs")
        phase = state["phase"]
        allowed = {"gpu-preflight": ("pairing_passed", "gpu_preflight_failed"), "run": ("preflight_passed",),
                   "resume-training": ("training", "training_failed", "training_paused"),
                   "resume-analysis": ("training", "training_failed", "analysis", "analysis_failed"),
                   "collect": ("complete",)}
        if not fresh and phase not in allowed[action]:
            raise ValueError(f"{action} is incompatible with batch phase {phase}")
        if action == "collect":
            checked = verify(archive)
            if checked != state["archive"]:
                raise ValueError("published archive differs from the committed batch")
            return {"archive_path": archive.as_posix(), **checked}
        stage = "preflight" if fresh else "gpu_preflight" if action == "gpu-preflight" else action.replace("-", "_")
        if fresh:
            write_json_atomic(state_file, state)
        try:
            if action == "gpu-preflight":
                return _gpu_preflight(args, paths, identity, state, _coverage_receipt(paths, state, identity))
            if not fresh:
                digest = sha256_file(receipt_file)
                if state["preflight_sha256"] != digest or not synthetic and args.preflight_sha != digest:
                    raise ValueError("approved preflight hash or registered batch receipt differs")
                receipt = read_json(receipt_file)
                validate_hold(receipt)
                if receipt["status"] != "PASS" or receipt["source_sha256"] != json_identity(identity) or receipt["optimizer_updates"] != 0:
                    raise ValueError("preflight receipt does not authorize this execution identity")
            reference = None
            if synthetic:
                epochs = args.epochs if fresh else state["epochs"]
                runtime, entries, tape, coverage, run_identity = _prepared_synthetic(
                    args, identity, epochs=epochs, tape=None if fresh else read_json(tape_file))
                if fresh:
                    probe = qualification(torch.device("cpu"))
                    receipt = {**HOLD, "status": "PASS", "mode": "synthetic", "source_sha256": json_identity(identity),
                               "pair_trajectory_sha256": _trace_sha(coverage), "initialization": runtime.initialization,
                               "optimizer_updates": 0, "probe": probe}
                    write_json_atomic(tape_file, tape)
                    write_json_atomic(receipt_file, receipt)
                    state.update(epochs=epochs, preflight_sha256=sha256_file(receipt_file))
            else:
                coverage = _coverage_receipt(paths, state, identity)
                if receipt["mode"] != "formal" or receipt["pairing_sha256"] != state["pairing_sha256"]:
                    raise ValueError("GPU and coverage receipts do not belong to the same batch")
                runtime, entries, tape, run_identity, reference = _prepared_formal(args, identity, coverage, receipt)
                epochs = EPOCHS
            if receipt["pair_trajectory_sha256"] != _trace_sha(coverage):
                raise ValueError("static/actual expected pairing trajectory identity differs")
            completed = (run / "result.json").is_file()
            if action.startswith("resume-") and completed != (action == "resume-analysis"):
                raise ValueError("use resume-analysis for a committed result and resume-training otherwise")
            if action != "resume-analysis":
                stage = "training"
                state.update(phase=stage)
                write_json_atomic(state_file, state)
                stop = args.stop_after if fresh else None
                train_arm(runtime, run, epochs=epochs,
                          resume=action == "resume-training" and run.exists(), stop_after=stop)
                if stop is not None:
                    state.update(phase="training_paused")
                    write_json_atomic(state_file, state)
                    return {"status": "TRAINING_PAUSED", "committed_epoch": stop}
            stage = "analysis"
            state.update(phase=stage)
            write_json_atomic(state_file, state)
            result = read_completed(runtime, run, epochs=epochs)
            checked = export(paths.analysis_root, archive, result=result, dev=runtime.dataset("dev"),
                             expected=entries["dev"], identity=run_identity, preflight=receipt,
                             tape=tape, coverage=coverage, reference=reference,
                             deployment=lambda: deployment_probe(runtime.model))
            state.update(phase="complete", archive=checked, classification=checked["classification"])
            state.pop("failure", None)
            write_json_atomic(state_file, state)
            return {"archive_path": archive.as_posix(), **checked}
        except (Exception, KeyboardInterrupt) as error:
            # Keep retry actions valid if preparation itself failed before a transaction started.
            if stage in ("resume_training", "resume_analysis", "run"):
                state["failure"] = {"status": status_for(error), "detail": str(error)}
                write_json_atomic(state_file, state)
            else:
                _record_failure(state, state_file, stage, error)
            raise


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "history-check", "pairing-preflight", "gpu-preflight", "smoke", "run", "resume-training",
                 "resume-analysis", "status", "collect", "verify"):
        command = subs.add_parser(name)
        if name == "verify":
            command.add_argument("archive", type=Path)
            continue
        command.add_argument("--config", type=Path, default=CONFIG)
        if name == "plan":
            continue
        if name in ("history-check", "gpu-preflight", "run", "resume-training", "resume-analysis"):
            command.add_argument("--original-archive", type=Path, default=ROOT / HISTORY_ORIGINAL)
            command.add_argument("--paired-archive", type=Path, default=ROOT / HISTORY_PAIRED)
        if name == "history-check":
            continue
        if name in ("pairing-preflight", "gpu-preflight", "run", "resume-training", "resume-analysis"):
            command.add_argument("--r01-archive", type=Path, default=ROOT / R01_ARCHIVE)
            command.add_argument("--projection-dir", type=Path, default=ROOT / PROJECTION)
        command.add_argument("--experiment-date", required=True)
        command.add_argument("--batch-id", required=True)
        if name in ("pairing-preflight", "gpu-preflight", "run", "resume-training", "resume-analysis", "collect"):
            command.add_argument("--approved-head", required=name in ("pairing-preflight", "gpu-preflight", "run"))
        if name in ("run", "resume-training", "resume-analysis"):
            command.add_argument("--preflight-sha")
            if name != "resume-analysis":
                command.add_argument("--formal-train-dev", action="store_true")
        if name in ("resume-training", "resume-analysis", "collect", "status"):
            command.add_argument("--synthetic", action="store_true")
        else:
            command.set_defaults(synthetic=name == "smoke")
        if name in ("smoke", "resume-training", "resume-analysis", "collect", "status"):
            command.add_argument("--synthetic-root", type=Path, default=SYNTHETIC_ROOT)
        if name == "smoke":
            command.add_argument("--epochs", type=int, choices=range(1, 4), default=2)
            command.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    if args.action in ("run", "resume-training", "resume-analysis") and not args.synthetic:
        if not (args.approved_head and args.preflight_sha and (args.action == "resume-analysis" or args.formal_train_dev)):
            parser.error("formal execution needs --approved-head, --preflight-sha and explicit --formal-train-dev for training")
    if args.action == "collect" and not args.synthetic and not args.approved_head:
        parser.error("formal collect requires --approved-head")
    if args.action == "smoke" and args.stop_after is not None and not 1 <= args.stop_after < args.epochs:
        parser.error("--stop-after must be an epoch before the synthetic endpoint")
    return args


def status_for(error):
    if isinstance(error, FileNotFoundError):
        return "ASSET_UNAVAILABLE"
    if isinstance(error, ReferenceError):
        return error.status
    if isinstance(error, KeyboardInterrupt):
        return "INTERRUPTED"
    return "ENGINEERING_ERROR"


def main(argv=None):
    args = parse(argv)
    try:
        if args.action == "verify":
            result = verify(args.archive)
        else:
            args.recipe = load_recipe(args.config)
            if args.action == "plan":
                result = {**HOLD, "status": "PLANNED_ONLY", "recipe": args.recipe, "formal_updates": UPDATES,
                          "train_deploy_parameters": PARAMETERS[PRODUCT], "new_train_deploy_parameters": [0, 0]}
            elif args.action == "history-check":
                result, _ = load_reference(args.paired_archive, args.original_archive)
            else:
                date = resolve_experiment_date(args.experiment_date, config=args.recipe)
                base = args.synthetic_root if args.synthetic else ROOT / args.recipe["output"]["root"]
                paths = resolve_output_paths(output_base=base, experiment_date=date,
                    experiment_group=GROUP + ("_synthetic" if args.synthetic else ""), batch_id=args.batch_id,
                    run_id=f"v2_r02_cs_s100_{args.batch_id}")
                if args.action == "status":
                    result = read_json(paths.manifest_root / "state.json")
                    validate_hold(result)
                else:
                    identity = source_identity(args, args.recipe, formal=not args.synthetic)
                    result = (pairing_preflight(args, paths, identity) if args.action == "pairing-preflight"
                              else batch(args, paths, identity))
        print(canonical(result))
        return {"ASSET_UNAVAILABLE": 3, "BELOW_TARGET": 8}.get(result.get("status"), 0)
    except (Exception, KeyboardInterrupt) as error:
        status = status_for(error)
        result = {"status": status, "detail": str(error)}
        if args.action == "pairing-preflight" and status == "ASSET_UNAVAILABLE":
            result["real_pairing_coverage"] = ("NOT_RUN_LOCAL_ASSET_UNAVAILABLE" if sys.platform == "win32"
                                               else "NOT_RUN_ASSET_UNAVAILABLE")
        print(canonical(result), file=sys.stderr)
        return {"ASSET_UNAVAILABLE": 3, "IDENTITY_MISMATCH": 4, "UNSUPPORTED_SCHEMA": 7, "INTERRUPTED": 130}.get(status, 5)


if __name__ == "__main__":
    raise SystemExit(main())
