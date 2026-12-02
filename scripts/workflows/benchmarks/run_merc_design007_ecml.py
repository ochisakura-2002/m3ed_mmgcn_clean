"""Plan, preflight, run, resume and collect the one-arm P-Track A1 experiment."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import torch
import yaml

from models.experimental.multidag_cl_design007_ecml import ARM, PARAMETERS, WEIGHT
from scripts.analysis.models.multidag_cl.design007_ecml_analysis import export, verify
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, PROJECTION_MANIFEST, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime
from scripts.runtime.multidag_cl_deep_integrated_003.spec import ENDPOINT, ROOT, SEED, STEPS, load_recipe
from scripts.runtime.multidag_cl_design003_p2.history import require
from scripts.runtime.multidag_cl_design007_ecml.preflight import deployment_probe, first_update, measure_resources
from scripts.runtime.multidag_cl_design007_ecml.runtime import IdentityMismatch, Runtime, weight_snapshot
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, load_inputs
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_frozen, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime, SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import population
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from scripts.workflows.benchmarks.run_merc_design005_cie import (
    DEFAULT_INPUTS, PAIRED_RECIPE, P_CONFIG, failure, git, history_check as certify_history,
)
from scripts.workflows.benchmarks.run_pil_screen import PROJECTION_SHA
from utils.output_paths import resolve_output_paths


TASK = "MERC_DESIGN_007_ECML_IMPLEMENTATION_001"
BASE = "30bb092a2369b955cafae55d314bba3f5eea1a53"
GROUP = "merc_design007_ecml"
SCHEMA = "merc_design007_ecml_batch_v1"
LOCAL = Path("tmp") / TASK
CONFIG = "configs/multidag_cl/design007_ecml/seed100.yaml"
UPDATES = ENDPOINT * STEPS
CHINA = timezone(timedelta(hours=8))
SOURCES = {
    CONFIG, "models/experimental/multidag_cl_design007_ecml.py",
    "scripts/runtime/multidag_cl_design007_ecml/runtime.py",
    "scripts/runtime/multidag_cl_design007_ecml/preflight.py",
    "scripts/analysis/models/multidag_cl/design007_ecml_analysis.py",
    "scripts/workflows/benchmarks/run_merc_design007_ecml.py",
}
CHECKPOINTS = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
FROZEN_PLOT_SCRIPT = "scripts/analysis/models/multidag_cl/design006_pair_moment_plots.py"
E30_DEPLOY = "e30_deploy_state_dict.pt"
RESUMABLE = {"resume-training": {"TRAINING", "TRAINING_INTERRUPTED"},
             "resume-analysis": {"TRAINING_COMPLETE", "ANALYSIS", "ANALYSIS_INTERRUPTED"}}
FIXED_SOURCES = (Path(__file__).resolve(), *(ROOT / name for name in (
    CONFIG, P_CONFIG, PAIRED_RECIPE, F0_CONFIG, Path(CONFIG_DIR) / "fold_identities.json",
    "scripts/dev/check_workstream.py")))


def recipe():
    expected = {"schema": "merc_design007_ecml_recipe_v1", "task": TASK, "protocol": PROTOCOL,
                "source_recipe": "configs/multidag_cl/deep_integrated_003/seed100.yaml",
                "arm": ARM, "ecml_enabled": True, "condition_weight": WEIGHT, "seed": SEED, "epochs": ENDPOINT,
                "steps_per_epoch": STEPS, "total_updates": UPDATES, "output_group": GROUP, "test": "HOLD"}
    config = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(canonical(config) == canonical(expected), "changed A1 scientific recipe or budget")
    training = load_recipe()["training"]
    return {**config, "training": {**training, "auxiliary_weights": {}}, "dropout": .4,
            "objective": "hard_ce + .2 * conditional_margin", "target_order": ["q", "h"]}


def source_identity(approved_head=None, *, formal=False):
    # Include the recipes that the frozen history/projection validators read as data.
    files = source_hashes(ROOT, (*FIXED_SOURCES, ROOT / FROZEN_PLOT_SCRIPT))
    inventory = {name: sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                 for name in files if not name.startswith("tests/")}
    require(SOURCES <= set(inventory), "A1 candidate source is missing from the closure")
    head = git("rev-parse", "HEAD")
    frozen = sorted(set(inventory) - SOURCES)
    require(set(git("ls-tree", "-r", "--name-only", BASE, "--", *frozen).splitlines()) == set(frozen)
            and not git("diff", "--name-only", BASE, "--", *frozen), "frozen A1 dependency differs from task base")
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, head], cwd=ROOT, check=True)
    require(not git("diff", "--cached", "--name-only"), "A1 requires an empty index")
    if formal:
        require(sys.platform == "linux" and approved_head == head and head != BASE,
                "formal A1 requires the full approved Ubuntu HEAD")
        subprocess.run([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"], cwd=ROOT, check=True)
        require(not git("diff", "--name-only", "HEAD", "--", *sorted(inventory))
                and set(git("ls-files", "--", *sorted(inventory)).splitlines()) == set(inventory),
                "A1 closure differs from the approved HEAD")
    return {"git_head": head, "files_lf_sha256": inventory, "base_head": BASE, "candidate_files": sorted(SOURCES),
            "frozen_files": frozen, "hash_policy": "SHA256 over LF-normalized source"}


def history_check(paths, *, formal=False):
    result, paired, original = certify_history(paths, required=formal)
    if formal:
        require(result["assets"]["fusion"]["status"] == "CERTIFIED",
                "formal A1 requires the certified Fusion archive bridge")
    return result, paired, original


@dataclass
class Prepared:
    identity: dict
    datasets: dict
    entries: dict
    history: dict = None

    def runtime(self, state):
        experiment = {**HOLD, "task": TASK, "arm": ARM, "seed": SEED, "mode": state["mode"],
                      "batch_id": state["batch_id"], "experiment_date": state["experiment_date"],
                      "prepared_identity_sha256": state["identity_sha256"]}
        return Runtime(self.datasets, experiment=experiment, data_identity=self.identity["data_identity"],
                       git_head=self.identity["git_head"], synthetic=state["mode"] == "synthetic", history=self.history)


def prepare(mode, approved_head=None):
    formal = mode == "formal"
    identity = {**HOLD, **source_identity(approved_head, formal=formal), "task": TASK, "mode": mode, "recipe": recipe()}
    if not formal:
        datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
        entries = population(datasets)
        identity.update(data_identity={"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)},
                        environment={"python": sys.version, "torch": str(torch.__version__),
                                     "threads": torch.get_num_threads()},
                        history={"status": "REMOTE_REQUIRED", "fixture": "SyntheticDialogues Train/Dev"})
        return Prepared(identity, datasets, entries)
    inputs = {name: (ROOT / path).resolve() for name, path in DEFAULT_INPUTS.items()}
    receipt, paired, original = history_check(inputs, formal=True)
    environment = formal_environment(original)
    provenance = inputs["projection"] / PROJECTION_MANIFEST
    require(read_json(provenance)["sha256"] == PROJECTION_SHA, "A1 Train/Dev projection hashes differ")
    frozen, _ = read_frozen(ROOT)
    history_input = {"data_identity": original["data_identity"], "batch_pairing": paired["pairing"]}
    datasets, entries, projection, summary = load_inputs(inputs["projection"], frozen, history_input, original["f0_bridge"])
    require(list(entries["dev"]) == paired["dev"] and projection == paired["projection"],
            "A1 Train/Dev projection differs from historical P")
    identity.update(data_identity=original["data_identity"], projection=projection, population=summary,
                    environment=environment, history=receipt, inputs={k: str(v) for k, v in inputs.items()},
                    projection_provenance_sha256=sha256_file(provenance))
    return Prepared(json.loads(canonical(identity)), datasets, entries, paired)


def locate(args):
    synthetic = args.mode == "synthetic"
    paths = resolve_output_paths(output_base=ROOT / (LOCAL if synthetic else Path("outputs")),
        experiment_date=args.date, experiment_group=GROUP + ("_cpu" if synthetic else ""), batch_id=args.batch_id)
    for path in (paths.manifest_root, paths.runs_root, paths.analysis_root, paths.launcher_log_root):
        require(path == path.resolve(), f"redirected A1 output: {path}")
    return paths


def run_dir(paths):
    path = paths.runs_root / ("a1_s100_" + paths.manifest_root.name)
    require(path == path.resolve(), "redirected A1 run")
    return path


def archived(paths):
    path = paths.analysis_root.with_name(paths.analysis_root.name + ".tar.gz")
    require(not path.is_symlink(), "redirected A1 archive")
    return path


def state_at(paths, args):
    state = read_json(paths.manifest_root / "state.json")
    validate_hold(state)
    require((state["schema"], state["task"], state["mode"], state["experiment_date"], state["batch_id"])
            == (SCHEMA, TASK, args.mode, args.date, args.batch_id)
            and state["identity_sha256"] == json_identity(state["identity"])
            and (args.mode != "formal" or (state["epochs"], state["planned_formal_updates"]) == (ENDPOINT, UPDATES)),
            "A1 batch identity differs")
    return state


def mark(paths, state, phase, **details):
    state["phase"] = phase
    state["events"].append({"phase": phase, "at": datetime.now(CHINA).isoformat(), **details})
    write_json_atomic(paths.manifest_root / "state.json", state)


def initialize(args, paths):
    base = paths.manifest_root
    require(not any(p.exists() or p.is_symlink() for p in
                    (base / "state.json", run_dir(paths), archived(paths), paths.analysis_root)),
            "A1 batch already exists. Use status or the applicable resume action.")
    formal = args.mode == "formal"
    prepared = prepare(args.mode, args.approved_head)
    state = {**HOLD, "schema": SCHEMA, "task": TASK, "mode": args.mode, "batch_id": args.batch_id,
             "experiment_date": args.date, "identity": prepared.identity, "identity_sha256": json_identity(prepared.identity),
             "epochs": ENDPOINT if formal else args.epochs, "planned_formal_updates": UPDATES if formal else 0,
             "events": []}
    mark(paths, state, "PREFLIGHTING")
    try:
        runtime = prepared.runtime(state)
        tape = runtime.audit_sampler(epochs=state["epochs"])
        if formal:
            require(runtime.steps_per_epoch == STEPS and tape == prepared.history["tape"]
                    and [list(ids) for ids in runtime.diagnostic_batch["utterance_ids"]] == prepared.history["fixed"],
                    "A1 Train/Dev tape or fixed Dev IDs differ from historic P")
        batch = next(iter(AuditRuntime.loader(runtime, "train", epoch=1)))
        pairing = first_update(runtime, batch)
        require(tape["train"]["1"][0]["dialogue_ids"] == pairing["first_batch_dialogues"],
                "A1 dry forward did not use the first approved batch")
        mechanism = runtime.diagnose()
        scratch = base / f"deployment_probe_{uuid4().hex[:12]}.pt"
        try:
            causality = deployment_probe(runtime.model, scratch, save=True)
        finally:
            scratch.unlink(missing_ok=True)
        resources = measure_resources(runtime, tape, prepared.datasets["train"]) if formal else {"status": "REMOTE_REQUIRED"}
        passed = not formal or resources["pass"]
        receipt = {**HOLD, "schema": SCHEMA, "status": "PASS" if passed else "RESOURCE_BLOCKED",
                   "scope": "CUDA_FORMAL" if formal else "SYNTHETIC_CPU", "task": TASK, "batch_id": args.batch_id,
                   "experiment_date": args.date, "identity_sha256": state["identity_sha256"],
                   "git_head": prepared.identity["git_head"], "optimizer_updates": runtime.optimizer_steps,
                   "tape_sha256": json_identity(tape), "pairing": pairing, "mechanism": mechanism,
                   "initialization": runtime.initialization, "p_initialization": runtime.initialization,
                   "causality": causality, "resources": resources}
        if not formal:
            receipt["synthetic_e0_predictions"] = CandidateRuntime.endpoint_report(runtime)
        write_json_atomic(base / "sampler_tape.json", tape)
        write_json_atomic(base / "preflight.json", receipt)
        state["preflight_sha256"] = sha256_file(base / "preflight.json")
        require(passed, "A1 does not meet the CUDA device safety margin")
        mark(paths, state, "READY")
    except Exception as exc:
        mark(paths, state, "PREFLIGHT_FAILED", **failure(exc))
        raise
    return state, prepared


def evidence(paths, state, args):
    path = paths.manifest_root / "preflight.json"
    digest = sha256_file(path)
    receipt, tape = read_json(path), read_json(paths.manifest_root / "sampler_tape.json")
    validate_hold(receipt)
    formal = args.mode == "formal"
    require((receipt["schema"], receipt["task"], receipt["batch_id"], receipt["experiment_date"],
             receipt["git_head"], receipt["identity_sha256"], receipt["status"], receipt["optimizer_updates"])
            == (SCHEMA, TASK, args.batch_id, args.date, state["identity"]["git_head"], state["identity_sha256"], "PASS", 0)
            and digest == state["preflight_sha256"] and receipt["tape_sha256"] == json_identity(tape)
            and (not formal and receipt["scope"] == "SYNTHETIC_CPU" or formal and receipt["scope"] == "CUDA_FORMAL"
                 and args.preflight_sha == digest and args.approved_head == receipt["git_head"]),
            "A1 preflight receipt, approved hash or sampler identity differs")
    return receipt, tape


def completed_result(runtime, run, state):
    path = run / "result.json"
    result = read_json(path)
    validate_hold(result)
    files = {name: run / "checkpoints" / name for name in CHECKPOINTS}
    require(read_json(run / "run_identity.json") == _epoch_identity(runtime, state["epochs"])
            and result["experiment"] == runtime.experiment and result["initialization"] == runtime.initialization
            and result["endpoint_epoch"] == state["epochs"] and result["synthetic_only"] == runtime.synthetic_only
            and (result["parameter_count"], result["deployment_parameter_count"]) == PARAMETERS
            and result["checkpoints"] == {k: sha256_file(v) for k, v in files.items()}
            and result["checkpoint_paths"] == {k: v.as_posix() for k, v in files.items()}
            and state.get("result_sha256", sha256_file(path)) == sha256_file(path), "A1 result/checkpoint identity differs")
    last, best = (load_checkpoint(files[name], torch.device("cpu")) for name in CHECKPOINTS[:2])
    for checkpoint in (last, best):
        runtime.validate_checkpoint(checkpoint)
    selected = last["selector"]["best"]["epoch"]
    require(last["epoch"] == state["epochs"] and best["epoch"] == selected == result["best_epoch"]
            and result["history"] == last["history"] and best["history"] == last["history"][:selected]
            and result["batch_pairing"] == last["batch_pairing"] and result["optimizer_steps"] == last["optimizer_steps"]
            and result["Best"]["metrics"] == last["history"][selected - 1]["dev"]
            and result["E30"]["metrics"] == last["history"][-1]["dev"]
            and weight_snapshot(best["model_state_dict"])[1] == weight_snapshot(last["best_checkpoint"]["model_state_dict"])[1],
            "A1 endpoint or selector differs from committed epoch")
    require(last["epoch_complete"] and best["epoch_complete"], "A1 endpoint transaction is incomplete")
    endpoints = {}
    for endpoint, checkpoint, file in (("Best", best, files["deploy_state_dict.pt"]),
                                       ("E30", last, run / "checkpoints" / E30_DEPLOY)):
        runtime.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        require(weight_snapshot(runtime.model.state_dict())[1] == weight_snapshot(checkpoint["model_state_dict"])[1],
                "A1 training container reload changed a checkpoint")
        endpoints[endpoint] = {**deployment_probe(runtime.model, file),
                               "file_sha256": sha256_file(file), "path": file.as_posix(),
                               "training_weight_sha256": weight_snapshot(checkpoint["model_state_dict"])[1][1]}
    require(state["e30_deploy_sha256"] == endpoints["E30"]["file_sha256"],
            "A1 E30 deployment file identity differs")
    return {**result, "deployment_identity": endpoints}


def verify_publication(paths, state):
    result = verify(archived(paths))
    fields = ("identity_sha256", "epochs", "batch_id", "experiment_date", "preflight_sha256", "result_sha256")
    require(all(result[name] == state[name] for name in fields), "A1 archive belongs to another batch or result")
    return result


def execute(args, paths, state, prepared):
    receipt, tape = evidence(paths, state, args)
    require(prepared.identity == state["identity"], "A1 source, data or environment changed since preflight")
    run, phase = run_dir(paths), state["phase"]
    if args.action in RESUMABLE:
        require(phase in RESUMABLE[args.action], f"{args.action} cannot run from A1 phase {phase}")
    else:
        require(phase == "READY" and not run.exists(), "A1 training already started")
    runtime = prepared.runtime(state)
    require(runtime.initialization == receipt["initialization"], "A1 initialization differs from preflight")
    runtime.first_update_signature = receipt["pairing"]["dropout_rng"]
    runtime.approved_tape = tape
    if args.action in RESUMABLE:
        prior = run / "checkpoints" / "last_model.pt"
        recovery = {"action": args.action, "from_phase": phase, "source": Path(__file__).relative_to(ROOT).as_posix(),
                    "script_lf_sha256": prepared.identity["files_lf_sha256"][Path(__file__).relative_to(ROOT).as_posix()],
                    "last_checkpoint_sha256": sha256_file(prior) if prior.is_file() else None}
        mark(paths, state, phase, recovery=recovery)
    if args.action != "resume-analysis":
        if args.mode == "formal":
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(runtime.device)
            budget = free + torch.cuda.memory_reserved(runtime.device)
            require(all(r["estimated_required_bytes"] <= budget for r in receipt["resources"]["training"].values()),
                    "A1 no longer meets the CUDA device safety margin")
        mark(paths, state, "TRAINING")
        try:
            result = (read_json(run / "result.json") if (run / "result.json").exists()
                      else train_arm(runtime, run, epochs=state["epochs"], resume=run.exists(),
                                     stop_after=getattr(args, "pause_after", None)))
            if result is None:
                committed = load_checkpoint(run / "checkpoints" / "last_model.pt", torch.device("cpu"))
                mark(paths, state, "TRAINING_INTERRUPTED", reason="synthetic epoch pause",
                     epoch=committed["epoch"], updates=committed["optimizer_steps"])
                return
            last_path = run / "checkpoints" / "last_model.pt"
            endpoint = load_checkpoint(last_path, torch.device("cpu"))
            runtime.validate_checkpoint(endpoint)
            runtime.model.load_state_dict(endpoint["model_state_dict"], strict=True)
            e30 = last_path.with_name(E30_DEPLOY)
            if not e30.exists():
                runtime.export_deploy(e30)
            state["e30_deploy_sha256"] = sha256_file(e30)
            state["result_sha256"] = sha256_file(run / "result.json")
            mark(paths, state, "TRAINING_COMPLETE", updates=result["optimizer_steps"])
        except Exception as exc:
            mark(paths, state, "TRAINING_INVALID" if isinstance(exc, IdentityMismatch) else "TRAINING_INTERRUPTED",
                 **failure(exc))
            raise
    mark(paths, state, "ANALYSIS")
    try:
        result = completed_result(runtime, run, state)
        archive = archived(paths)
        if not archive.exists():
            export(paths.analysis_root / f"attempt_{uuid4().hex[:12]}", archive, result=result,
                   dev=prepared.datasets["dev"], expected=prepared.entries["dev"], state=state,
                   receipt=receipt, tape=tape, history=prepared.history,
                   interrupt=getattr(args, "pause_analysis", False))
        verified = verify_publication(paths, state)
        mark(paths, state, "PUBLISHED", archive=archive.as_posix(), sha256=verified["archive_sha256"],
             training="COMPLETE", analysis_export="COMPLETE", analysis_bundle="PASS", plot_ready="YES")
    except Exception as exc:
        mark(paths, state, "ANALYSIS_INTERRUPTED", **failure(exc))
        raise


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    commands.add_parser("source-manifest").add_argument("--approved-head")
    check = commands.add_parser("history-check")
    for name in ("paired", "seed100", "fusion"):
        check.add_argument(f"--{name}", type=Path, default=DEFAULT_INPUTS[name])
    verifier = commands.add_parser("verify")
    verifier.add_argument("archive", type=Path)
    verifier.add_argument("--redraw-dir", type=Path)
    for action in ("smoke", "preflight", "run", "status", "resume-training", "resume-analysis", "collect"):
        command = commands.add_parser(action)
        command.add_argument("--date", required=True)
        command.add_argument("--batch-id", required=True)
        command.set_defaults(mode="synthetic" if action == "smoke" else "formal", approved_head=None)
        if action not in ("smoke", "preflight"):
            command.add_argument("--mode", choices=("synthetic", "formal"))
        if action in ("preflight", "run", *RESUMABLE):
            command.add_argument("--approved-head")
        if action in ("run", *RESUMABLE):
            command.add_argument("--preflight-sha")
        if action == "smoke":
            command.add_argument("--epochs", type=int, default=2, choices=(1, 2, 3))
            command.add_argument("--pause-after", type=int)
        if action in ("smoke", "resume-training"):
            command.add_argument("--pause-analysis", action="store_true")
    args = parser.parse_args(argv)
    if getattr(args, "pause_after", None) is not None and not 1 <= args.pause_after < args.epochs:
        parser.error("--pause-after must be positive and below --epochs")
    if getattr(args, "pause_analysis", False) and args.mode != "synthetic":
        parser.error("--pause-analysis is available for synthetic runs only")
    return args


def main(argv=None):
    args = parse(argv)
    if args.action == "plan":
        info = {**HOLD, **recipe(), "base_head": BASE, "local_scope": "SYNTHETIC_CPU", "historical_new_updates": 0}
    elif args.action == "source-manifest":
        info = source_identity(args.approved_head, formal=args.approved_head is not None)
    elif args.action == "history-check":
        info, _, _ = history_check({k: ROOT / getattr(args, k) for k in ("paired", "seed100", "fusion")})
    elif args.action == "verify":
        info = verify(args.archive, redraw=args.redraw_dir)
    else:
        paths = locate(args)
        if args.action in ("status", "collect"):
            info = state_at(paths, args)
            if args.action == "collect":
                require(info["phase"] == "PUBLISHED", "A1 archive has not been published")
                verified = verify_publication(paths, info)
                require(verified["archive_sha256"] == info["events"][-1]["sha256"], "published A1 archive hash differs")
                info = {**verified, "archive": str(archived(paths)), "publication": info["events"][-1]}
        else:
            info = run_action(args, paths)
    print(json.dumps(info, indent=2))
    return 0


def run_action(args, paths):
    formal = args.mode == "formal"
    if formal:
        require(sys.platform == "linux" and args.approved_head == git("rev-parse", "HEAD") and args.approved_head != BASE,
                "formal A1 execution requires the approved Ubuntu HEAD")
    else:
        torch.set_num_threads(1)
    base = paths.manifest_root
    if args.action in ("smoke", "preflight"):
        base.mkdir(parents=True, exist_ok=True)
    with batch_lock(base / "owner.lock"):
        if formal:
            device_lock = ROOT / LOCAL / "device.lock"
            require(device_lock == device_lock.resolve(), "redirected A1 device lock")
            device_lock.parent.mkdir(parents=True, exist_ok=True)
            with batch_lock(device_lock):
                return owned_action(args, paths)
        return owned_action(args, paths)


def owned_action(args, paths):
    if args.action in ("preflight", "smoke"):
        try:
            state, prepared = initialize(args, paths)
        except Exception as exc:
            write_json_atomic(paths.manifest_root / f"failed_attempt_{uuid4().hex[:12]}.json",
                              {**HOLD, "task": TASK, "batch_id": args.batch_id, "optimizer_updates": 0, **failure(exc)})
            raise
        if args.action == "preflight":
            return {"phase": state["phase"], "preflight_sha256": state["preflight_sha256"]}
    else:
        state = state_at(paths, args)
        evidence(paths, state, args)
        prepared = prepare(args.mode, args.approved_head)
    execute(args, paths, state, prepared)
    return {"phase": state["phase"], "batch_id": state["batch_id"], "experiment_date": state["experiment_date"]}


if __name__ == "__main__":
    raise SystemExit(main())
