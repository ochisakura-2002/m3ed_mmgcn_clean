"""CIE plan, guarded preflight, one-arm training, recovery and collection."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback
from uuid import uuid4

import torch
import yaml

from models.experimental.multidag_cl_design005_cie import ARM
from scripts.analysis.models.multidag_cl.design005_cie_analysis import export, verify
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, PROJECTION_MANIFEST, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.spec import ENDPOINT, ROOT, SEED, STEPS, TRAINING, load_recipe
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import CONFIG as PAIRED_RECIPE
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import FUSION_GROUP, SEED100_ARCHIVE
from scripts.runtime.multidag_cl_design003_p2.history import (
    DESIGN_SHA, FUSION_SHA, PAIRED_BATCH, PAIRED_SHA, certify_f0_seed100, certify_original, optional_asset,
    read_paired, require,
)
from scripts.runtime.multidag_cl_design005_cie.preflight import active_causality, measure_resources, pair_first_update
from scripts.runtime.multidag_cl_design005_cie.runtime import PairingMismatch, Runtime
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity, train_arm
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
from scripts.workflows.benchmarks.run_pil_screen import PROJECTION_SHA
from utils.output_paths import resolve_output_paths


TASK = "MERC_DESIGN_005_CIE_IMPLEMENTATION_001"
SCHEMA = "merc_design005_cie_batch_v1"
BASE = "bc8eaf7e4a78a888934bd916f78f282cb6325135"
GROUP = "merc_design005_cie"
CONFIG = "configs/multidag_cl/design005_cie/seed100.yaml"
P_CONFIG = "configs/multidag_cl/deep_integrated_003/seed100.yaml"
SOURCES = {CONFIG, "models/experimental/multidag_cl_design005_cie.py",
           "scripts/runtime/multidag_cl_design005_cie/runtime.py",
           "scripts/runtime/multidag_cl_design005_cie/preflight.py",
           "scripts/analysis/models/multidag_cl/design005_cie_analysis.py",
           "scripts/workflows/benchmarks/run_merc_design005_cie.py"}
SCOPE = ("configs/multidag_cl/design005_cie",
         "scripts/runtime/multidag_cl_design005_cie", *sorted(SOURCES))
UPDATES = ENDPOINT * STEPS
CHINA = timezone(timedelta(hours=8))
DEFAULT_INPUTS = {
    "paired": f"outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/{PAIRED_BATCH}.tar.gz",
    "seed100": SEED100_ARCHIVE,
    "fusion": "tmp/merc_history/fusion_20261123.tar.gz",
    "projection": "../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1",
}
P_DIGESTS = {"all_sha256": "7c2bb07cebcc4e4425fabb83ad3921f8f863f1b75350cb2b218b66dec5a25c59",
             "graph_sha256": "92583ddc0a094d7b53b36d1a1a10ad57aad19602494962e0dfc8043d8fa2f981",
             "shared_sha256": "bdb9de5b77bef95ed0b564c39f473f1f69e8a4dd7516c0cc21723947dca8f4bc"}
P_TAPE = "06ae2513a530d48bd94f5bd55bf17a1ebfaa979bac604bb5fec0b8be6b9039d8"


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT).decode("utf-8").strip()


def recipe():
    expected = {"schema": "merc_design005_cie_recipe_v1", "task": TASK, "protocol": PROTOCOL,
                "source_recipe": P_CONFIG, "arm": ARM, "cie_enabled": True, "seed": SEED, "epochs": ENDPOINT,
                "steps_per_epoch": STEPS, "total_updates": UPDATES, "output_group": GROUP, "test": "HOLD"}
    config = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(canonical(config) == canonical(expected), "changed CIE scientific recipe or budget")
    return {**config, "training": load_recipe()["training"], "dropout": .4}


def source_identity(approved_head=None, *, formal=False):
    fixed = (CONFIG, P_CONFIG, PAIRED_RECIPE, Path(F0_CONFIG), Path(CONFIG_DIR) / "fold_identities.json",
             Path("scripts/dev/check_workstream.py"))
    actual = source_hashes(ROOT, (Path(__file__).resolve(), *(ROOT / name for name in fixed)))
    inventory = {name: sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                 for name in actual if not name.startswith("tests/")}
    head = git("rev-parse", "HEAD")
    candidates = set(git("ls-files", "--cached", "--others", "--exclude-standard", "--", *SCOPE).splitlines())
    require(candidates == SOURCES and SOURCES <= set(inventory), "CIE candidate source closure differs")
    frozen = sorted(set(inventory) - SOURCES)
    require(set(git("ls-tree", "-r", "--name-only", BASE, "--", *frozen).splitlines()) == set(frozen)
            and not git("diff", "--name-only", BASE, "--", *frozen), "frozen CIE dependency differs from task base")
    if formal:
        require(sys.platform == "linux" and approved_head == head and head != BASE,
                "formal CIE requires the full approved Ubuntu HEAD")
        subprocess.run([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"], cwd=ROOT, check=True)
        subprocess.run(["git", "merge-base", "--is-ancestor", BASE, head], cwd=ROOT, check=True)
        require(not git("diff", "--name-only", "HEAD", "--", *sorted(inventory))
                and set(git("ls-files", "--", *sorted(inventory)).splitlines()) == set(inventory)
                and not git("diff", "--cached", "--name-only"), "CIE source closure or index differs from approved HEAD")
    else:
        subprocess.run(["git", "merge-base", "--is-ancestor", BASE, head], cwd=ROOT, check=True)
        require(not git("diff", "--cached", "--name-only"), "local CIE requires an empty index")
    return {"git_head": head, "files_lf_sha256": inventory}


def history_check(paths, *, required=False):
    assets = {key: optional_asset(paths[key], digest)
              for key, digest in (("paired", PAIRED_SHA), ("seed100", DESIGN_SHA), ("fusion", FUSION_SHA))}
    unavailable = [key for key in ("paired", "seed100") if assets[key]["status"] == "ASSET_UNAVAILABLE"]
    if unavailable:
        if required:
            raise FileNotFoundError("missing certified P archives: " + ", ".join(unavailable))
        return {"status": "REMOTE_REQUIRED", "assets": assets}, None, None
    paired = read_paired(paths["paired"])
    original = certify_original(paths["seed100"], paired)
    require(all(paired["p"]["initialization"][key] == digest for key, digest in P_DIGESTS.items())
            and paired["receipt"]["sampler_sha256"] == P_TAPE and len(paired["rng_chain"]) == UPDATES,
            "historic seed100 P initialization, sampler or RNG budget differs")
    assets["paired"].update(status="CERTIFIED_P", receipt=paired["receipt"])
    assets["seed100"].update(status="CERTIFIED_P_PREFLIGHT")
    if assets["fusion"]["status"] == "BYTE_IDENTITY_PASS":
        fusion = certify_f0_seed100(paths["fusion"], original, runs_root=ROOT / FUSION_GROUP / "runs")
        require(fusion["status"] == "CERTIFIED" and fusion["best_sha256"] == paired["receipt"]["f0_best_sha256"],
                "seed100 F0 bridge differs")
        assets["fusion"].update({key: fusion[key] for key in ("status", "head", "best_sha256", "reason")})
    else:
        assets["fusion"].update(status="REFERENCE_LIMITED",
            reason="Fusion archive missing. F0 endpoint evidence is limited to the certified P archive bridge.")
    return {"status": "P_CERTIFIED", "assets": assets}, paired, original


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


def prepare(mode, *, approved_head=None, inputs=None):
    formal = mode == "formal"
    identity = {**HOLD, **source_identity(approved_head, formal=formal), "task": TASK, "mode": mode, "recipe": recipe()}
    if not formal:
        datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
        entries = population(datasets)
        identity.update(data_identity={"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)},
                        environment={"python": sys.version, "torch": str(torch.__version__), "threads": torch.get_num_threads()},
                        history={"status": "REMOTE_REQUIRED", "fixture": "SyntheticDialogues Train/Dev"})
        return Prepared(identity, datasets, entries)
    inputs = {name: Path(path) for name, path in inputs.items()}
    receipt, paired, original = history_check(inputs, required=True)
    environment = formal_environment(original)
    require(read_json(inputs["projection"] / PROJECTION_MANIFEST)["sha256"] == PROJECTION_SHA,
            "CIE Train/Dev projection hashes differ")
    frozen, _ = read_frozen(ROOT)
    history_input = {"data_identity": original["data_identity"], "batch_pairing": paired["pairing"]}
    datasets, entries, projection, summary = load_inputs(inputs["projection"], frozen, history_input, original["f0_bridge"])
    require(list(entries["dev"]) == paired["dev"] and projection == paired["projection"],
            "CIE Train/Dev projection differs from historical P")
    identity.update(data_identity=original["data_identity"], projection=projection, population=summary,
                    environment=environment, history=receipt, inputs={k: str(v) for k, v in inputs.items()},
                    projection_provenance_sha256=sha256_file(inputs["projection"] / PROJECTION_MANIFEST))
    return Prepared(json.loads(canonical(identity)), datasets, entries, paired)


def locate(args):
    synthetic = args.mode == "synthetic"
    paths = resolve_output_paths(output_base=ROOT / ("tmp/design005_cie" if synthetic else "outputs"),
        experiment_date=args.date, experiment_group=GROUP + ("_cpu" if synthetic else ""), batch_id=args.batch_id)
    for path in (paths.manifest_root, paths.runs_root, paths.analysis_root, paths.launcher_log_root):
        require(path.resolve() == path, f"redirected CIE output: {path}")
    return paths


def run_dir(paths):
    path = paths.runs_root / ("cie_s100_" + paths.manifest_root.name)
    require(path.resolve() == path, "redirected CIE run directory")
    return path


def archived(paths):
    path = paths.analysis_root.with_name(paths.analysis_root.name + ".tar.gz")
    require(not path.is_symlink(), "redirected CIE archive")
    return path


def state_at(paths, args):
    state = read_json(paths.manifest_root / "state.json")
    validate_hold(state)
    require((state["schema"], state["task"], state["mode"], state["experiment_date"], state["batch_id"])
            == (SCHEMA, TASK, args.mode, args.date, args.batch_id)
            and state["identity_sha256"] == json_identity(state["identity"])
            and (args.mode != "formal" or (state["epochs"], state["planned_formal_updates"]) == (ENDPOINT, UPDATES)),
            "CIE batch identity differs")
    return state


def save_state(paths, state, phase, **details):
    state["phase"] = phase
    state["events"].append({"phase": phase, "at": datetime.now(CHINA).isoformat(), **details})
    write_json_atomic(paths.manifest_root / "state.json", state)


def failure(exc):
    if isinstance(exc, FileNotFoundError):
        kind = "ASSET_UNAVAILABLE"
    elif isinstance(exc, (tarfile.TarError, UnicodeError, json.JSONDecodeError)):
        kind = "UNSUPPORTED_SCHEMA"
    elif isinstance(exc, torch.cuda.OutOfMemoryError) or "device safety margin" in str(exc):
        kind = "RESOURCE_BLOCKED"
    elif isinstance(exc, (ValueError, AssertionError, subprocess.CalledProcessError)):
        kind = "IDENTITY_MISMATCH"
    else:
        kind = "ENGINEERING_ERROR"
    return {"failure_kind": kind, "error": str(exc), "trace": traceback.format_exc()}


def initialize(args, paths):
    formal = args.mode == "formal"
    base = paths.manifest_root
    require(not any(p.exists() or p.is_symlink() for p in
                    (base / "state.json", run_dir(paths), archived(paths), paths.analysis_root)),
            "CIE batch already exists. Use status or the appropriate resume action.")
    inputs = {key: str((ROOT / getattr(args, key)).resolve()) for key in DEFAULT_INPUTS} if formal else None
    prepared = prepare(args.mode, approved_head=args.approved_head, inputs=inputs)
    state = {**HOLD, "schema": SCHEMA, "task": TASK, "mode": args.mode, "batch_id": args.batch_id,
             "experiment_date": args.date, "identity": prepared.identity, "identity_sha256": json_identity(prepared.identity),
             "epochs": ENDPOINT if formal else args.epochs, "planned_formal_updates": UPDATES if formal else 0,
             "events": []}
    save_state(paths, state, "PREFLIGHTING")
    try:
        runtime = prepared.runtime(state)
        tape = runtime.audit_sampler(epochs=state["epochs"])
        if formal:
            require(runtime.steps_per_epoch == STEPS and runtime.reference_initialization == prepared.history["p"]["initialization"]
                    and tape == prepared.history["tape"]
                    and [list(ids) for ids in runtime.diagnostic_batch["utterance_ids"]] == prepared.history["fixed"],
                    "current P initialization, Train/Dev tape or fixed Dev IDs differ from historical P")
        batch = next(iter(AuditRuntime.loader(runtime, "train", epoch=1)))
        pairing = pair_first_update(runtime, batch)
        causality = active_causality(runtime)
        resources = measure_resources(runtime, tape, prepared.datasets["train"]) if formal else {"status": "REMOTE_REQUIRED"}
        passed = not formal or resources["pass"]
        receipt = {**HOLD, "schema": SCHEMA, "status": "PASS" if passed else "RESOURCE_BLOCKED",
                   "scope": "CUDA_FORMAL" if formal else "SYNTHETIC_CPU", "task": TASK, "batch_id": state["batch_id"],
                   "experiment_date": state["experiment_date"],
                   "identity_sha256": state["identity_sha256"], "git_head": prepared.identity["git_head"],
                   "optimizer_updates": 0, "tape_sha256": json_identity(tape), "pairing": pairing,
                   "initialization": runtime.initialization, "p_initialization": runtime.reference_initialization,
                   "causality": causality, "resources": resources}
        write_json_atomic(base / "sampler_tape.json", tape)
        write_json_atomic(base / "preflight.json", receipt)
        state["preflight_sha256"] = sha256_file(base / "preflight.json")
        require(passed, "CIE does not meet the CUDA device safety margin")
        save_state(paths, state, "READY")
    except Exception as exc:
        save_state(paths, state, "PREFLIGHT_FAILED", **failure(exc))
        raise
    return state, prepared


def evidence(paths, state, args):
    path = paths.manifest_root / "preflight.json"
    digest = sha256_file(path)
    receipt, tape = read_json(path), read_json(paths.manifest_root / "sampler_tape.json")
    validate_hold(receipt)
    require(receipt["schema"] == SCHEMA and receipt["task"] == TASK and receipt["batch_id"] == args.batch_id
            and receipt["experiment_date"] == args.date and receipt["git_head"] == state["identity"]["git_head"]
            and receipt["status"] == "PASS" and receipt["optimizer_updates"] == 0
            and digest == state["preflight_sha256"] and receipt["identity_sha256"] == state["identity_sha256"]
            and receipt["tape_sha256"] == json_identity(tape)
            and ((args.mode == "synthetic" and receipt["scope"] == "SYNTHETIC_CPU")
               or (args.mode == "formal" and receipt["scope"] == "CUDA_FORMAL"
                   and args.preflight_sha == digest and args.approved_head == receipt["git_head"])),
            "CIE preflight receipt, approved hash or sampler identity differs")
    return receipt, tape


def completed_result(runtime, paths, state):
    run = run_dir(paths)
    path = run / "result.json"
    result = read_json(path)
    validate_hold(result)
    expected_names = {"last_model.pt", "best_model.pt", "deploy_state_dict.pt"}
    require(read_json(run / "run_identity.json") == _epoch_identity(runtime, state["epochs"])
            and result["experiment"] == runtime.experiment and result["initialization"] == runtime.initialization
            and result["endpoint_epoch"] == state["epochs"] and result["synthetic_only"] == runtime.synthetic_only
            and result["parameter_count"] == runtime.parameter_count
            and result["deployment_parameter_count"] == runtime.deployment_parameter_count
            and set(result["checkpoints"]) == expected_names
            and all(sha256_file(run / "checkpoints" / name) == digest for name, digest in result["checkpoints"].items())
            and state.get("result_sha256", sha256_file(path)) == sha256_file(path), "CIE result/checkpoint identity differs")
    checkpoint = load_checkpoint(run / "checkpoints/last_model.pt", torch.device("cpu"))
    runtime.validate_checkpoint(checkpoint)
    require(checkpoint["epoch"] == state["epochs"] and result["history"] == checkpoint["history"]
            and result["batch_pairing"] == checkpoint["batch_pairing"]
            and result["optimizer_steps"] == checkpoint["optimizer_steps"]
            and result["best_epoch"] == checkpoint["selector"]["best"]["epoch"]
            and result["Best"]["metrics"] == checkpoint["history"][result["best_epoch"] - 1]["dev"]
            and result["E30"]["metrics"] == checkpoint["history"][-1]["dev"], "CIE result differs from committed epoch")
    best = load_checkpoint(run / "checkpoints/best_model.pt", torch.device("cpu"))
    runtime.validate_checkpoint(best)
    require(best["epoch"] == result["best_epoch"] and best["history"] == checkpoint["history"][:best["epoch"]]
            and _state_identity(best["model_state_dict"]) == _state_identity(checkpoint["best_checkpoint"]["model_state_dict"]),
            "CIE selected checkpoint differs from committed Best")
    deployment = load_checkpoint(run / "checkpoints/deploy_state_dict.pt", torch.device("cpu"))
    expected = {name: value for name, value in best["model_state_dict"].items()
                if not name.startswith("auxiliary_heads.")}
    expected["_extra_state"] = {**expected["_extra_state"], "schema": "design005_cie_deploy_v1", "auxiliary_weights": {}}
    require(_state_identity(deployment) == _state_identity(expected), "CIE deployment differs from committed Best")
    return result


def execute(args, paths, state, prepared):
    receipt, tape = evidence(paths, state, args)
    require(prepared.identity == state["identity"], "CIE source, data or environment changed since preflight")
    phase = state["phase"]
    if args.action in ("smoke", "run"):
        require(phase == "READY" and not run_dir(paths).exists(), "CIE training already started")
    elif args.action == "resume-training":
        require(phase in ("TRAINING", "TRAINING_INTERRUPTED"), "no interrupted CIE training to resume")
    elif args.action == "resume-analysis":
        require(phase in ("TRAINING_COMPLETE", "ANALYSIS", "ANALYSIS_INTERRUPTED"),
                "CIE analysis recovery requires completed training and an unpublished result")
    runtime = prepared.runtime(state)
    require(runtime.initialization == receipt["initialization"], "CIE initialization differs from preflight")
    runtime.first_update_signature = receipt["pairing"]["dropout_rng"]
    run = run_dir(paths)
    if args.action != "resume-analysis":
        if args.mode == "formal":
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(runtime.device)
            budget = free + torch.cuda.memory_reserved(runtime.device)
            require(all(row["estimated_required_bytes"] <= budget for row in receipt["resources"]["training"].values()),
                    "CIE no longer meets the CUDA device safety margin")
        save_state(paths, state, "TRAINING")
        try:
            # A process can exit after result publication and before the state transition.
            if (run / "result.json").exists():
                result = completed_result(runtime, paths, state)
            else:
                result = train_arm(runtime, run, epochs=state["epochs"], resume=run.exists(),
                                   stop_after=getattr(args, "pause_after", None))
            if result is None:
                save_state(paths, state, "TRAINING_INTERRUPTED", reason="synthetic epoch pause")
                return
            state["result_sha256"] = sha256_file(run / "result.json")
            save_state(paths, state, "TRAINING_COMPLETE", updates=result["optimizer_steps"])
        except Exception as exc:
            save_state(paths, state, "TRAINING_INVALID" if isinstance(exc, PairingMismatch)
                       else "TRAINING_INTERRUPTED", **failure(exc))
            raise
    save_state(paths, state, "ANALYSIS")
    try:
        result = completed_result(runtime, paths, state)
        archive = archived(paths)
        if getattr(args, "pause_analysis", False):
            raise RuntimeError("synthetic analysis interruption")
        if not archive.exists():
            export(paths.analysis_root / ("attempt_" + uuid4().hex[:12]), archive, result=result,
                   dev=prepared.datasets["dev"], expected=prepared.entries["dev"], state=state,
                   receipt=receipt, tape=tape, history=prepared.history)
        verified = verify(archive)
        require(verified["identity_sha256"] == state["identity_sha256"] and verified["epochs"] == state["epochs"],
                "published CIE archive belongs to another runtime identity")
        save_state(paths, state, "PUBLISHED", archive=archive.as_posix(), sha256=verified["archive_sha256"])
    except Exception as exc:
        save_state(paths, state, "ANALYSIS_INTERRUPTED", **failure(exc))
        raise


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    source = commands.add_parser("source-manifest")
    source.add_argument("--approved-head")
    check = commands.add_parser("history-check")
    for key in ("paired", "seed100", "fusion"):
        check.add_argument("--" + key, default=DEFAULT_INPUTS[key], type=Path)
    verifier = commands.add_parser("verify")
    verifier.add_argument("archive", type=Path)
    verifier.add_argument("--redraw-dir", type=Path)
    for name in ("smoke", "preflight", "run", "status", "resume-training", "resume-analysis", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--date", required=True)
        command.add_argument("--batch-id", required=True)
        if name not in ("smoke", "preflight"):
            command.add_argument("--mode", choices=("synthetic", "formal"), default="formal")
        if name in ("preflight", "run", "resume-training", "resume-analysis"):
            command.add_argument("--approved-head")
        if name in ("run", "resume-training", "resume-analysis"):
            command.add_argument("--preflight-sha")
        if name == "smoke":
            command.add_argument("--epochs", type=int, default=2, choices=(1, 2, 3))
            command.add_argument("--pause-after", type=int)
        if name in ("smoke", "resume-training"):
            command.add_argument("--pause-analysis", action="store_true")
        if name == "preflight":
            for key, default in DEFAULT_INPUTS.items():
                command.add_argument("--" + key, default=default, type=Path)
    args = parser.parse_args(argv)
    if args.action in ("smoke", "preflight"):
        args.mode = "synthetic" if args.action == "smoke" else "formal"
        if args.action == "smoke":
            args.approved_head = None
    if getattr(args, "pause_after", None) is not None and not 1 <= args.pause_after < args.epochs:
        parser.error("--pause-after must be positive and below --epochs")
    if getattr(args, "pause_analysis", False) and args.mode != "synthetic":
        parser.error("--pause-analysis is available for synthetic runs only")
    return args


def main(argv=None):
    args = parse(argv)
    if args.action == "plan":
        print(json.dumps({**HOLD, **recipe(), "base_head": BASE, "historical_new_updates": 0,
                          "local_scope": "SYNTHETIC_CPU"}, indent=2))
        return 0
    if args.action == "source-manifest":
        print(json.dumps(source_identity(args.approved_head, formal=args.approved_head is not None), indent=2))
        return 0
    if args.action == "history-check":
        paths = {k: ROOT / getattr(args, k) for k in ("paired", "seed100", "fusion")}
        result, _, _ = history_check(paths)
        print(json.dumps(result, indent=2))
        return 0
    if args.action == "verify":
        print(json.dumps(verify(args.archive, redraw=args.redraw_dir), indent=2))
        return 0
    paths = locate(args)
    base = paths.manifest_root
    if args.action == "status":
        print(json.dumps(state_at(paths, args), indent=2))
        return 0
    if args.action == "collect":
        state = state_at(paths, args)
        require(state["phase"] == "PUBLISHED", "CIE archive has not been published")
        result = verify(archived(paths))
        require(result["archive_sha256"] == state["events"][-1]["sha256"], "published CIE archive hash differs")
        print(json.dumps({**result, "archive": str(archived(paths))}, indent=2))
        return 0
    if args.mode == "formal":
        require(sys.platform == "linux" and args.approved_head == git("rev-parse", "HEAD") and args.approved_head != BASE,
                "formal CIE execution requires the approved Ubuntu HEAD")
    else:
        torch.set_num_threads(1)
    if args.action in ("smoke", "preflight"):
        base.mkdir(parents=True, exist_ok=True)
    with ExitStack() as ownership:
        ownership.enter_context(batch_lock(base / "owner.lock"))
        if args.mode == "formal":
            device_lock = ROOT / "tmp/design005_cie/device.lock"
            require(device_lock.resolve() == device_lock, "redirected CIE device lock")
            device_lock.parent.mkdir(parents=True, exist_ok=True)
            ownership.enter_context(batch_lock(device_lock))
        if args.action in ("preflight", "smoke"):
            try:
                state, prepared = initialize(args, paths)
            except Exception as exc:
                write_json_atomic(base / ("failed_attempt_" + uuid4().hex[:12] + ".json"),
                    {**HOLD, "task": TASK, "batch_id": args.batch_id, "optimizer_updates": 0, **failure(exc)})
                raise
            if args.action == "preflight":
                print(state["preflight_sha256"])
                return 0
        else:
            state = state_at(paths, args)
            evidence(paths, state, args)
            prepared = prepare(args.mode, approved_head=args.approved_head, inputs=state["identity"].get("inputs"))
        execute(args, paths, state, prepared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
