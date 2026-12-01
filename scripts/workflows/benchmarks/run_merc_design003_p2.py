"""Versioned P2 R2 A1 campaign, CPU smoke, and deferred formal entry points."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4

import torch
import yaml

from models.experimental.multidag_cl_p2 import ARMS
from models.multidag_cl.deep_integrated_003.model import ADDITIVE, PRODUCT
from scripts.analysis.models.multidag_cl.design003_p2_analysis import export, verify
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import certify_e1
from scripts.runtime.multidag_cl_deep_integrated_003.spec import ENDPOINT, ROOT, SEED, STEPS, TRAINING, load_recipe
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import FUSION_GROUP, SEED100_ARCHIVE
from scripts.runtime.multidag_cl_design003_p2.history import (
    DESIGN_SHA, E1_SHA256, FUSION_SHA, PAIRED_BATCH, certify_f0_seed100, certify_original,
    optional_asset, read_paired, require,
)
from scripts.runtime.multidag_cl_design003_p2.preflight import e0_ratio, model_gates, profile_deployment, profile_train, regression
from scripts.runtime.multidag_cl_design003_p2.runtime import Runtime
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, load_inputs
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_frozen, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import population
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from utils.output_paths import resolve_output_paths

TASK = "MERC_DESIGN_003_P2_IMPLEMENTATION_001"
SCHEMA = "merc_design003_p2_batch_r2_v1"
BASE = "6d299065617a750e1b8042dcf61c0e6622989559"
GROUP = "merc_design003_p2_a1"
CONFIG = Path("configs/multidag_cl/design003_p2/a1.yaml")
P_CONFIG = Path("configs/multidag_cl/deep_integrated_003/seed100.yaml")
SOURCES = {
    CONFIG.as_posix(), "models/experimental/multidag_cl_p2.py",
    "scripts/runtime/multidag_cl_design003_p2/runtime.py",
    "scripts/runtime/multidag_cl_design003_p2/history.py",
    "scripts/runtime/multidag_cl_design003_p2/preflight.py",
    "scripts/analysis/models/multidag_cl/design003_p2_analysis.py",
    "scripts/workflows/benchmarks/run_merc_design003_p2.py",
}
SOURCE_SCOPE = ("configs/multidag_cl/design003_p2", "scripts/runtime/multidag_cl_design003_p2", *sorted(SOURCES))
UPDATES = len(ARMS) * ENDPOINT * STEPS
CHINA = timezone(timedelta(hours=8))
DEFAULT_INPUTS = {
    "paired": f"outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/{PAIRED_BATCH}.tar.gz",
    "seed100": SEED100_ARCHIVE,
    "fusion": "tmp/merc_history/fusion_20261123.tar.gz",
    "e1": "outputs/20261130/merc_e1_integrated_method_001/analysis/batches/e1_seed100_20261130_01.tar.gz",
    "projection": "../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1",
}


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT).decode().strip()


def recipe():
    expected = {"schema": "merc_design003_p2_a1_r2", "task": TASK, "protocol": PROTOCOL,
                "source_recipe": P_CONFIG.as_posix(), "arms": {arm: list(v) for arm, v in ARMS.items()},
                "seed": SEED, "epochs": ENDPOINT, "steps_per_epoch": STEPS, "total_updates": UPDATES,
                "output_group": GROUP, "test": "HOLD"}
    config = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(config == expected and list(config["arms"]) == list(ARMS), "changed A1 scientific grid or budget")
    load_recipe()
    return {**config, "training": TRAINING}


def source_identity(approved_head=None, *, formal=False):
    fixed = (CONFIG, P_CONFIG, Path(F0_CONFIG), Path(CONFIG_DIR) / "fold_identities.json",
             Path("scripts/dev/check_workstream.py"))
    inventory = source_hashes(ROOT, (Path(__file__).resolve(), *(ROOT / f for f in fixed)))
    head = git("rev-parse", "HEAD")
    candidate = set(git("ls-files", "--cached", "--others", "--exclude-standard", "--", *SOURCE_SCOPE).splitlines())
    require(candidate == SOURCES and SOURCES <= set(inventory), "unregistered or missing P2 candidate source")
    frozen = sorted(set(inventory) - SOURCES)
    require(set(git("ls-tree", "-r", "--name-only", BASE, "--", *frozen).splitlines()) == set(frozen)
            and not git("diff", "--name-only", BASE, "--", *frozen), "frozen imported source differs from the task base")
    if formal:
        require(sys.platform == "linux" and approved_head == head and head != BASE,
                "formal entry requires the approved Ubuntu candidate HEAD")
        subprocess.run([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"], cwd=ROOT, check=True)
        subprocess.run(["git", "merge-base", "--is-ancestor", BASE, head], cwd=ROOT, check=True)
        require(not git("diff", "--name-only", "HEAD", "--", *inventory)
                and set(git("ls-files", "--", *inventory).splitlines()) == set(inventory),
                "candidate dependency closure differs from approved HEAD")
    return {"git_head": head, "files_sha256": inventory}


@dataclass
class Prepared:
    identity: dict
    datasets: dict
    entries: dict
    history: dict = None

    def runtime(self, arm, state):
        experiment = {**HOLD, "task": TASK, "arm": arm, "seed": SEED, "mode": state["mode"],
                      "batch_id": state["batch_id"], "experiment_date": state["experiment_date"],
                      "prepared_identity_sha256": state["identity_sha256"]}
        return Runtime(arm, self.datasets, experiment=experiment, data_identity=self.identity["data_identity"],
                       git_head=self.identity["git_head"], synthetic=state["mode"] == "synthetic",
                       historical_pairing=self.history["pairing"] if self.history else None,
                       rng_chain=self.history["rng_chain"] if self.history else None)


def prepare(mode, *, approved_head=None, inputs=None):
    formal = mode == "formal"
    identity = {**HOLD, **source_identity(approved_head, formal=formal), "task": TASK, "mode": mode, "recipe": recipe()}
    if not formal:
        datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
        entries = population(datasets)
        identity["data_identity"] = {"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)}
        identity["environment"] = {"python": sys.version, "torch": str(torch.__version__), "threads": torch.get_num_threads()}
        return Prepared(identity, datasets, entries)
    paths = {k: Path(v) for k, v in inputs.items()}
    history = read_paired(paths["paired"])
    original = certify_original(paths["seed100"], history)
    environment = formal_environment(original)
    fusion = certify_f0_seed100(paths["fusion"], original, runs_root=ROOT / FUSION_GROUP / "runs")
    require(fusion["status"] == "CERTIFIED" and fusion["best_sha256"] == history["receipt"]["f0_best_sha256"],
            "historical F0 certification failed")
    frozen, _ = read_frozen(ROOT)
    historical_input = {"data_identity": original["data_identity"], "batch_pairing": history["pairing"]}
    datasets, entries, projection, summary = load_inputs(paths["projection"], frozen, historical_input,
                                                        original["f0_bridge"])
    require(list(entries["dev"]) == history["dev"] and projection == history["projection"],
            "formal projection differs from historical paired Train/Dev")
    e1 = optional_asset(paths["e1"], E1_SHA256)
    if e1["status"] == "BYTE_IDENTITY_PASS":
        e1, b0 = certify_e1(paths["e1"], expected_dev=entries["dev"])
        history["b0_trajectory"] = b0["trajectory"]
    identity.update(data_identity=original["data_identity"], projection=projection, population=summary,
                    environment=environment, history=history["receipt"], f0_receipt={
                        key: fusion[key] for key in ("status", "head", "best_sha256", "reason")},
                    b0_receipt=e1, inputs=inputs)
    return Prepared(json.loads(canonical(identity)), datasets, entries, history)


def locate(args):
    synthetic = args.mode == "synthetic"
    paths = resolve_output_paths(output_base=ROOT / ("tmp/design003_p2" if synthetic else "outputs"),
        experiment_date=args.date, experiment_group=GROUP + ("_cpu" if synthetic else ""), batch_id=args.batch_id)
    for path in (paths.runs_root, paths.manifest_root, paths.analysis_root, paths.launcher_log_root):
        require(path.resolve() == path, f"refusing redirected work path: {path}")
    return paths


def run_dir(paths, arm):
    path = paths.runs_root / (arm.lower().replace("-", "_") + "_s100_" + paths.manifest_root.name)
    require(path.resolve() == path, "redirected run directory")
    return path


def state_at(paths, args):
    state = read_json(paths.manifest_root / "state.json")
    validate_hold(state)
    require((state["schema"], state["task"], state["mode"], state["batch_id"], state["experiment_date"])
            == (SCHEMA, TASK, args.mode, args.batch_id, args.date)
            and state["identity_sha256"] == json_identity(state["identity"])
            and set(state["arms"]) == set(ARMS)
            and (args.mode != "formal" or state["epochs"] == ENDPOINT and state["planned_formal_updates"] == UPDATES),
            "A1 batch state identity differs")
    return state


def save_state(paths, state, phase, **details):
    state["phase"] = phase
    state["events"].append({"phase": phase, "at": datetime.now(CHINA).isoformat(), **details})
    write_json_atomic(paths.manifest_root / "state.json", state)


def inspect(prepared, state, *, formal):
    tapes, gates, resources, e0 = {}, {}, {}, {}
    common_parameters, initial = None, None
    for arm in ARMS:
        runtime = prepared.runtime(arm, state)
        tapes[arm] = runtime.audit_sampler(epochs=state["epochs"])
        actual = {key: p.detach().cpu().clone() for key, p in runtime.model.named_parameters()}
        if common_parameters is None:
            common_parameters, initial = actual, runtime.initialization
        require(common_parameters.keys() == actual.keys()
                and all(torch.equal(common_parameters[k], actual[k]) for k in actual)
                and runtime.initialization == initial and tapes[arm] == tapes["P2"], "A1 common initialization or tape differs")
        if formal:
            require(runtime.steps_per_epoch == STEPS and initial == prepared.history["p"]["initialization"]
                    and tapes[arm] == prepared.history["tape"]
                    and [list(ids) for ids in runtime.diagnostic_batch["utterance_ids"]] == prepared.history["fixed"],
                    "A1 initialization, RNG, full tape or fixed 39 utterances differ from frozen P")
        gates[arm] = model_gates(runtime)
        e0[arm] = {**runtime.distributions(), **runtime.distributions(e0_fit_batch=True)}
        if formal:
            resources[arm] = profile_train(runtime, tapes[arm], dataset=prepared.datasets["train"])
            if arm == "P2":
                resources["P/P2_deployment"] = profile_deployment(runtime)
        del runtime
        if formal:
            gc.collect()
            torch.cuda.empty_cache()
    resource_pass = not formal or (all(resources[arm]["pass"] for arm in ARMS)
        and all(row["pass"] for row in resources["P/P2_deployment"].values()))
    result = {**HOLD, "schema": SCHEMA, "task": TASK, "batch_id": state["batch_id"],
              "status": "PASS" if resource_pass else "FAIL", "scope": "CUDA_FORMAL" if formal else "SYNTHETIC_CPU",
              "git_head": prepared.identity["git_head"], "identity_sha256": state["identity_sha256"],
              "optimizer_updates": 0, "regression": regression(torch.device("cuda:0" if formal else "cpu")),
              "model_gates": gates, "initialization": initial, "tapes_sha256": json_identity(tapes),
              "e0_sha256": json_identity(e0), "e0_operator": e0_ratio(e0), "resources": resources}
    return result, tapes, e0


def initialize(args, paths, *, formal):
    base = paths.manifest_root
    require(not (base / "state.json").exists() and not any(run_dir(paths, arm).exists() for arm in ARMS),
            "batch or run already exists; use status or the appropriate resume")
    inputs = {k: str((ROOT / getattr(args, k)).resolve()) for k in DEFAULT_INPUTS} if formal else None
    prepared = prepare(args.mode, approved_head=args.approved_head if formal else None, inputs=inputs)
    state = {**HOLD, "schema": SCHEMA, "task": TASK, "mode": args.mode, "batch_id": args.batch_id,
             "experiment_date": args.date, "identity": prepared.identity, "identity_sha256": json_identity(prepared.identity),
             "epochs": ENDPOINT if formal else args.epochs, "planned_formal_updates": UPDATES if formal else 0,
             "arms": dict.fromkeys(ARMS, "PENDING"), "events": []}
    save_state(paths, state, "PREFLIGHTING")
    try:
        receipt, tapes, e0 = inspect(prepared, state, formal=formal)
        for name, data in (("preflight", receipt), ("sampler_tapes", tapes), ("e0", e0)):
            write_json_atomic(base / (name + ".json"), data)
        state["preflight_sha256"] = sha256_file(base / "preflight.json")
        save_state(paths, state, "READY" if receipt["status"] == "PASS" else "PREFLIGHT_FAILED")
        require(receipt["status"] == "PASS", "resource gates failed")
    except Exception as exc:
        save_state(paths, state, "PREFLIGHT_FAILED", error=str(exc), trace=traceback.format_exc())
        raise
    return state, prepared


def evidence(paths, state, args):
    base = paths.manifest_root
    digest = sha256_file(base / "preflight.json")
    receipt, tape, e0 = (read_json(base / (name + ".json")) for name in ("preflight", "sampler_tapes", "e0"))
    validate_hold(receipt)
    require(receipt["status"] == "PASS" and receipt["optimizer_updates"] == 0
            and receipt["identity_sha256"] == state["identity_sha256"] and digest == state["preflight_sha256"]
            and receipt["tapes_sha256"] == json_identity(tape) and receipt["e0_sha256"] == json_identity(e0)
            and (args.mode == "synthetic" or args.preflight_sha == digest and args.approved_head == receipt["git_head"]),
            "preflight receipt, approved hash, sampler or E0 identity differs")
    return receipt, tape, e0


def archived(paths):
    return paths.analysis_root.with_name(paths.analysis_root.name + ".tar.gz")


def completed_result(paths, state, arm):
    run = run_dir(paths, arm)
    result = read_json(run / "result.json")
    validate_hold(result)
    sha = sha256_file(run / "result.json")
    require(state["result_sha256"][arm] == sha and result["experiment"]["arm"] == arm
            and result["experiment"]["prepared_identity_sha256"] == state["identity_sha256"]
            and result["endpoint_epoch"] == state["epochs"] and result["synthetic_only"] == (state["mode"] == "synthetic")
            and all(sha256_file(run / "checkpoints" / name) == digest for name, digest in result["checkpoints"].items()),
            f"{arm}: committed training result or checkpoint identity differs")
    return result


def execute(args, paths, state, prepared):
    receipt, tapes, e0 = evidence(paths, state, args)
    require(prepared.identity == state["identity"], "source, projection or environment changed since preflight")
    action = args.action
    if action in ("run", "smoke"):
        require(state["phase"] == "READY" and all(status == "PENDING" for status in state["arms"].values()),
                "batch already started; use the appropriate resume command")
    elif action == "resume-analysis":
        require(all(status == "COMPLETE" for status in state["arms"].values())
                and state["phase"] != "PUBLISHED", "analysis recovery requires five completed arms and no published result")
    elif action == "resume-training":
        require(state["phase"] in ("TRAINING", "TRAINING_INTERRUPTED")
                and not all(status == "COMPLETE" for status in state["arms"].values()),
                "there is no interrupted training to resume")
    if action != "resume-analysis":
        for arm in ARMS:
            previous = state["arms"][arm]
            path = run_dir(paths, arm)
            if previous == "COMPLETE":
                continue
            state["arms"][arm] = "RUNNING"
            save_state(paths, state, "TRAINING", arm=arm)
            try:
                runtime = prepared.runtime(arm, state)
                if (path / "result.json").exists():
                    # Result was published before the batch status. Recover
                    # from the committed epoch and reconstruct its endpoint.
                    require(previous == "RUNNING", "unexpected pre-existing result")
                    result = read_json(path / "result.json")
                    require(result["experiment"] == runtime.experiment and result["endpoint_epoch"] == state["epochs"]
                            and result["initialization"] == runtime.initialization
                            and set(result["checkpoints"]) == {"last_model.pt", "best_model.pt", "deploy_state_dict.pt"}
                            and all(sha256_file(path / "checkpoints" / key) == value
                                    for key, value in result["checkpoints"].items()), "pre-existing result identity differs")
                    runtime.resume(path / "checkpoints/last_model.pt")
                    require(runtime.epoch == state["epochs"] and result["history"] == runtime.history
                            and result["batch_pairing"] == runtime.pairing, "pre-existing result disagrees with checkpoint")
                else:
                    result = train_arm(runtime, path, epochs=state["epochs"], resume=previous == "RUNNING" and path.exists(),
                                       stop_after=getattr(args, "pause_after", None))
                del runtime
                if result is None:
                    save_state(paths, state, "TRAINING_INTERRUPTED", arm=arm, synthetic_fault="planned epoch pause")
                    return
                state.setdefault("result_sha256", {})[arm] = sha256_file(path / "result.json")
                state["arms"][arm] = "COMPLETE"
                save_state(paths, state, "TRAINING", arm=arm, updates=result["optimizer_steps"])
            except Exception as exc:
                save_state(paths, state, "TRAINING_INTERRUPTED", arm=arm, error=str(exc), trace=traceback.format_exc())
                raise
    save_state(paths, state, "ANALYSIS")
    archive = archived(paths)
    try:
        results = {arm: completed_result(paths, state, arm) for arm in ARMS}
        if getattr(args, "pause_analysis", False):
            raise RuntimeError("synthetic analysis interruption")
        if not archive.exists():
            workspace = paths.analysis_root / ("attempt_" + uuid4().hex[:12])
            export(workspace, archive, results=results, dev=prepared.datasets["dev"], expected=prepared.entries["dev"],
                   state=state, receipt=receipt, tapes=tapes, e0=e0, history=prepared.history)
        checked = verify(archive)
        save_state(paths, state, "PUBLISHED", archive=archive.as_posix(), sha256=checked["archive_sha256"])
    except Exception as exc:
        save_state(paths, state, "ANALYSIS_INTERRUPTED", error=str(exc), trace=traceback.format_exc())
        raise


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    v = commands.add_parser("verify")
    v.add_argument("archive", type=Path)
    v.add_argument("--redraw-dir", type=Path)
    h = commands.add_parser("history-check")
    for key in ("paired", "seed100", "fusion", "e1"):
        h.add_argument("--" + key, default=DEFAULT_INPUTS[key], type=Path)
    commands_in_scope = ("smoke", "preflight", "run", "status", "resume-training", "resume-analysis", "collect")
    for action in commands_in_scope:
        c = commands.add_parser(action)
        if action not in ("smoke", "preflight"):
            c.add_argument("--mode", choices=("synthetic", "formal"), default="formal")
        c.add_argument("--date", required=True)
        c.add_argument("--batch-id", required=True)
        if action == "smoke":
            c.add_argument("--epochs", type=int, default=2, choices=range(1, 4))
            c.add_argument("--pause-after", type=int)
        if action in ("smoke", "resume-training"):
            c.add_argument("--pause-analysis", action="store_true")
        if action == "preflight":
            for key, default in DEFAULT_INPUTS.items():
                c.add_argument("--" + key, default=default)
        if action in ("preflight", "run", "resume-training", "resume-analysis"):
            c.add_argument("--approved-head")
        if action in ("run", "resume-training", "resume-analysis"):
            c.add_argument("--preflight-sha")
    args = parser.parse_args(argv)
    if args.action in ("smoke", "preflight"):
        args.mode = "synthetic" if args.action == "smoke" else "formal"
    if args.action == "smoke" and args.pause_after is not None and not 1 <= args.pause_after < args.epochs:
        parser.error("--pause-after must be positive and below --epochs")
    if getattr(args, "pause_analysis", False) and args.mode != "synthetic":
        parser.error("--pause-analysis is a synthetic fault injection only")
    return args


def main(argv=None):
    args = parse(argv)
    if args.action == "plan":
        print(json.dumps({**HOLD, **recipe(), "historical_P_new_updates": 0, "local": "synthetic CPU only"}, indent=2))
        return 0
    if args.action == "history-check":
        paired = read_paired(args.paired)
        result = paired["receipt"]
        other = {key: optional_asset(getattr(args, key), digest) for key, digest in
                                  (("seed100", DESIGN_SHA), ("fusion", FUSION_SHA), ("e1", E1_SHA256))}
        if other["seed100"]["status"] == "BYTE_IDENTITY_PASS":
            original = certify_original(args.seed100, paired)
            other["seed100"]["status"] = "CERTIFIED_PRE_FLIGHT_AND_P_IDENTITY"
        else:
            original = {"certificate": paired["inherited"], "entries": paired["dev"], "data_identity": paired["data_identity"],
                        "f0_bridge": {"predictions": paired["references"]["F0/D0"]["Best"]["predictions"],
                                      "best_sha256": result["f0_best_sha256"], "pairing": paired["pairing"]}}
        if other["fusion"]["status"] == "BYTE_IDENTITY_PASS":
            f0 = certify_f0_seed100(args.fusion, original, runs_root=None)
            require(f0["status"] == "CERTIFIED", "Fusion seed100 paired bridge failed")
            other["fusion"].update(status="CERTIFIED_PAIRED_ARCHIVE_BRIDGE", best_sha256=f0["best_sha256"],
                                   live_weight_bytes="NOT_CHECKED")
        if other["e1"]["status"] == "BYTE_IDENTITY_PASS":
            certified, _ = certify_e1(args.e1, expected_dev=paired["dev"])
            other["e1"].update(status="CERTIFIED_B0_DESCRIPTIVE", anchor_epoch=certified["best_epoch"])
        result["other_assets"] = other
        print(json.dumps(result, indent=2))
        return 0
    if args.action == "verify":
        print(json.dumps(verify(args.archive, redraw=args.redraw_dir), indent=2))
        return 0
    if args.mode == "synthetic":
        torch.set_num_threads(1)
    paths = locate(args)
    base = paths.manifest_root
    if args.action == "status":
        print(json.dumps(state_at(paths, args), indent=2))
        return 0
    if args.action == "collect":
        state = state_at(paths, args)
        require(state["phase"] == "PUBLISHED", "A1 archive has not been published")
        result = verify(archived(paths))
        require(result["archive_sha256"] == state["events"][-1]["sha256"], "published archive hash differs")
        print(json.dumps({**result, "archive": str(archived(paths))}, indent=2))
        return 0
    if args.mode == "formal":
        require(sys.platform == "linux" and args.approved_head is not None and args.approved_head == git("rev-parse", "HEAD"),
                "formal execution requires approved Ubuntu candidate HEAD")
    if args.action in ("preflight", "smoke"):
        base.mkdir(parents=True, exist_ok=True)
    with batch_lock(base / "owner.lock"):
        if args.action in ("preflight", "smoke"):
            try:
                state, prepared = initialize(args, paths, formal=args.action == "preflight")
            except Exception as exc:
                write_json_atomic(base / ("failed_attempt_" + uuid4().hex[:12] + ".json"),
                    {**HOLD, "task": TASK, "batch_id": args.batch_id, "optimizer_updates": 0,
                     "phase": "PREFLIGHT_FAILED", "error": str(exc), "trace": traceback.format_exc()})
                raise
            if args.action == "preflight":
                print(sha256_file(base / "preflight.json"))
                return 0
        else:
            state = state_at(paths, args)
            evidence(paths, state, args)
            prepared = prepare(args.mode, approved_head=args.approved_head, inputs=state["identity"].get("inputs"))
        execute(args, paths, state, prepared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
