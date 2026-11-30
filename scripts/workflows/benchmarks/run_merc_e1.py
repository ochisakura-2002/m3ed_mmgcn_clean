"""Prepare, execute, recover and collect the registered MERC E1 batch."""

# Preserve the numerical import order used by PIL's historical certification.
from scripts.workflows.benchmarks.run_original_dev_alignment import check_runtime, provenance

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import DIMS, collate
from scripts.analysis.models.multidag_cl.e1_analysis import export_bundle, verify_bundle
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, PROJECTION_MANIFEST, validate_hold
from scripts.runtime.multidag_cl_e1.history import (
    certify_weights, failure_class, read_registered_inputs, source_environment, verify_trained_control,
)
from scripts.runtime.multidag_cl_e1.runtime import E1Runtime, device_parity, objectives, read_completed_arm, train_arm
from scripts.runtime.multidag_cl_e1.spec import ARMS, CONTROL, ENDPOINT, GROUP, SEED, TASK, load_arm_config
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import CONFIG as D_CONFIG, PROTOCOL, ROOT, STEPS
from scripts.runtime.multidag_cl_fusion.spec import FINAL_CONFIG as F0_FINAL_CONFIG
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR as FROZEN_CONFIG_DIR, read_frozen, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import MODEL_INPUTS, SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_FRONTEND_SOURCE
from scripts.workflows.benchmarks.original_dev_stage_b import SOURCE_POLICY, batch_lock, canonical, check_environment
from utils.output_paths import resolve_output_paths


CONFIG_DIR = ROOT / "configs/multidag_cl/e1"
CONFIG_PATH = CONFIG_DIR / "seed100.yaml"
CONFIG_FILES = {arm: CONFIG_DIR / f"{arm.lower()}.yaml" for arm in (CONTROL, *ARMS)}
SMOKE_GROUP = "merc_e1_synthetic_smoke"
STATE_SCHEMA = "merc_e1_batch_v1"


@dataclass
class Prepared:
    raw: dict
    datasets: dict
    entries: dict
    identity: dict
    pairing: dict = None
    baseline: dict = None
    reference_best: dict = None
    reference_logs: list = None

    def runtime(self, arm, args):
        experiment = {**HOLD, "task": TASK, "protocol": PROTOCOL, "arm": arm,
                      "batch_id": args.batch_id, "experiment_date": args.experiment_date,
                      "mode": self.identity["mode"], "config": self.identity["config"],
                      "arm_config": self.identity["arm_configs"].get(arm),
                      "prepared_identity_sha256": json_identity(self.identity)}
        synthetic = self.identity["mode"] == "synthetic"
        return E1Runtime(self.raw, self.datasets, arm, experiment=experiment, pairing=self.pairing,
                         device="cpu" if synthetic else "cuda", synthetic_only=synthetic,
                         formal_train_dev=not synthetic, data_identity=self.identity["data_identity"],
                         git_head=self.identity["git_head"])


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def recipe():
    config = yaml.safe_load(CONFIG_PATH.read_bytes())
    expected = {"task": TASK, "protocol": PROTOCOL, "seed": SEED, "arms": list(ARMS), "epochs": ENDPOINT,
                "steps_per_epoch": STEPS, "new_optimizer_updates": len(ARMS) * ENDPOINT * STEPS,
                "baseline": "certified_d0", "output": {"root": "outputs", "experiment_group": GROUP},
                "test": "HOLD"}
    if canonical(config) != canonical(expected):
        raise ValueError("E1 batch YAML differs from the registered design")
    return config, {arm: load_arm_config(path) for arm, path in CONFIG_FILES.items()}


def source_identity(*, formal):
    explicit = (CONFIG_PATH, *CONFIG_FILES.values(), Path(__file__).resolve(), ROOT / F0_FRONTEND_SOURCE,
                ROOT / F0_FINAL_CONFIG, ROOT / FROZEN_CONFIG_DIR / "fold_identities.json", D_CONFIG, ROOT / SOURCE_POLICY)
    files = source_hashes(ROOT, explicit)
    paths = tuple(sorted(files))
    head = git("rev-parse", "HEAD")
    if formal and (set(git("ls-files", "--", *paths).splitlines()) != set(paths)
                   or git("diff", "--name-only", "HEAD", "--", *paths)):
        raise ValueError("E1 source closure must be synchronized and match the approved HEAD")
    return {"git_head": head, "files_sha256": files}


def prepare_synthetic(config, arm_configs):
    _, raw = read_frozen(ROOT)
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    entries = {split: [(uid, item["dialogue_id"], int(label)) for item in dataset
                       for uid, label in zip(item["utterance_ids"], item["labels"])]
               for split, dataset in datasets.items()}
    identity = {**HOLD, **source_identity(formal=False), "mode": "synthetic",
                "config": config, "arm_configs": arm_configs,
                "data_identity": {"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)},
                "environment": {"torch": torch.__version__, "python": sys.version, "torch_threads": torch.get_num_threads()}}
    return Prepared(raw, datasets, entries, identity)


def prepare_formal(args, config, arm_configs):
    if args.approved_head != git("rev-parse", "HEAD"):
        raise ValueError("the actual HEAD does not match --approved-head")
    (stage, raw, historical, best, logs, datasets, entries, projection, summary,
     baseline, disposition) = read_registered_inputs(args.projection_dir)
    inherited, compatibility = source_environment(stage)
    identity = {**HOLD, **source_identity(formal=True), "mode": "formal", "config": config,
                "arm_configs": arm_configs, "f0_config_sha256": json_identity(raw), "data_identity": historical["data_identity"],
                "projection": projection, "projection_path": str(args.projection_dir.resolve()),
                "projection_provenance_sha256": sha256_file(args.projection_dir / PROJECTION_MANIFEST),
                "population": summary, "baseline": disposition, "historical_runtime": inherited["environment"],
                "historical_process_diagnostics": inherited["process_diagnostics"],
                "historical_source_compatibility": compatibility,
                "historical_shared_initialization": historical["shared_initialization"],
                "historical_sampler_sha256": json_identity(historical["batch_pairing"])}
    prepared = Prepared(raw, datasets, entries, identity, historical["batch_pairing"], baseline, best, logs)
    control = prepared.runtime(CONTROL, args)
    check_runtime(control, historical)
    actual = provenance(device="cuda")
    check_environment(inherited["environment"], actual["environment"], diagnostics=actual["process_diagnostics"])
    check_environment(inherited["process_diagnostics"], actual["process_diagnostics"])
    hashes, prepared.baseline, identity["baseline"] = certify_weights(control, historical, baseline, disposition)
    identity["certified_checkpoint_sha256"] = hashes
    return prepared


def profile_synthetic_train(runtime, length):
    """Dry backward using synthetic B16 × max Train length; no optimizer step."""
    generator = torch.Generator().manual_seed(1100)
    items = [{"dialogue_id": f"e1_profile_{index}", "split": "train",
              "utterance_ids": [f"e1_profile_{index}_{turn}" for turn in range(length)],
              "speaker_ids_int": torch.arange(length) % 2, "labels": torch.arange(length) % 6,
              **{key: torch.randn(length, dim, generator=generator) for key, dim in DIMS.items()}}
             for index in range(16)]
    batch = collate(items)
    device = runtime.device
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        output, objective = runtime.forward_batch(batch, split="train")
        if getattr(output, "auxiliary", None) is not None:
            objective = objectives(output, batch["labels"].to(device), objective)["objective"]
        objective.backward()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if not torch.isfinite(objective) or any(not torch.isfinite(p.grad).all() for p in runtime.model.parameters()
                                                if p.grad is not None):
            raise ValueError(f"{runtime.arm} dry profile has a nonfinite objective or gradient")
        free, capacity = torch.cuda.mem_get_info(device)
        adamw_states = 2 * runtime.parameter_count * output.logits_ta.element_size()
        report = {"batch_size": 16, "max_length": length, "dtype": str(output.logits_ta.dtype),
                  "seconds": elapsed, "targets_per_second": 16 * length / elapsed,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "optimizer_updates": 0,
                  "free_bytes_at_probe_end": free, "device_capacity_bytes": capacity,
                  "adamw_moment_state_bytes": adamw_states, "review_memory": free < adamw_states}
    return report


@torch.no_grad()
def probe_causality(runtime):
    """Compare synthetic future perturbations and every truncated prefix at nonzero candidate heads."""
    generator = torch.Generator().manual_seed(901)
    item = {"dialogue_id": "prefix_probe", "split": "dev", "utterance_ids": tuple(f"prefix_{i}" for i in range(5)),
            "speaker_ids_int": torch.tensor([0, 1, 0, 1, 0]), "labels": torch.arange(5),
            **{key: torch.randn(5, dim, generator=generator) for key, dim in DIMS.items()}}
    model = runtime.model.eval()
    diagnostics = runtime.arm != CONTROL
    if diagnostics:
        key = "change_output" if runtime.arm in ("A0", "A") else "extra_output"
        weight = model.e1[key].weight
        weight.copy_(0.05 * torch.randn(weight.shape, generator=generator).to(runtime.device))

    def apply(sample):
        batch = collate([sample])
        inputs = {key: batch[key].to(runtime.device) for key in MODEL_INPUTS}
        output = model(**inputs, **({"collect_mechanism": True} if diagnostics else {}))
        values = [output.logits_ta]
        if getattr(output, "auxiliary", None) is not None:
            values.extend((output.auxiliary.text_logits, output.auxiliary.extra_logits))
        return values

    rtol, atol = 1e-5, 2e-6
    reference = apply(item)
    for stop in range(1, len(item["utterance_ids"])):
        prefix = {name: value[:stop] if name in (*DIMS, "utterance_ids", "labels", "speaker_ids_int") else value
                  for name, value in item.items()}
        altered = {**item, **{key: torch.cat((item[key][:stop], item[key][stop:] * 13 + 5)) for key in DIMS}}
        for wanted, short, future in zip(reference, apply(prefix), apply(altered)):
            torch.testing.assert_close(wanted[:, :stop], short, atol=atol, rtol=rtol)
            torch.testing.assert_close(wanted[:, :stop], future[:, :stop], atol=atol, rtol=rtol)
    return {"synthetic_only": True, "tested_prefix_lengths": [1, 2, 3, 4], "dtype": str(reference[0].dtype),
            "atol": atol, "rtol": rtol, "nonzero_candidate_heads": diagnostics,
            "checked_auxiliary_logits": len(reference) == 3, "optimizer_updates": 0}


def run_preflight(args, paths, config, arm_configs):
    directory = paths.manifest_root
    if os.path.lexists(directory):
        raise ValueError("E1 preflight requires a fresh batch ID")
    directory.mkdir(parents=True)
    state_path = directory / "state.json"
    receipt_path = directory / "preflight.json"
    with batch_lock(directory / ".lock"):
        state = initial_state(args, "formal", ENDPOINT)
        state["phase"] = "preflight"
        state["attempts"].append(attempt("preflight", "preflight"))
        write_json_atomic(state_path, state)
        try:
            prepared = prepare_formal(args, config, arm_configs)
            control = prepared.runtime(CONTROL, args)
            tape = control.audit_sampler(prepared.pairing)
            candidates = [prepared.runtime(arm, args) for arm in ARMS]
            parity = device_parity(control, candidates)
            for runtime in candidates:
                if (runtime.pairing["population"] != control.pairing["population"]
                        or runtime.steps_per_epoch != STEPS):
                    raise ValueError(f"{runtime.arm} population/updates differ from CTRL")
            del runtime, candidates, control
            causal = {arm: probe_causality(prepared.runtime(arm, args)) for arm in (CONTROL, *ARMS)}
            max_length = max(Counter(did for _, did, _ in prepared.entries["train"]).values())
            profiling = {arm: profile_synthetic_train(prepared.runtime(arm, args), max_length) for arm in (CONTROL, *ARMS)}
            subprocess.run([sys.executable, "-B", "-c", "import io, matplotlib; matplotlib.use('Agg'); "
                            "from matplotlib import pyplot as p; f=p.figure(); "
                            "f.savefig(io.BytesIO(), format='png'); f.savefig(io.BytesIO(), format='svg')"],
                           cwd=ROOT, check=True)
            write_json_atomic(directory / "sampler_tape.json", tape)
            disposition = prepared.identity["baseline"]["status"]
            status = "PASS" if disposition == "CERTIFIED_REUSE" else "REVIEW_MISSING_CTRL"
            if any(value["review_memory"] for value in profiling.values()):
                status = "REVIEW_RESOURCES"
            receipt = {**HOLD, "identity": prepared.identity, "batch_id": args.batch_id,
                       "experiment_date": args.experiment_date, "optimizer_updates": 0,
                       "shared_off_parity": parity, "causality": causal, "profiling": profiling,
                       "sampler_sha256": sha256_file(directory / "sampler_tape.json"),
                       "status": status}
            write_json_atomic(receipt_path, receipt)
            state.update(phase="preflight_ready", preflight_sha256=sha256_file(receipt_path),
                         preflight_status=receipt["status"], identity=prepared.identity,
                         preflight_exit_code=0 if status == "PASS" else 2)
            write_json_atomic(state_path, state)
            print(canonical(state), flush=True)
            return 0 if receipt["status"] == "PASS" else 2
        except (Exception, KeyboardInterrupt) as error:
            state.update(phase="preflight_failed", failure=error_record(error), preflight_exit_code=1)
            write_json_atomic(state_path, state)
            raise


def initial_state(args, mode, epochs):
    return {**HOLD, "test_checkpoint_selection_count": 0, "task": TASK, "schema": STATE_SCHEMA,
            "batch_id": args.batch_id, "experiment_date": args.experiment_date, "mode": mode,
            "expected_epochs": epochs, "arms": {}, "attempts": [], "phase": "training",
            "analysis_export": "PENDING", "analysis_bundle": "PENDING", "plot_ready": "NO"}


def error_record(error):
    return {"category": failure_class(error), "type": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc()}


def attempt(action, phase):
    return {"action": action, "phase": phase, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": [sys.executable, *sys.argv], "pid": os.getpid()}


def checked_state(state_path, args, mode):
    state = read_json(state_path)
    if (state["schema"], state["task"], state["mode"], state["batch_id"], state["experiment_date"]) != (
            STATE_SCHEMA, TASK, mode, args.batch_id, args.experiment_date):
        raise ValueError("E1 batch state identity differs")
    validate_hold(state)
    return state


def checked_preflight(args, paths, state, prepared):
    path = paths.manifest_root / "preflight.json"
    digest = sha256_file(path)
    if digest != args.preflight_sha256 or digest != state["preflight_sha256"]:
        raise ValueError("approved E1 preflight SHA differs from the saved receipt")
    receipt = read_json(path)
    validate_hold(receipt)
    if (canonical(receipt["identity"]) != canonical(prepared.identity)
            or receipt["batch_id"] != args.batch_id or receipt["experiment_date"] != args.experiment_date
            or receipt["optimizer_updates"] != 0
            or sha256_file(paths.manifest_root / "sampler_tape.json") != receipt["sampler_sha256"]):
        raise ValueError("approved E1 preflight identity or sampler evidence changed")
    if receipt["status"] == "REVIEW_MISSING_CTRL":
        if not args.approve_missing_ctrl or prepared.baseline is not None or not receipt["shared_off_parity"]:
            raise ValueError("missing D0 requires explicit user approval for one verified shared OFF run")
    elif receipt["status"] != "PASS" or args.approve_missing_ctrl or prepared.baseline is None:
        raise ValueError("unexpected E1 baseline or preflight disposition")


def archive_path(paths):
    return paths.analysis_root.with_name(paths.analysis_root.name + ".tar.gz")


def publish(paths, state, state_path):
    publication = state["publication"]
    staged_directory = paths.analysis_root.parent / publication["staging_name"]
    staged_archive = staged_directory.with_name(staged_directory.name + ".tar.gz")
    archive = archive_path(paths)
    source = archive if archive.exists() else staged_archive
    if sha256_file(source) != publication["sha256"]:
        raise ValueError("sealed E1 archive digest changed")
    folder = paths.analysis_root if paths.analysis_root.exists() else staged_directory
    manifest = folder / MANIFEST_NAME
    if sha256_file(manifest) != publication["manifest_sha256"]:
        raise ValueError("sealed E1 analysis manifest digest changed")
    inventory = {path.relative_to(folder).as_posix(): sha256_file(path)
                 for path in folder.rglob("*") if path.is_file() and path != manifest}
    if inventory != read_json(manifest)["files"]:
        raise ValueError("sealed E1 analysis inventory changed")
    verify_bundle(source)
    if not archive.exists():
        os.link(staged_archive, archive)
    if not paths.analysis_root.exists():
        staged_directory.rename(paths.analysis_root)
    if staged_archive.exists() and staged_archive.samefile(archive):
        staged_archive.unlink()
    state.update(phase="complete", training="COMPLETE", analysis_export="COMPLETE", analysis_bundle="PASS",
                 plot_ready="YES", archive=archive.as_posix(), archive_sha256=publication["sha256"],
                 archive_bytes=archive.stat().st_size)
    write_json_atomic(state_path, state)
    print(canonical(state), flush=True)
    if state["mode"] == "synthetic":
        print("SYNTHETIC_SMOKE=COMPLETE", flush=True)
    else:
        print("TRAINING=COMPLETE ANALYSIS_EXPORT=COMPLETE ANALYSIS_BUNDLE=PASS PLOT_READY=YES EXPERIMENT=COMPLETE",
              flush=True)


def execute(args, paths, config, arm_configs, mode):
    directory = paths.manifest_root
    state_path = directory / "state.json"
    first_smoke = args.action == "smoke"
    if first_smoke:
        if any(os.path.lexists(path) for path in (directory, paths.analysis_root, archive_path(paths))):
            raise ValueError("E1 smoke batch ID already exists")
        directory.mkdir(parents=True)
    elif not state_path.is_file():
        raise ValueError("E1 run/recovery requires an existing batch state")
    with batch_lock(directory / ".lock"):
        state = initial_state(args, mode, args.smoke_epochs) if first_smoke else checked_state(state_path, args, mode)
        phase = state["phase"]
        allowed = {"smoke": {"training"}, "run": {"preflight_ready"}, "resume-training": {"training"},
                   "resume-analysis": {"analysis", "publishing"}}
        if phase not in allowed[args.action]:
            raise ValueError(f"{args.action} cannot use an E1 batch in phase {phase}")
        state["attempts"].append(attempt(args.action, phase))
        write_json_atomic(state_path, state)
        try:
            prepared = prepare_synthetic(config, arm_configs) if mode == "synthetic" else prepare_formal(args, config, arm_configs)
            if mode == "formal":
                checked_preflight(args, paths, state, prepared)
            if "identity" in state and canonical(state["identity"]) != canonical(prepared.identity):
                raise ValueError("E1 stored identity differs from the current sources or data")
            if phase == "publishing":
                publish(paths, state, state_path)
                return
            state["identity"] = prepared.identity
            state["phase"] = "analysis" if args.action == "resume-analysis" else "training"
            write_json_atomic(state_path, state)
            results = {"D0": prepared.baseline} if prepared.baseline else {}
            arm_order = ARMS if prepared.baseline else (CONTROL, *ARMS)
            epochs = state["expected_epochs"]
            for arm in arm_order:
                runtime = prepared.runtime(arm, args)
                run_id = f"{arm.lower()}_seed{SEED}_{args.batch_id}"
                run = paths.runs_root / run_id
                record = state["arms"].get(arm)
                if run.exists() and (record is None or record["run_id"] != run_id):
                    raise ValueError(f"unowned E1 run directory collision: {run}")
                result_file = run / "result.json"
                if result_file.is_file():
                    result = read_completed_arm(runtime, run, epochs=epochs)
                elif state["phase"] == "analysis" or (record and record["status"] == "PASS"):
                    raise ValueError(f"sealed result unavailable for {arm}")
                else:
                    state["arms"][arm] = {"status": "RUNNING", "run_id": run_id, "run_path": run.as_posix()}
                    write_json_atomic(state_path, state)
                    result = train_arm(runtime, run, epochs=epochs, resume=run.exists(), stop_after=args.smoke_stop_after)
                    if result is None:
                        state["arms"][arm]["status"] = "INTERRUPTED"
                        write_json_atomic(state_path, state)
                        print(f"SYNTHETIC_SMOKE=INTERRUPTED arm={arm}", flush=True)
                        return
                if arm == CONTROL and mode == "formal":
                    verify_trained_control(result, prepared.reference_logs, prepared.reference_best)
                elif arm == CONTROL:
                    prepared.pairing = result["batch_pairing"]
                digest = sha256_file(result_file)
                if record and record.get("result_sha256", digest) != digest:
                    raise ValueError(f"sealed E1 result changed for {arm}")
                results[arm] = result
                state["arms"][arm] = {"status": "PASS", "run_id": run_id, "run_path": run.as_posix(),
                                      "result_sha256": digest, "best_epoch": result["best_epoch"],
                                      "checkpoint_sha256": result["checkpoints"]}
                write_json_atomic(state_path, state)
            state["phase"] = "analysis"
            state["training"] = "COMPLETE"
            write_json_atomic(state_path, state)
            staged = paths.analysis_root.parent / f".{args.batch_id}.e1-{uuid4().hex}"
            staged.mkdir(parents=True)
            for path in (CONFIG_PATH, *CONFIG_FILES.values()):
                target = staged / "configs" / path.name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(path, target)
            for name in ("preflight.json", "sampler_tape.json"):
                if (directory / name).is_file():
                    shutil.copyfile(directory / name, staged / name)
            staged_archive = staged.with_name(staged.name + ".tar.gz")
            receipt = export_bundle(staged, staged_archive, results, prepared.entries["dev"], prepared.datasets["dev"], state)
            verify_bundle(staged_archive)
            state.update(phase="publishing", publication={"staging_name": staged.name, "sha256": receipt["archive_sha256"],
                                                           "manifest_sha256": receipt["manifest_sha256"]},
                         candidate_verdicts=receipt["verdicts"])
            write_json_atomic(state_path, state)
            publish(paths, state, state_path)
        except (Exception, KeyboardInterrupt) as error:
            state["attempts"][-1]["failure"] = error_record(error)
            if state["phase"] in {"analysis", "publishing"}:
                state["analysis_export"] = "ANALYSIS_ARCHIVE_PENDING"
            write_json_atomic(state_path, state)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "smoke", "preflight", "run", "status", "resume-training", "resume-analysis", "collect"))
    parser.add_argument("--batch-id")
    parser.add_argument("--experiment-date", help="approved YYYYMMDD")
    parser.add_argument("--projection-dir", type=Path, help="frozen Train/Dev-only projection")
    parser.add_argument("--approved-head", help="full Git SHA reviewed for the formal batch")
    parser.add_argument("--preflight-sha256", help="reviewed preflight receipt SHA256")
    parser.add_argument("--approve-missing-ctrl", action="store_true", help="explicit approval for one verified missing-D0 shared OFF run")
    parser.add_argument("--smoke-root", type=Path, help="separate local output root for synthetic actions")
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--smoke-stop-after", type=int, help="synthetic fault fixture: interrupt after this complete epoch")
    args = parser.parse_args(argv)
    config, arm_configs = recipe()
    if args.action == "plan":
        print(canonical({"batch": config, "arm_configs": arm_configs, "f0_config": read_frozen(ROOT)[1]}))
        return 0
    if not args.batch_id or not args.experiment_date:
        parser.error("--batch-id and --experiment-date are required")
    if args.action == "smoke" and args.smoke_root is None:
        parser.error("smoke requires --smoke-root")
    if args.smoke_stop_after is not None and (args.action != "smoke" or not 0 < args.smoke_stop_after < args.smoke_epochs):
        parser.error("--smoke-stop-after requires smoke and a step before the synthetic endpoint")
    mode = "synthetic" if args.smoke_root is not None else "formal"
    if mode == "synthetic" and (args.action in {"preflight", "run"} or not 1 <= args.smoke_epochs <= ENDPOINT
                                or args.projection_dir is not None or args.approve_missing_ctrl):
        parser.error("synthetic and formal actions require separate inputs")
    paths = resolve_output_paths(output_base=(args.smoke_root or ROOT / config["output"]["root"]),
                                 experiment_group=SMOKE_GROUP if mode == "synthetic" else GROUP,
                                 experiment_date=args.experiment_date, batch_id=args.batch_id)
    if args.action in {"status", "collect"}:
        state = checked_state(paths.manifest_root / "state.json", args, mode)
        if args.action == "collect":
            if (state["phase"] != "complete" or Path(state["archive"]) != archive_path(paths)
                    or sha256_file(archive_path(paths)) != state["archive_sha256"]):
                raise ValueError("E1 archive is not sealed or its digest changed")
            verify_bundle(archive_path(paths))
        print(canonical(state), flush=True)
        return 0
    if mode == "formal":
        if os.name != "posix" or not torch.cuda.is_available():
            parser.error("formal E1 commands require the authorized Ubuntu CUDA environment")
        if Path.cwd().resolve() != ROOT:
            parser.error("formal E1 commands must start from the authorized workspace root")
        if args.projection_dir is None or not args.approved_head:
            parser.error("formal actions require --projection-dir and --approved-head")
        if args.action != "preflight" and not args.preflight_sha256:
            parser.error("formal execution/recovery requires --preflight-sha256")
        subprocess.run([sys.executable, str(ROOT / "scripts/dev/check_workstream.py"), "multidag"], cwd=ROOT, check=True)
    else:
        torch.set_num_threads(1)
    if args.action == "preflight":
        return run_preflight(args, paths, config, arm_configs)
    execute(args, paths, config, arm_configs, mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
