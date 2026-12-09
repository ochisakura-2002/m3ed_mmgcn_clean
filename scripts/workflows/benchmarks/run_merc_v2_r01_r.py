"""Plan, synthesize, preflight, resume, and collect the one-arm V2-R01-R screen."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from models.experimental.multidag_cl_design007_ecml import TrackDeployment
from models.experimental.v2_r01_r.model import ARM, PARAMETERS, SEED
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_r01_r_analysis import export, verify
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as V1_CONFIG
from scripts.runtime.multidag_cl_e1.runtime import read_completed_arm, train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import load_inputs
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_frozen, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import MODEL_INPUTS, SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError, load_reference
from scripts.runtime.multidag_cl_v2_r01_r.runtime import Runtime
from scripts.runtime.multidag_cl_v2_r01_r.spec import (
    CONFIG, EPOCHS, GROUP, HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION, PROJECTION_HASHES, ROOT, TASK, UPDATES,
    load_recipe,
)
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import population, synthetic_batch
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from utils.output_paths import resolve_experiment_date, resolve_output_paths

SCHEMA = "multidag_cl_v2_r01_r_batch_v1"
GUARD = ROOT / "scripts/dev/check_workstream.py"
SYNTHETIC_ROOT = ROOT / "tmp/r2_implementation_001_runs"


@dataclass
class Prepared:
    identity: dict
    datasets: dict
    entries: dict
    reference: object = None

    def runtime(self, args):
        data = self.identity
        experiment = {**HOLD, "task": TASK, "arm": ARM, "seed": SEED,
                      "batch_id": args.batch_id, "experiment_date": args.experiment_date, "mode": data["mode"],
                      "prepared_identity_sha256": json_identity(data)}
        return Runtime(self.datasets, experiment=experiment, data_identity=data["data_identity"],
                       git_head=data["git_head"], synthetic=data["mode"] == "synthetic", reference=self.reference)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def _formal_host(args):
    if (os.name != "posix" or not sys.platform.startswith("linux") or not torch.cuda.is_available()
            or args.approved_head != git("rev-parse", "HEAD")):
        raise ValueError("formal mode requires the approved HEAD on Ubuntu with CUDA")
    subprocess.run([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, check=True)


def prepare(args, recipe, *, formal):
    sources = source_hashes(ROOT, (Path(__file__).resolve(), args.config.resolve(), GUARD,
                                   V1_CONFIG, ROOT / F0_CONFIG, ROOT / CONFIG_DIR / "fold_identities.json"))
    head = git("rev-parse", "HEAD")
    identity = {**HOLD, "schema": SCHEMA, "task": TASK, "git_head": head,
                "files_sha256": sources, "mode": "formal" if formal else "synthetic", "recipe": recipe}
    reference = None
    if formal:
        _formal_host(args)
        paths = sorted(sources)
        if set(git("ls-files", "--", *paths).splitlines()) != set(paths) or git("diff", "--name-only", "HEAD", "--", *paths):
            raise ValueError("formal import closure must match the tracked approved HEAD")
        receipt, reference = load_reference(args.paired_archive, args.original_archive)
        if reference is None:
            raise FileNotFoundError(canonical(receipt))
        environment = formal_environment(reference.original)
        frozen, _ = read_frozen(ROOT)
        if {name: sha256_file(args.projection_dir / name) for name in PROJECTION_HASHES} != PROJECTION_HASHES:
            raise ReferenceError("Train/Dev-only projection hashes differ from the frozen contract")
        pairing = reference.paired["pairing"]
        historical = {"data_identity": reference.original["data_identity"], "batch_pairing": pairing}
        datasets, entries, projection, summary = load_inputs(
            args.projection_dir, frozen, historical, reference.original["f0_bridge"])
        if (list(entries["dev"]) != reference.paired["dev"] or projection != reference.paired["projection"]
                or len(entries["train"]) != 4830 or len(entries["dev"]) != 980):
            raise ReferenceError("projected Train/Dev population or Dev label order differs from P")
        data_identity = reference.original["data_identity"]
        identity.update(history=receipt, projection=projection, population=summary)
    else:
        datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
        entries = population(datasets)
        data_identity = {"kind": "synthetic_train_dev_only", "entries_sha256": json_identity(entries)}
        environment = {"python": sys.version, "torch": str(torch.__version__), "threads": torch.get_num_threads()}
        identity["history"] = {"status": "NOT_USED_FOR_SYNTHETIC"}
    identity.update(data_identity=data_identity, environment={**environment, "matplotlib": version("matplotlib")})
    return Prepared(json.loads(canonical(identity)), datasets, entries, reference)


def check_tape(runtime, epochs, reference):
    tape = runtime.audit_sampler(epochs=epochs)
    if reference is not None and tape != reference.paired["tape"]:
        raise ReferenceError("candidate loader tape differs from the certified P tape")
    return tape


def _inputs(batch, device):
    return {name: batch[name].to(device) for name in MODEL_INPUTS}


@torch.inference_mode()
def deployment_probe(runtime, *, measure):
    model, device = runtime.model, runtime.device
    model.eval()
    batch = synthetic_batch([128, 33])
    data = _inputs(batch, device)
    mask = data["attention_mask"].bool()
    availability = mask[..., None].expand(*mask.shape, 3).clone()
    availability[:, 2::5, 0] = False
    availability[:, 4::11] = False
    data["availability"] = availability
    batched = model(**data).logits_ta
    values = {name: data[name] for name in ("text_features", "audio_features", "visual_features", "availability")}
    max_error, exact_argmax = 0., True
    for b, length in enumerate((128, 33)):
        state = model.initial_state()
        for t in range(length):
            step_input = {key: array[b, t] for key, array in values.items()}
            speaker = int(batch["speaker_ids_int"][b, t])
            actual, state = model.step(state, speaker_id=speaker, **step_input)
            torch.testing.assert_close(actual, batched[b, t], atol=1e-6, rtol=1e-5)
            max_error = max(max_error, float((actual - batched[b, t]).abs().max()))
            exact_argmax = exact_argmax and bool(actual.argmax() == batched[b, t].argmax())
    truncated = {k: v[:, :32] if v.ndim > 1 else v.clamp_max(32) for k, v in data.items()}
    torch.testing.assert_close(model(**truncated).logits_ta, batched[:, :32], atol=1e-6, rtol=1e-5)
    changed = dict(data, text_features=data["text_features"].clone())
    changed["text_features"][:, 32:] += 10 * mask[:, 32:, None]
    torch.testing.assert_close(model(**changed).logits_ta[:, :32], batched[:, :32], atol=0, rtol=0)
    state_bytes = model.initial_state().payload_bytes
    if not exact_argmax or state_bytes > 80 * 1024 or runtime.parameter_count > 1750000:
        raise ValueError("candidate deployment correctness or fixed resource bounds failed")
    report = {"synthetic_only": True, "max_abs_error": max_error, "argmax_equal": exact_argmax,
              "state_bytes": state_bytes, "step_latency_status": "NOT_MEASURED"}
    if measure:
        reference_model = TrackDeployment().to(device)
        quantiles = {}
        for key, subject in (("v1", reference_model), ("candidate", model)):
            state = subject.initial_state()
            for t in range(127):
                _, state = subject.step(state, speaker_id=int(batch["speaker_ids_int"][0, t]),
                                        **{name: value[0, t] for name, value in values.items()})
            current = {name: value[0, 127] for name, value in values.items()}
            for _ in range(20):
                subject.step(state, speaker_id=1, **current)
            timings = []
            for _ in range(100):
                torch.cuda.synchronize(device)
                start = perf_counter()
                subject.step(state, speaker_id=1, **current)
                torch.cuda.synchronize(device)
                timings.append(1000 * (perf_counter() - start))
            quantiles[key] = dict(zip(("p50_ms", "p95_ms"), (float(x) for x in np.quantile(timings, (.5, .95)))))
            batch_input = {name: (value[:1, :128] if value.ndim > 1 else value[:1])
                           for name, value in data.items()}
            for _ in range(20):
                subject(**batch_input)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            for _ in range(100):
                subject(**batch_input)
            torch.cuda.synchronize(device)
            quantiles[key].update(batch_utterances_per_second=12800 / (perf_counter() - start),
                                  batch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        ratio = quantiles["candidate"]["p95_ms"] / quantiles["v1"]["p95_ms"]
        report.update(step_latency_status="WITHIN_TARGET" if ratio <= 1.15 else "ABOVE_TARGET",
                      p95_ratio=ratio, timings=quantiles, scope="device-resident synthetic features to logits")
    return report


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "history-check", "smoke", "preflight", "run", "resume-training", "resume-analysis",
                 "collect", "status", "verify"):
        command = commands.add_parser(name)
        if name == "verify":
            command.add_argument("archive", type=Path)
            continue
        command.add_argument("--config", type=Path, default=CONFIG)
        if name == "plan":
            continue
        if name not in ("smoke", "status"):
            command.add_argument("--paired-archive", type=Path, default=ROOT / HISTORY_PAIRED)
            command.add_argument("--original-archive", type=Path, default=ROOT / HISTORY_ORIGINAL)
        if name == "history-check":
            continue
        command.add_argument("--batch-id", required=True)
        command.add_argument("--experiment-date", required=True)
        if name in ("smoke", "status"):
            command.add_argument("--synthetic-root", type=Path)
        if name == "smoke":
            command.add_argument("--epochs", type=int, choices=range(1, 4), default=2)
        if name in ("preflight", "run", "resume-training", "resume-analysis", "collect"):
            command.add_argument("--approved-head", required=True)
            command.add_argument("--projection-dir", type=Path, default=ROOT / PROJECTION)
        if name in ("run", "resume-training", "resume-analysis", "collect"):
            command.add_argument("--preflight-sha", required=True)
        if name in ("run", "resume-training"):
            command.add_argument("--formal-train-dev", action="store_true", required=True)
    return parser.parse_args(argv)


def locations(args, recipe):
    date = resolve_experiment_date(args.experiment_date, config=recipe)
    synthetic = args.action == "smoke" or getattr(args, "synthetic_root", None) is not None
    base = (args.synthetic_root or SYNTHETIC_ROOT) if synthetic else ROOT / recipe["output"]["root"]
    return resolve_output_paths(output_base=base, experiment_date=date,
                                experiment_group=GROUP + ("_synthetic" if synthetic else ""),
                                batch_id=args.batch_id, run_id=f"v2_r01_r_s100_{args.batch_id}")


def _status_for(error):
    if isinstance(error, (FileNotFoundError, ReferenceError)):
        return "ASSET_UNAVAILABLE" if isinstance(error, FileNotFoundError) else error.status
    return "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "ENGINEERING_ERROR"


def _batch(args, recipe, paths):
    action = args.action
    formal = action != "smoke"
    fresh = action in ("smoke", "preflight")
    manifest = paths.manifest_root
    state_file = manifest / "state.json"
    receipt_file = manifest / "preflight.json"
    tape_file = manifest / "sampler_tape.json"
    run = paths.run_root
    archive = paths.analysis_root.with_name(paths.analysis_root.name + ".tar.gz")
    if formal:
        _formal_host(args)
    if fresh:
        if run.exists() or archive.exists() or paths.analysis_root.exists():
            raise ValueError("run or analysis ID collision")
        manifest.mkdir(parents=True, exist_ok=False)
    if not manifest.is_dir():
        raise ValueError("batch has no registered preflight")
    with batch_lock(manifest / ".lock"):
        if fresh:
            state = {**HOLD, "schema": SCHEMA, "task": TASK, "batch_id": args.batch_id,
                     "date": args.experiment_date, "mode": "formal" if formal else "synthetic",
                     "phase": "preflight_running"}
            write_json_atomic(state_file, state)
        else:
            state = read_json(state_file)
            validate_hold(state)
            if (state["schema"] != SCHEMA or state["task"] != TASK or state["mode"] != "formal"
                    or (state["batch_id"], state["date"]) != (args.batch_id, args.experiment_date)
                    or state.get("preflight_sha256") != args.preflight_sha or sha256_file(receipt_file) != args.preflight_sha):
                raise ValueError("approved preflight receipt or registered batch identity differs")
            permitted = {"run": ("preflight_passed",), "resume-training": ("training", "training_failed"),
                         "resume-analysis": ("analysis", "analysis_failed", "training", "training_failed"),
                         "collect": ("complete",)}[action]
            if state["phase"] not in permitted:
                raise ValueError(f"{action} is incompatible with current batch phase {state['phase']}")
            if action in ("resume-training", "resume-analysis"):
                completed = (run / "result.json").is_file()
                if completed != (action == "resume-analysis"):
                    raise ValueError("use resume-analysis for a committed training result; otherwise resume-training")
            if action == "collect":
                checked = verify(archive)
                if checked != state["archive"]:
                    raise ValueError("published archive differs from committed batch")
                return checked
        stage = "preflight" if fresh else "training" if action in ("run", "resume-training") else "analysis"
        try:
            prepared = prepare(args, recipe, formal=formal)
            epochs = EPOCHS if formal else args.epochs
            runtime = prepared.runtime(args)
            identity_sha = json_identity(prepared.identity)
            if fresh:
                tape = check_tape(runtime, epochs, prepared.reference)
                write_json_atomic(tape_file, tape)
                probe = deployment_probe(runtime, measure=formal)
                receipt = {**HOLD, "status": "PASS", "identity_sha256": identity_sha, "optimizer_updates": 0,
                           "git_head": runtime.git_head, "batch_id": args.batch_id, "date": args.experiment_date,
                           "initialization": runtime.initialization, "deployment": probe,
                           "sampler_sha256": sha256_file(tape_file)}
                write_json_atomic(receipt_file, receipt)
                state.update(identity_sha256=identity_sha, preflight_sha256=sha256_file(receipt_file),
                             phase="preflight_passed")
                write_json_atomic(state_file, state)
                if formal:
                    return {"status": "PASS", "preflight_sha256": state["preflight_sha256"], **receipt}
            else:
                receipt, tape = read_json(receipt_file), read_json(tape_file)
                validate_hold(receipt)
                if (receipt["status"] != "PASS" or receipt["optimizer_updates"] != 0
                        or receipt["identity_sha256"] != state["identity_sha256"] or identity_sha != state["identity_sha256"]
                        or receipt["git_head"] != args.approved_head or receipt["batch_id"] != args.batch_id
                        or receipt["date"] != args.experiment_date or receipt["initialization"] != runtime.initialization
                        or receipt["sampler_sha256"] != sha256_file(tape_file) or tape != prepared.reference.paired["tape"]):
                    raise ValueError("current source, data, environments or tapes differ from preflight")
            if action != "resume-analysis":
                stage = "training"
                state.update(phase=stage)
                write_json_atomic(state_file, state)
                train_arm(runtime, run, epochs=epochs, resume=action == "resume-training")
            stage = "analysis"
            state.update(phase=stage)
            write_json_atomic(state_file, state)
            result = read_completed_arm(runtime, run, epochs=epochs)
            checked = export(paths.analysis_root, archive, result=result, dev=prepared.datasets["dev"],
                             expected=prepared.entries["dev"], identity=prepared.identity, preflight=receipt,
                             tape=tape, reference=prepared.reference)
            state.update(phase="complete", archive=checked, classification=checked["classification"])
            state.pop("failure", None)
            write_json_atomic(state_file, state)
            return {"archive_path": archive.as_posix(), **checked}
        except (Exception, KeyboardInterrupt) as error:
            status = _status_for(error)
            state.update(phase=stage + "_failed", failure={"status": status, "detail": str(error)})
            state["classification"] = {"status": "NOT_EVALUATED" if status in ("ASSET_UNAVAILABLE", "INTERRUPTED")
                                       or stage == "analysis" else "INVALID"}
            write_json_atomic(state_file, state)
            raise


def main(argv=None):
    args = parse(argv)
    try:
        if args.action == "verify":
            result = verify(args.archive)
        else:
            recipe = load_recipe(args.config)
            if args.action == "plan":
                result = {**HOLD, "status": "PLANNED_ONLY", "arm": ARM, "training_updates": UPDATES,
                          "parameters": PARAMETERS, "recipe": recipe}
            elif args.action == "history-check":
                result, _ = load_reference(args.paired_archive, args.original_archive)
            else:
                paths = locations(args, recipe)
                if args.action == "status":
                    result = read_json(paths.manifest_root / "state.json")
                    validate_hold(result)
                else:
                    result = _batch(args, recipe, paths)
        print(canonical(result))
        return 3 if result.get("status") == "ASSET_UNAVAILABLE" else 0
    except (Exception, KeyboardInterrupt) as error:
        status = _status_for(error)
        print(canonical({"status": status, "detail": str(error)}), file=sys.stderr)
        return {"ASSET_UNAVAILABLE": 3, "IDENTITY_MISMATCH": 4, "UNSUPPORTED_SCHEMA": 7,
                "INTERRUPTED": 130}.get(status, 5)


if __name__ == "__main__":
    raise SystemExit(main())
