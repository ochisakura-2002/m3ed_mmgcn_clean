"""One V100 qualification attempt for the approved AHR deployment fold."""
import argparse
from io import BytesIO
import json
import os
import sys

import torch

from models.experimental.v2_ahr import folded
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_v2_ahr import atomic, checked
from utils.output_paths import validate_batch_id, validate_experiment_date

from . import v100
from .folded_evidence import folded_domain, observe_folded, score_folded
from .reference import decode, digest
from .spec import ROOT

TARGET_ROOT = ROOT / "tmp/MERC-AHR-SOL-002-v100"
REPORT_SCHEMA = "ahr_v100_folded_synthetic_v1"
RESOURCE_MODE = "ahr_folded_deployment"
PARENT = {
    "date": "20261212", "batch": "ahr_readout_seed100_01",
    "head": "af6e79cf30089882868ce045ce1c50995be554cf",
    "sha256": "2d77bd2a233fab7dea20c1e4210c9dbfc020e0f523d120e408b0ed5012b553c7",
    "plan_sha": "fdf2578b5b4a86b069bf4f0099b0dd849c0d6374d08a62f1c32dbea03912d8cc",
    "sources_sha256": "81fa5ae69e03ec318f4f52b0f1be9d422d479d67056b6602886d53e4b7d4712a",
    "status": "V100_SYNTHETIC_HOLD",
}
WEIGHTS = {"initial": "synthetic_initial", "synthetic_checkpoint": "synthetic_checkpoint"}


def location(date, batch):
    return TARGET_ROOT / validate_experiment_date(date) / validate_batch_id(batch) / "qualification.json"


def parent_evidence():
    from .target_receipt import location as original_location, summarize

    path = original_location(PARENT["date"], PARENT["batch"])
    checked(path.relative_to(ROOT))
    summary = summarize(path, PARENT["sha256"], PARENT["date"], PARENT["batch"])
    if (any(summary.get(key) != value for key, value in PARENT.items())
            or any(row["numerical"] != "PASS" for row in summary["arms"].values())
            or summary["resources"] != "HOLD" or summary["raw_status"] != "WARN"
            or summary["step_p95_ratios"] != [1.2588044728314696, 1.242444020241966, 1.2469176782276885]):
        raise ValueError("unfolded V100 parent evidence differs from the approved HOLD")
    raw = path.read_bytes()
    if digest(raw) != PARENT["sha256"]:
        raise ValueError("unfolded parent changed during read")
    return decode(raw)


def make_artifact(source, label, checkpoint_sha=None):
    if label == "initial":
        stream = BytesIO()
        torch.save({k: v.cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in source.state_dict().items()}, stream)
        checkpoint_sha = digest(stream.getvalue())
    raw, metadata = folded.convert(source, checkpoint_sha256=checkpoint_sha, source_scope=WEIGHTS[label])
    return raw, {"sha256": digest(raw), "identity": metadata}


def evaluate(device, environment, binding, args, directory, parent):
    checkpoint, provenance = v100.synthetic_checkpoint()
    if provenance != parent["checkpoint_provenance"]:
        raise ValueError("synthetic checkpoint differs from the unfolded V100 parent")
    report = {"scope": "V100_FOLDED_SYNTHETIC_ONLY", "environment": environment,
              "atol": v100.ATOL, "rtol": v100.RTOL, "cpu_status": "NUMERICAL_HOLD",
              "real_inputs": 0, "real_updates": 0, "checkpoint_provenance": provenance,
              "frozen": binding["frozen"], "models": {}, "source_sha256": binding["sources"],
              "head": binding["head"], "plan_sha": binding["plan_sha"], "batch": args.batch_id,
              "date": args.experiment_date, "numeric_settings": v100.configure_online(),
              "schema": REPORT_SCHEMA, "parent": PARENT,
              "folded_layout": {"parameters": folded.PARAMETERS, "matrix_mac": folded.MATRIX_MAC,
                                "main_state_bytes": folded.STATE_BYTES}}
    inputs = v100.jobs(device)
    blockers, raw_outside = [], 0
    for label, state in (("initial", None), ("synthetic_checkpoint", checkpoint)):
        interfaces, identity = v100.models_for(device, state)
        if identity != parent["models"][label]["identity"]:
            raise ValueError("common V1/AHR or anchor weights differ from the unfolded V100 parent")
        reference = interfaces["AHR"][0]
        raw, seal = make_artifact(reference.candidate, label, provenance["serialized_sha256"])
        artifact = directory / f"{label}.folded.pt"
        with artifact.open("xb") as stream:
            stream.write(raw)
        online = folded.load(artifact.read_bytes(), expected_sha256=seal["sha256"],
                             expected_identity=seal["identity"], device=device)
        row = report["models"][label] = {"identity": identity, "artifact": seal, "arms": {}}
        # Drop the unfolded AHR deployment copy. The independently held training tree is the oracle.
        interfaces["AHR"] = reference, online
        for arm, (dense, deploy) in interfaces.items():
            instruments = {"observe": observe_folded, "score": score_folded, "domain": folded_domain} if arm == "AHR" else {}
            row["arms"][arm], failures, count = v100.evaluate_arm(label, arm, dense, deploy, inputs, **instruments)
            blockers.extend(failures)
            raw_outside += count
        if label == "synthetic_checkpoint":
            # Both measured deployed models use the exact checkpoint already checked above.
            # Release diagnostic trees before measuring. The separate B16 probe still uses the native train tree.
            timing = {arm: (None, interfaces[arm][1]) for arm in ("OFF", "AHR")}
            del interfaces, reference, dense, deploy
            report["resources"] = v100.resource_probe(timing, device, mode=RESOURCE_MODE)
            report["resources"]["timed_weights"] = timing_identity(row)
    report.update(numerical="NUMERICAL_HOLD" if blockers else "NUMERICAL_READY", blockers=blockers,
                  raw_status="WARN" if raw_outside else "PASS", raw_outside=raw_outside,
                  resource_status="PASS" if report["resources"]["passed"] else "HOLD",
                  formal_best_online="REMOTE_REQUIRED")
    return report


def timing_identity(row):
    return {"AHR": row["artifact"]["sha256"], "OFF": folded.identity(row["identity"]["shared"])}


def attempt_identity(date, batch, head, plan_sha):
    return {"date": date, "batch": batch, "head": head, "plan_sha": plan_sha,
            "parent_sha256": PARENT["sha256"], "algorithm": folded.ALGORITHM}


def reserve_attempt(directory, binding, args):
    """A started attempt consumes the single approved fold, including interrupted runs."""
    attempt = TARGET_ROOT / "attempt.json"
    checked(attempt.relative_to(ROOT))
    if directory.exists():
        raise FileExistsError("folded batch namespace already exists")
    TARGET_ROOT.mkdir(parents=True, exist_ok=True)
    record = attempt_identity(args.experiment_date, args.batch_id, binding["head"], binding["plan_sha"])
    with attempt.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    directory.mkdir(parents=True, exist_ok=False)


def main(argv=None):
    from .target_receipt import summarize_folded

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--target-synthetic", action="store_true")
    mode.add_argument("--summary", action="store_true")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--experiment-date", required=True)
    parser.add_argument("--approved-head", required=True)
    parser.add_argument("--receipt-sha")
    args = parser.parse_args(argv)
    try:
        evidence = location(args.experiment_date, args.batch_id)
        directory = evidence.parent
        checked(directory.relative_to(ROOT))
        if args.batch_id == PARENT["batch"]:
            raise ValueError("folded qualification requires a new batch ID")
        if args.target_synthetic:
            if args.receipt_sha:
                raise ValueError("--receipt-sha only applies to summary")
            from scripts.workflows.benchmarks import run_merc_ahr_protocol_a as workflow

            device, env = v100.target_environment()
            args.synthetic, args.arm = False, "AHR"
            batch = workflow.plan(args)
            bind = workflow.binding(args, batch, workflow.paths_for(args, args.arm).run_root)
            parent = parent_evidence()
            if bind["head"] == parent["head"]:
                raise ValueError("folded qualification requires newly authenticated source HEAD")
            lock = v100.TARGET_ROOT / ".gpu.lock"
            with batch_lock(lock):
                reserve_attempt(directory, bind, args)
                try:
                    atomic(evidence, evaluate(device, env, bind, args, directory, parent))
                except BaseException as exc:
                    atomic(directory / "failure.json", {"status": "HOLD", "detail": str(exc), "type": type(exc).__name__})
                    raise
            args.receipt_sha = digest(evidence.read_bytes())
        summary = summarize_folded(evidence, args.receipt_sha or "", args.experiment_date, args.batch_id)
        if summary["head"] != args.approved_head:
            raise ValueError("approved HEAD differs from the folded target receipt")
        print(json.dumps(summary, allow_nan=False))
        return 2 if summary["status"] == "V100_FOLDED_SYNTHETIC_HOLD" else 0
    except (Exception, KeyboardInterrupt) as exc:
        print(json.dumps({"status": "V100_FOLDED_SYNTHETIC_HOLD", "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
