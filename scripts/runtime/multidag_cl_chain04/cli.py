"""Read-only CHAIN-04 certification and review archive commands."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import metadata
import json
from math import isclose
import os
from pathlib import Path, PurePosixPath
import platform
import re
import subprocess
import sys
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic

from .checks import difference
from .evaluate import _scores, best_predictions, efficiency
from .history import (
    ARCHIVES, DOCS, PAIRED_ARCHIVE, PROJECTION, ROOT, SEED100_ARCHIVE, SEEDS,
    archive_evidence, historical_inputs, reload_best, require,
)
from .synthetic import qualify


TASK = "MERC_CHAIN_04_INTEGRATION_CERTIFICATION_001"
SCHEMA = "merc.chain04.certificate.v1"
RULES = {**HOLD, "protocol_b": "DEFERRED", "optimizer_updates": 0}
REAL = "REAL_V100"
SYNTHETIC = "SYNTHETIC_CPU"
ARCHIVE_ONLY = "HISTORICAL_ARCHIVES_ONLY"
PROTECTED_STAGES = {"assets", "cuda_preflight", "efficiency", *(f"seed_{seed}" for seed in SEEDS)}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source_identity():
    check = subprocess.check_output([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"],
                                    cwd=ROOT, text=True, stderr=subprocess.STDOUT)
    manifest = DOCS / "SOURCE_MANIFEST.json"
    ledger = _read(manifest)
    for name, record in ledger["files"].items():
        source = (ROOT / name).resolve()
        require(source.is_relative_to(ROOT) and source.is_file(), f"source absent: {name}")
        raw = source.read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == record["sha256_lf"] and len(raw) == record["bytes_lf"],
                f"source differs: {name}")
    return {"baseline_head": ledger["baseline_head"], "source_manifest_sha256": sha256_file(manifest),
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "guard": check.splitlines()}


def _environment(device):
    cuda = device.type == "cuda"
    return {
        "platform": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
        "packages": {key: metadata.version(key) for key in ("numpy", "PyYAML", "scikit-learn", "scipy")},
        "threads": torch.get_num_threads(), "device": str(device), "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "compute_capability": list(torch.cuda.get_device_capability(device)) if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _identity(mode, device, source):
    return {"task": TASK, "schema": SCHEMA, "mode": mode, **RULES, **source,
            "environment": _environment(device)}


def _stage(directory, name, identity, run):
    path = directory / f"{name}.json"
    if path.exists():
        result = _read(path)
        require(result["identity"] == identity and result["stage"] == name
                and result["result_sha256"] == json_identity(result["result"]),
                f"stage {name} identity differs, use a new attempt directory")
        return result
    lock = directory / f".{name}.lock"
    with lock.open("x", encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        if path.exists():
            return _stage(directory, name, identity, run)
        result = {"identity": identity, "stage": name}
        try:
            details = run()
            result["status"] = "PASS" if details.get("required_pass", True) else "BLOCKED_NUMERIC"
        except Exception as exc:
            status = "ASSET_UNAVAILABLE" if isinstance(exc, FileNotFoundError) else "FAILED"
            details = {"exception": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            result["status"] = status
        result.update(result=details, result_sha256=json_identity(details), command=sys.argv)
        write_json_atomic(path, result)
        print(f"{name} {result['status']}", flush=True)
        return result
    finally:
        lock.unlink()


def _status(directory):
    stages = {}
    for path in sorted(directory.glob("*.json")):
        receipt = _read(path)
        require(receipt["stage"] == path.stem and receipt["result_sha256"] == json_identity(receipt["result"]),
                f"stage result hash differs: {path.name}")
        stages[path.stem] = receipt
    return stages


def _state(stages):
    names = set(stages)
    real = bool(names & PROTECTED_STAGES)
    required = PROTECTED_STAGES if real else {"synthetic"}
    failures = sorted(name for name, receipt in stages.items() if receipt["status"] != "PASS")
    return {"stages": {n: r["status"] for n, r in stages.items()}, "failed": failures,
            "pending": sorted(required - names),
            "state": ("BLOCKED" if failures else "INCOMPLETE" if required - names else
                      "REMOTE_CERTIFICATION_COMPLETE" if real else "LOCAL_INTEGRATION_REVIEW"),
            **RULES}


def _directory(path, *, real=False):
    path = path.resolve()
    area = ROOT / ("outputs" if real else "tmp")
    require(path.is_relative_to(area) and path != area, f"evidence directory must be inside {area}")
    if real:
        parts = path.relative_to(area).parts
        require(len(parts) == 5 and re.fullmatch(r"\d{8}", parts[0])
                and parts[1:4] == ("merc_chain04", "reports", "batches"),
                "real evidence path must be outputs/<YYYYMMDD>/merc_chain04/reports/batches/<attempt>")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _archive_evidence(args):
    _, _, runs, result = archive_evidence(args.seed100_archive, args.paired_archive)
    result.update(scope="OUTER_AND_INTERNAL_ARCHIVE_IDENTITIES_ONLY",
                  seeds={str(seed): {"best_epoch": int(r["best"]["epoch"]),
                                     "best_predictions": len(r["predictions"]),
                                     "registered_weights": r["weights"],
                                     "tape_sha256": r["tape_sha256"],
                                     "archived_updates_sha256": r["archived_update_rows_sha256"]}
                         for seed, r in runs.items()})
    return result


def _real(args, source):
    require(args.authorize_real and sys.platform.startswith("linux"),
            "real certification requires separately authorized Ubuntu execution")
    require(torch.cuda.is_available(), "real certification requires CUDA")
    device = torch.device("cuda:0")
    require("V100" in torch.cuda.get_device_name(device), "expected the V100 target")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    directory = _directory(args.out, real=True)
    identity = _identity(REAL, device, source)
    paths = (args.seed100_archive, args.paired_archive, PROJECTION)
    identity["registered_archives"] = ARCHIVES

    if args.command == "preflight":
        assets = _stage(directory, "assets", identity, lambda: historical_inputs(*paths)[3])
        if assets["status"] != "PASS":
            return 1
        cuda = _stage(directory, "cuda_preflight", identity, lambda: qualify(directory, device))
        return int(cuda["status"] != "PASS")
    stages = _status(directory)
    for name in ("assets", "cuda_preflight"):
        require(name in stages and stages[name]["status"] == "PASS" and stages[name]["identity"] == identity,
                "requires successful preflight for this attempt, source closure and environment")
    dev, tapes, runs, checked = historical_inputs(*paths)
    require(checked == stages["assets"]["result"], "real inputs differ from the preflight receipt")
    if args.command == "certify":
        def certify(seed):
            dense, deployed, weights = reload_best(seed, runs[seed], device)
            result = best_predictions(dense, deployed, dev, runs[seed], device, tapes[str(seed)])
            return {**result, "weights": weights, "historical_curve": runs[seed]["curve"],
                    "archived_update_rows_sha256": runs[seed]["archived_update_rows_sha256"]}

        statuses = [_stage(directory, f"seed_{seed}", identity, lambda: certify(seed))["status"] for seed in SEEDS]
        return int(any(status != "PASS" for status in statuses))
    require("seed_100" in stages and stages["seed_100"]["status"] == "PASS"
            and stages["seed_100"]["identity"] == identity, "efficiency requires the locked seed100 Best certificate")

    def measure():
        dense, deployed, certificate = reload_best(100, runs[100], device)
        require(certificate == stages["seed_100"]["result"]["weights"], "efficiency Best differs from certified weights")
        return efficiency(dense, deployed, dev, tapes["100"], device)

    return int(_stage(directory, "efficiency", identity, measure)["status"] != "PASS")


def _verify(archive):
    with ZipFile(archive) as package:
        names = package.namelist()
        require(len(names) == len(set(names)) and "MANIFEST.json" in names, "duplicate or missing certificate files")
        manifest = json.loads(package.read("MANIFEST.json"))
        validate_hold(manifest)
        require(manifest["schema"] == SCHEMA and manifest["task"] == TASK, "unknown certificate identity")
        require(set(names) == set(manifest["files"]) | {"MANIFEST.json"}, "certificate inventory differs")
        stages = {}
        for name, row in manifest["files"].items():
            member = PurePosixPath(name)
            require(member.parts == ("stages", member.name) and name.endswith(".json")
                    and "\\" not in name and ":" not in name, "invalid certificate member")
            raw = package.read(name)
            require(len(raw) == row["bytes"] and sha256(raw).hexdigest() == row["sha256"],
                    f"certificate hash or size differs: {name}")
            receipt = json.loads(raw)
            validate_hold(receipt["identity"])
            require(receipt["stage"] == member.stem and receipt["result_sha256"] == json_identity(receipt["result"]),
                    "invalid certificate stage or result digest")
            stages[member.stem] = receipt
        require(_state(stages) == manifest["summary"], "certificate summary differs")
        require(stages and set(stages) <= {*PROTECTED_STAGES, "synthetic", "archives"},
                "unknown or empty certificate stage inventory")
        for name, receipt in stages.items():
            expected = REAL if name in PROTECTED_STAGES else SYNTHETIC if name == "synthetic" else ARCHIVE_ONLY
            require(receipt["identity"]["mode"] == expected and receipt["identity"]["task"] == TASK
                    and all(receipt["identity"][k] == v for k, v in RULES.items()),
                    "certificate mixes scope or violates the protocol")
            if receipt["status"] == "PASS":
                require(receipt["result"].get("required_pass", True) is True, "passed receipt contains failed gate")
                if name.startswith("seed_"):
                    _verify_seed_result(name, receipt["result"])
    return {"status": "PASS", "archive": str(archive.resolve()), "bytes": archive.stat().st_size,
            "sha256": sha256_file(archive), "summary": manifest["summary"]}


def _verify_seed_result(name, result):
    rows = result["predictions"]
    require(len(rows) == len({r["utterance_id"] for r in rows}) == 980
            and len({r["dialogue_id"] for r in rows}) == 20
            and result["weights"]["seed"] == int(name.removeprefix("seed_")),
            "remote certificate Dev denominator or seed differs")
    labels = torch.tensor([r["true_label"] for r in rows])
    stored = {path: torch.tensor([r[f"{path}_logits"] for r in rows], dtype=torch.float64)
              for path in ("historical", "dense", "scan", "step")}
    reference = [r["historical_class"] for r in rows]
    for path, logits in stored.items():
        require(logits.shape == (980, 6) and logits.argmax(-1).tolist() == reference,
                f"archived certificate categories differ for {path}")
        recomputed, registered = _scores(logits, labels), result["metrics"][path]
        loss = recomputed["metrics"].pop("loss")
        expected_loss = registered["metrics"]["loss"]
        remainder = {**registered, "metrics": {k: v for k, v in registered["metrics"].items() if k != "loss"}}
        require(recomputed == remainder and isclose(loss, expected_loss, rel_tol=1e-12, abs_tol=1e-12),
                f"archived certificate metrics differ for {path}")
    for path, target in (("dense", "historical"), ("scan", "dense"), ("step", "dense")):
        require(not difference(stored[path], stored[target])["outside"],
                f"archived certificate logits exceed the original tolerance for {path}")


def _collect(directory, archive):
    stages = _status(directory)
    require(stages, "nothing to collect")
    require(archive.resolve().parent.is_relative_to(ROOT), "collection path must stay within the workspace")
    payload = {f"stages/{name}.json": (directory / f"{name}.json").read_bytes() for name in stages}
    manifest = {"schema": SCHEMA, "task": TASK, **RULES, "summary": _state(stages),
                "files": {k: {"bytes": len(v), "sha256": sha256(v).hexdigest()} for k, v in payload.items()}}
    with ZipFile(archive, mode="x", compression=ZIP_DEFLATED) as package:
        for name, raw in sorted(payload.items()):
            package.writestr(name, raw)
        package.writestr("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return _verify(archive)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("synthetic", "archive-audit", "preflight", "certify", "efficiency", "status", "collect", "verify"):
        action = actions.add_parser(name)
        if name != "verify":
            action.add_argument("--out", type=Path, required=True)
        if name in ("collect", "verify"):
            action.add_argument("--archive", type=Path, required=True)
        if name in ("archive-audit", "preflight", "certify", "efficiency"):
            action.add_argument("--seed100-archive", type=Path, default=ROOT / SEED100_ARCHIVE)
            action.add_argument("--paired-archive", type=Path, default=ROOT / PAIRED_ARCHIVE)
        if name in ("preflight", "certify", "efficiency"):
            action.add_argument("--authorize-real", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "verify":
        print(json.dumps(_verify(args.archive), ensure_ascii=True, indent=2))
        return 0
    if args.command == "status":
        print(json.dumps(_state(_status(args.out)), indent=2))
        return 0
    if args.command == "collect":
        print(json.dumps(_collect(args.out, args.archive), ensure_ascii=True, indent=2))
        return 0
    source = _source_identity()
    if args.command in ("preflight", "certify", "efficiency"):
        return _real(args, source)
    directory = _directory(args.out)
    device = torch.device("cpu")
    torch.set_num_threads(1)
    if args.command == "archive-audit":
        return int(_stage(directory, "archives", _identity(ARCHIVE_ONLY, device, source),
                          lambda: _archive_evidence(args))["status"] != "PASS")
    return int(_stage(directory, "synthetic", _identity(SYNTHETIC, device, source),
                      lambda: qualify(directory, device, training=True))["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
