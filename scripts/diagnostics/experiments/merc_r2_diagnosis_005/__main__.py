"""Plan, certify, run once, and collect the versioned Protocol B probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import scipy
import torch

from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as V1_CONFIG
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_protocol_b.protocol import CONFIG as B_CONFIG, HOLD_RECORD, seal, unseal
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths

from . import CONFIG, DOCS, GROUP, LABELS, ROOT, SESSIONS, contract
from .analysis import adjudicate, diagnostics, needs_sensitivity, summarize
from .assets import AssetHold, authenticate_assets, bind_population, train_population
from .probe import encode_population, fit_branch, raw_blocks, single_thread, thread_certificate

ENTRY = "scripts.diagnostics.experiments.merc_r2_diagnosis_005"
TESTS = Path("tests/experiments/test_merc_r2_diagnosis_005.py")
SCIENTIFIC_DOCS = ("03_PAIRED_PROBE_PROTOCOL.md", "04_POPULATION_LEAKAGE_PROVENANCE.md",
                   "05_BUDGET_AND_DECISION.md")
FILES = {"preflight.json", "identity.json", "oof.json", "solver_records.json", "fit_receipts.json",
         "analysis.json", "verdict.json"}


def read_json(path):
    return json.loads(path.read_bytes())


def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args], cwd=ROOT, text=True).strip()


def source_identity(cfg, approved_head):
    if not sys.platform.startswith("linux"):
        raise ValueError("real preflight and run require the registered Ubuntu MULTIDAG worktree")
    head = git("rev-parse", "HEAD")
    if head != approved_head:
        raise ValueError("current HEAD differs from the manually approved implementation HEAD")
    subprocess.run(["git", "merge-base", "--is-ancestor", cfg["approved_base"], head], cwd=ROOT, check=True)
    gate = subprocess.check_output([sys.executable, "-B", "scripts/dev/check_workstream.py", "multidag"],
                                   cwd=ROOT, text=True)
    if "WORKSTREAM_CHECK=PASS" not in gate:
        raise ValueError("MULTIDAG workstream guard did not pass")
    task_code = Path(*ENTRY.split("."))
    files = source_hashes(ROOT, [ROOT / path for path in (
        CONFIG, B_CONFIG, V1_CONFIG, CONFIG_DIR / "fold_identities.json", Path("scripts/dev/check_workstream.py"),
        *(DOCS / name for name in SCIENTIFIC_DOCS), *[p.relative_to(ROOT) for p in (ROOT / task_code).glob("*.py")],
    )])
    frozen = [p for p in files if not p.startswith((task_code.as_posix() + "/", DOCS.as_posix() + "/"))
              and p != CONFIG.as_posix()]
    frozen_model = "models/multidag_cl"
    if (set(git("ls-files", "--", *files).splitlines()) != set(files)
            or git("diff", "--name-only", "HEAD", "--", *files, frozen_model)
            or git("diff", "--name-only", cfg["approved_base"], head, "--", *frozen, frozen_model)):
        raise ValueError("implementation sources must be tracked and clean; reused dependencies must match the approved base")
    return {"head": head, "base": cfg["approved_base"], "files_sha256": files,
            "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__,
                        "threads": thread_certificate()}}


def resources(path):
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    mount = Path("/sys/fs/cgroup")
    v2 = next((line.split(":", 2)[2].lstrip("/") for line in Path("/proc/self/cgroup").read_text().splitlines()
               if line.startswith("0::")), None)
    if v2 is not None:
        group = mount / v2
        while group == mount or mount in group.parents:
            limit, used = group / "memory.max", group / "memory.current"
            if limit.is_file() and used.is_file():
                maximum = limit.read_text().strip()
                if maximum != "max":
                    available = min(available, int(maximum) - int(used.read_text()))
            if group == mount:
                break
            group = group.parent
    disk = shutil.disk_usage(path).free
    if available < 2 * 1024**3 or disk < 64 * 1024**2:
        raise ValueError(f"CPU resource gate failed, available memory={available}, free output disk={disk}")
    return {"available_ram_bytes": available, "free_disk_bytes": disk, "device": "cpu", "threads": 1}


def binding(cfg, source, historical, data, budgets, batch_id):
    return {"task": cfg["task"], "schema": cfg["schema"], "mode": "synthetic" if data.synthetic else "formal",
            "batch_id": batch_id, "source": source, "protocol_b_archive_sha256": historical.archive_sha256,
            "budget_lock_sha256": historical.records["budget_lock"]["sha256"], "projection": data.certificate,
            "population_sha256": json_identity(data.rows), "folds": budgets, "labels": list(LABELS),
            "research_sha256": cfg["research_sha256"], **HOLD_RECORD}


def preflight(binding_record, data, resource_record):
    return seal({"status": "PASS", "binding": binding_record, "resources": resource_record,
                 "rows": len(data.rows), "dialogues": len(data.items), "real_encoder_forwards": 0,
                 "real_probe_solves": 0, "v1_optimizer_updates": 0, "original_dev_population_used": False, **HOLD_RECORD})


def check_preflight(record, bound, provided):
    unseal(record)
    if (record["sha256"] != provided or record["binding"] != bound or record["status"] != "PASS"
            or record["real_encoder_forwards"] != 0 or record["real_probe_solves"] != 0
            or record["v1_optimizer_updates"] != 0 or record["original_dev_population_used"] is not False):
        raise ValueError("run requires approval of the exact successful preflight receipt for these assets and sources")


def paths(args):
    return resolve_output_paths(output_base=ROOT / "outputs", experiment_date=args.date,
                                experiment_group=GROUP, run_id=args.batch_id, batch_id=args.batch_id)


def archive_path(output):
    return output.analysis_root.parent / (output.analysis_root.name + ".zip")


def publish(path, record):
    if path.exists():
        if read_json(path) != record:
            raise ValueError(f"immutable output conflicts: {path}")
    else:
        write_json_atomic(path, record)


def certify(args, cfg, output):
    with single_thread():
        source = source_identity(cfg, args.approved_head)
        historical = authenticate_assets(args.archive, args.run_dir, cfg)
        data = train_population(args.projection, cfg["projection"]["sha256"])
        full, budgets = bind_population(historical, data, cfg["protocol_b"]["step"])
        bound = binding(cfg, source, historical, data, budgets, args.batch_id)
        available = resources(output.manifest_root)
    return data, historical, full, bound, available


def sealed_fit(fitted, results, phase):
    return seal({"branch": phase, "solver_records_sha256": json_identity([r for r in results if r["branch"] == phase]),
                 "unscored_logits_sha256": {
                     arm: sha256(np.asarray(x, dtype="<f8", order="C").tobytes()).hexdigest()
                     for arm, x in fitted.items() if arm != "FULL"}})


def run_once(run_root, data, historical, full, receipt, cfg):
    """An owned batch has no automatic retries, including after a failed solve."""
    bound = receipt["binding"]
    if run_root.exists():
        raise ValueError(f"batch already owns a run directory: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)
    write_json_atomic(run_root / "preflight.json", receipt)
    results, fit_receipts, phases, score_sets = [], {}, {}, {}
    stage = "private_export"
    started = perf_counter()

    def record_result(record):
        results.append(record)
        write_json_atomic(run_root / "solver_records.json", results)

    try:
        with single_thread():
            thread_certificate()
            raw, visible = raw_blocks(data)
            private = {s: encode_population(historical.folds[s]["model"], data, visible) for s in SESSIONS}
            for branch in cfg["lambda"]:
                stage = branch + "_fits"
                fitted, coverage = fit_branch(data, raw, private, visible, branch, cfg, record_result)
                fit_receipts[branch] = sealed_fit(fitted, results, branch)
                write_json_atomic(run_root / "fit_receipts.json", fit_receipts)
                # Each branch's unscored logits are sealed before any OOF scoring.
                stage = branch + "_scoring"
                score_sets[branch] = {**fitted, "FULL": full}
                phases[branch] = summarize(data.rows, score_sets[branch], visible, cfg)
                if branch == "primary" and not needs_sensitivity(diagnostics(phases[branch], cfg["thresholds_pp"])):
                    break
        del private, raw
        stage = "result_publication"
        thresholds = {branch: diagnostics(report, cfg["thresholds_pp"]) for branch, report in phases.items()}
        verdict = adjudicate(thresholds["primary"], thresholds.get("sensitivity"))
        oof = []
        for i, row in enumerate(data.rows):
            fold = bound["folds"][row["session"]]
            oof.append({**row, "outer_fold": row["session"], "role_sha256": fold["role_sha256"],
                        "checkpoint_sha256": fold["checkpoint_sha256"], "step": fold["step"],
                        "availability_a_v_t": visible[i].tolist(),
                        "branches": {branch: {arm: {"logits": x[i].tolist(), "predicted": int(x[i].argmax())}
                                              for arm, x in scores.items()} for branch, scores in score_sets.items()}})
        verdict_record = {"assessment": thresholds, "verdict": verdict}
        peak_rss = None
        if sys.platform.startswith("linux"):
            import resource
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        identity = seal({"binding": bound, "preflight_sha256": receipt["sha256"], "contract": cfg,
                         "private_encoded_rows": len(SESSIONS) * len(data.rows),
                         "private_encoded_dialogues": len(SESSIONS) * len(data.items), "availability": coverage,
                         "payload_sha256": {name: json_identity(value) for name, value in (
                             ("oof", oof), ("solver_records", results), ("fit_receipts", fit_receipts),
                             ("analysis", phases), ("verdict", verdict_record))},
                         "solver_calls": len(results), "v1_optimizer_updates": 0,
                         "seconds": perf_counter() - started, "peak_rss_bytes": peak_rss,
                         "original_dev_population_used": False, **HOLD_RECORD})
        for name, record in (("identity", identity), ("oof", oof), ("analysis", phases),
                             ("verdict", verdict_record)):
            write_json_atomic(run_root / f"{name}.json", record)
        return {"preflight_sha256": receipt["sha256"], "result_sha256": identity["sha256"],
                "solver_calls": len(results), "oof_turns": len(oof), "verdict": verdict["status"]}
    except Exception as exc:
        write_json_atomic(run_root / "run_failure.json", seal({
            "stage": stage, "status": "HOLD", "reason": str(exc), "solver_calls": len(results),
            "preflight_sha256": receipt["sha256"], **HOLD_RECORD}))
        raise


def digest_lines(files):
    return "".join(f"{sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)).encode("ascii")


def verify_report(files, cfg):
    if set(files) != FILES:
        raise ValueError("incomplete result file set")
    records = {name.removesuffix(".json"): json.loads(raw) for name, raw in files.items()}
    pre, result = records["preflight"], records["identity"]
    bound = result["binding"]
    check_preflight(pre, bound, result["preflight_sha256"])
    unseal(result)
    if (any(value.get(k) != v or type(value[k]) is not type(v)
            for value in (pre, result, bound) for k, v in HOLD_RECORD.items())
            or result["contract"] != cfg or bound["labels"] != list(LABELS)
            or bound["mode"] not in ("formal", "synthetic") or set(bound["folds"]) != set(SESSIONS)
            or result["v1_optimizer_updates"] != 0 or result["original_dev_population_used"] is not False):
        raise ValueError("result source, label or HOLD identity mismatch")
    if bound["mode"] == "formal" and (
            bound["protocol_b_archive_sha256"] != cfg["protocol_b"]["sha256"]
            or bound["projection"]["provenance_sha256"] != cfg["projection"]["sha256"]["train_dev_provenance.json"]
            or any(fold["step"] != cfg["protocol_b"]["step"] for fold in bound["folds"].values())):
        raise ValueError("result is not bound to the approved historical assets")
    oof = records["oof"]
    phase_names = set(records["analysis"])
    if phase_names not in ({"primary"}, {"primary", "sensitivity"}):
        raise ValueError("invalid set of registered fit branches")
    coordinate_fields = {"outer_fold", "role_sha256", "checkpoint_sha256", "step", "availability_a_v_t", "branches"}
    rows, visibility, scores = [], [], {branch: {} for branch in phase_names}
    for row in oof:
        session = row["session"]
        expected = bound["folds"][session]
        rows.append({k: v for k, v in row.items() if k not in coordinate_fields})
        availability = row["availability_a_v_t"]
        if (row["outer_fold"] != session or session != row["dialogue_id"][:5]
                or any(row[k] != expected[k] for k in ("role_sha256", "checkpoint_sha256", "step"))
                or set(row["branches"]) != phase_names or len(availability) != 3
                or any(type(x) is not bool for x in availability)):
            raise ValueError("OOF row does not bind to the correct fold or Model input")
        visibility.append(availability)
        for branch, made in row["branches"].items():
            if set(made) != set(cfg["arms"]) | {"FULL"}:
                raise ValueError("OOF arm coverage mismatch")
            for arm, record in made.items():
                if len(record["logits"]) != len(LABELS) or record["predicted"] != int(np.argmax(record["logits"])):
                    raise ValueError("invalid OOF label order or prediction")
                scores[branch].setdefault(arm, []).append(record["logits"])
        if "sensitivity" in phase_names and row["branches"]["primary"]["FULL"] != row["branches"]["sensitivity"]["FULL"]:
            raise ValueError("historical FULL changed between capacity branches")
    dialogues = len({r["dialogue_id"] for r in rows})
    if (json_identity(rows) != bound["population_sha256"] or len(rows) != pre["rows"] or dialogues != pre["dialogues"]
            or result["private_encoded_rows"] != 4 * len(rows) or result["private_encoded_dialogues"] != 4 * dialogues
            or (bound["mode"] == "formal" and (len(rows), dialogues) != (4830, 100))):
        raise ValueError("OOF population differs from the preflight")
    logs = records["solver_records"]
    expected = {(branch, session, arm) for branch in phase_names for session in SESSIONS for arm in cfg["arms"]}
    if (len(logs) != len(expected) or result["solver_calls"] != len(logs)
            or {(r["branch"], r["session"], r["arm"]) for r in logs} != expected):
        raise ValueError("invalid solver count or fold/arm coverage")
    for r in logs:
        dimension = sum(cfg["block_dimensions"][block] for block in cfg["arms"][r["arm"]])
        observations = sum(row["session"] == r["session"] for row in rows)
        if (r["success"] is not True or r["optimizer_success"] is not True or r["status"] != 0
                or not np.isfinite(r["objective"]) or not 0 <= r["gradient_inf"] <= cfg["gradient_limit"]
                or not 1 <= r["evaluations"] <= cfg["solver"]["maxfun"]
                or not 0 <= r["iterations"] <= cfg["solver"]["maxiter"]
                or not np.isfinite(r["weight_l2_norm"]) or r["weight_l2_norm"] < 0
                or r["lambda"] != cfg["lambda"][r["branch"]] or r["parameters"] != len(LABELS) * dimension + 5
                or r["evaluation_rows"] != observations or r["fit_rows"] != len(rows) - observations):
            raise ValueError("invalid fixed-budget Logistic solver record")
    assessments = {}
    stored_fits = records["fit_receipts"]
    if set(stored_fits) != phase_names:
        raise ValueError("incomplete fit receipts")
    for branch, arms in scores.items():
        logits = {arm: np.array(x) for arm, x in arms.items()}
        if stored_fits[branch] != sealed_fit(logits, logs, branch):
            raise ValueError("OOF logits or solver logs differ from the unscored fit seal")
        report = summarize(rows, logits, np.array(visibility), cfg)
        if json_identity(report) != json_identity(records["analysis"][branch]):
            raise ValueError("archived statistics or paired bootstrap differ from the OOF replay")
        assessments[branch] = diagnostics(report, cfg["thresholds_pp"])
    verdict = adjudicate(assessments["primary"], assessments.get("sensitivity"))
    if records["verdict"] != {"assessment": assessments, "verdict": verdict}:
        raise ValueError("archived hypothesis assessment differs from preregistered gate replay")
    if result["payload_sha256"] != {name: json_identity(records[name]) for name in records
                                    if name not in ("identity", "preflight")}:
        raise ValueError("result seal differs from the archived payload")
    return {"status": "PASS", "mode": bound["mode"], "result_sha256": result["sha256"],
            "preflight_sha256": pre["sha256"], "oof_turns": len(rows), "solver_calls": len(logs),
            "verdict": verdict["status"], "hypotheses_supported": verdict["supported"]}


def verify(path, cfg):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        stream.seek(0)
        with ZipFile(stream) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != FILES | {"SHA256SUMS"}:
                raise ValueError("unexpected or duplicate result archive members")
            files = {name: archive.read(name) for name in FILES}
            if archive.read("SHA256SUMS") != digest_lines(files):
                raise ValueError("result archive checksum mismatch")
    return {**verify_report(files, cfg), "archive_sha256": digest.hexdigest()}


def collect(run_root, destination, cfg):
    if (run_root / "run_failure.json").exists():
        raise ValueError(f"failed run has evidence at {run_root / 'run_failure.json'}")
    files = {name: (run_root / name).read_bytes() for name in FILES}
    info = verify_report(files, cfg)
    if destination.exists():
        existing = verify(destination, cfg)
        if existing["result_sha256"] != info["result_sha256"]:
            raise ValueError("existing archive belongs to a different result")
        return existing
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name("." + destination.name + "." + uuid4().hex[:8])
    with ZipFile(staging, mode="x", compression=ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
        archive.writestr("SHA256SUMS", digest_lines(files))
    verified = verify(staging, cfg)
    staging.rename(destination)
    return verified


def parser(cfg):
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("plan")
    assets = actions.add_parser("asset-check")
    synthetic = actions.add_parser("synthetic-check")
    synthetic.add_argument("--junit", type=Path)
    for action in ("real-preflight", "run", "collect"):
        command = actions.add_parser(action)
        command.add_argument("--date", required=True)
        command.add_argument("--batch-id", required=True)
        if action != "collect":
            command.add_argument("--approved-head", required=True)
            command.add_argument("--projection", type=Path, default=Path(cfg["projection"]["directory"]))
        if action == "run":
            command.add_argument("--preflight-sha", required=True)
            command.add_argument("--authorize-real-probe", required=True, action="store_true")
        if action != "collect":
            command.add_argument("--archive", type=Path, default=Path(cfg["protocol_b"]["archive"]))
            command.add_argument("--run-dir", type=Path, default=Path(cfg["protocol_b"]["run_dir"]))
    assets.add_argument("--archive", type=Path, default=Path(cfg["protocol_b"]["archive"]))
    assets.add_argument("--run-dir", type=Path, default=Path(cfg["protocol_b"]["run_dir"]))
    assets.add_argument("--projection", type=Path, default=Path(cfg["projection"]["directory"]))
    actions.add_parser("verify").add_argument("archive", type=Path)
    return cli


def dispatch(args, cfg):
    action = args.action
    if action == "plan":
        return {"contract": cfg, "sessions": list(SESSIONS), "train": {"rows": 4830, "dialogues": 100},
                "solver_cap": 32, "real_run": "SEPARATE_AUTHORIZATION_REQUIRED", **HOLD_RECORD}
    if action == "synthetic-check":
        cmd = [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", str(TESTS)]
        if args.junit:
            cmd += ["--junitxml", str(args.junit)]
        result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        if result.returncode:
            raise ValueError(result.stdout + result.stderr)
        return {"status": "PASS", "mode": "synthetic", "pytest": result.stdout.splitlines()[-1],
                "evidence_sha256": sha256_file(args.junit) if args.junit else None, **HOLD_RECORD}
    if action == "asset-check":
        failures = []
        with single_thread():
            try:
                history = authenticate_assets(args.archive, args.run_dir, cfg)
            except AssetHold as exc:
                failures.extend(exc.failures)
            for name, digest in cfg["projection"]["sha256"].items():
                path = args.projection / name
                if not path.is_file() or sha256_file(path) != digest:
                    failures.append({"asset": str(path), "expected_sha256": digest, "reason": "missing or SHA256 mismatch"})
        if failures:
            raise AssetHold(failures)
        return {"status": "PASS", "archive_sha256": history.archive_sha256,
                "outer_checkpoints": {s: v["complete"]["checkpoints"][str(cfg["protocol_b"]["step"])]
                                      for s, v in history.folds.items()}, **HOLD_RECORD}
    if action == "verify":
        return verify(args.archive, cfg)
    output = paths(args)
    if action == "collect" and not output.manifest_root.is_dir():
        raise ValueError("unknown batch")
    if action in ("real-preflight", "run") and not sys.platform.startswith("linux"):
        raise ValueError("real preflight and run require the registered Ubuntu MULTIDAG worktree")
    output.manifest_root.mkdir(parents=True, exist_ok=True)
    with batch_lock(output.manifest_root / "operation.lock"):
        if action == "collect":
            destination = archive_path(output)
            return {**collect(output.run_root, destination, cfg), "archive": str(destination.relative_to(ROOT))}
        receipt_path = output.manifest_root / "preflight.json"
        if action == "run" and (output.run_root.exists() or not receipt_path.is_file()):
            raise ValueError("run already attempted or no preflight receipt in this batch")
        try:
            data, historical, full, bound, available = certify(args, cfg, output)
            if action == "real-preflight":
                receipt = read_json(receipt_path) if receipt_path.exists() else preflight(bound, data, available)
                check_preflight(receipt, bound, receipt["sha256"])
                publish(receipt_path, receipt)
                return {"status": "PASS", "preflight_sha256": receipt["sha256"],
                        "receipt_file_sha256": sha256_file(receipt_path), "rows": receipt["rows"],
                        "dialogues": receipt["dialogues"], "real_encoder_forwards": 0, "real_probe_solves": 0,
                        **HOLD_RECORD}
            receipt = read_json(receipt_path)
            check_preflight(receipt, bound, args.preflight_sha)
            return run_once(output.run_root, data, historical, full, receipt, cfg)
        except Exception as exc:
            failure = output.manifest_root / f"{action}_failure_{uuid4().hex[:8]}.json"
            write_json_atomic(failure, seal(error_payload(exc)))
            details = f"{exc}. Evidence: {failure.relative_to(ROOT)}"
            if isinstance(exc, AssetHold):
                exc.args = (details,)
                raise
            raise ValueError(details) from exc


def error_payload(exc):
    return {"status": "HOLD", "reason": str(exc),
            "failures": exc.failures if isinstance(exc, AssetHold) else [], **HOLD_RECORD}


def main(argv=None):
    try:
        cfg = contract()
        args = parser(cfg).parse_args(argv)
        result = dispatch(args, cfg)
    except Exception as exc:
        print(json.dumps(error_payload(exc), ensure_ascii=True, allow_nan=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
