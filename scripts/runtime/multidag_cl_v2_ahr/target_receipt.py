"""Replay the V100 qualification gates and bind them to an approved batch."""
from math import isfinite

from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from utils.output_paths import validate_batch_id, validate_experiment_date

from .qualification import latency_ratios
from .reference import decode, digest, exact
from .v100 import ARMS, ATOL, RTOL, TARGET_ROOT

REGULAR_TARGETS = {"dev1": 40, "dev2": 10, "one": 1, "short": 6, "medium": 147, "long": 529}
REGULAR = set(REGULAR_TARGETS)
PREFIXES = {f"dev{1 + i // 16}/{i % 16}/{n}" for i in range(20) for n in range(1, 3 + i % 2)}
ONLINE_SETTINGS = {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
                   "cudnn_deterministic": True, "cudnn_benchmark": False, "deterministic_algorithms": True}
GIB = 1 << 30


def location(date, batch):
    return TARGET_ROOT / validate_experiment_date(date) / validate_batch_id(batch) / "qualification.json"


def _metric(row):
    maximum = row["max_tolerance_ratio"]
    if (type(row["values"]) is not int or type(row["outside"]) is not int
            or not 0 <= row["outside"] <= row["values"] or row["values"] <= 0
            or not isfinite(maximum) or maximum < 0 or (maximum > 1) != (row["outside"] > 0)):
        raise ValueError("malformed V100 numeric metric")
    return row["outside"], maximum


def _score(item, arm, *, folded_ahr=False):
    if set(item["regular"]) != REGULAR or set(item["prefixes"]) != PREFIXES or set(item["stress"]) != set("0123"):
        raise ValueError("incomplete V100 native coverage")
    required = {"U", "logits", "probabilities", *(f"{key}{i}" for key in ("c", "H", "M") for i in range(1, 5)),
                *(f"normalized_{i}" for i in range(4))}
    if arm != "OFF":
        required.update(("C", "anchor_logits", "difference", "increment"))
    if folded_ahr:
        required.update(("a_U", "a_C"))
    native = ("scan", "step")
    worst = {key: 0. for key in ("logits", "probabilities", "normalized")}
    if folded_ahr:
        worst.update(a_U=0., a_C=0.)
    raw, flips, blocked = 0, 0, False
    batches = [(REGULAR_TARGETS[key], value) for key, value in item["regular"].items()]
    batches.extend((int(key.rsplit("/", 1)[-1]), value) for key, value in item["prefixes"].items())
    widths = {"U": 1920, "C": 1920, "logits": 6, "probabilities": 6, "anchor_logits": 6,
              "increment": 6, "difference": 300, **{f"c{i}": 1 for i in range(1, 5)},
              **{f"{key}{i}": 768 for key in ("H", "M") for i in range(1, 5)},
              **{f"normalized_{i}": 768 for i in range(4)}}
    widths.update(a_U=300, a_C=300)
    for count, paths in batches:
        if set(paths) != (set(native) if folded_ahr else {*native, "fixed_x"}):
            raise ValueError("V100 Dense/Scan/Step or diagnostic coverage missing")
        for path, row in paths.items():
            errors = row["errors"]
            if folded_ahr:
                diagnostics = row["diagnostic_errors"]
                if set(diagnostics) != {"U", "C"} or diagnostics.keys() & errors.keys():
                    raise ValueError("folded reconstruction evidence differs")
                errors = {**errors, **diagnostics}
            if any(errors[f"raw_{i}"]["values"] != count * 768 for i in range(4)):
                raise ValueError("V100 raw cumulative sample count differs")
            if row["raw_outside"] != sum(_metric(errors[f"raw_{i}"])[0] for i in range(4)):
                raise ValueError("V100 raw cumulative total differs")
            raw += row["raw_outside"]
            if path in native:
                if any(errors[key]["values"] != count * widths[key] for key in required):
                    raise ValueError("V100 native comparison sample count differs")
                if type(row["argmax_flips"]) is not int or row["argmax_flips"] < 0:
                    raise ValueError("invalid V100 Argmax flip count")
                expected = sorted(key for key in required if _metric(errors[key])[0])
                if sorted(row["blockers"]) != sorted(expected + (["argmax"] if row["argmax_flips"] else [])):
                    raise ValueError("V100 route verdict does not reproduce")
                blocked |= bool(expected or row["argmax_flips"])
                flips += row["argmax_flips"]
                for key in worst:
                    ratios = [_metric(errors[f"normalized_{i}"])[1] for i in range(4)] if key == "normalized" else [_metric(errors[key])[1]]
                    worst[key] = max(worst[key], *ratios)
    for level in item["stress"].values():
        raw += _metric(level["raw"])[0]
        count, ratio = _metric(level["normalized"])
        if (level["normalized"]["values"] != 2048 * 2 * 384
                or folded_ahr and level["raw"]["values"] != 2048 * 2 * 384):
            raise ValueError("incomplete 2048-turn V100 state stress")
        blocked |= bool(count)
        worst["normalized"] = max(worst["normalized"], ratio)
    domain = item["domain"]
    domain_pass = (domain.get("interleaved_dialogues") == 2 and domain.get("state_immutable") is True
                   and domain.get("reset") is True and bool(domain.get("rejections")))
    if folded_ahr:
        domain_pass = (domain_pass and domain.get("zero_history_later_turn") is True
                       and domain.get("session_binding") is True
                       and {"wrong_stream", "wrong_deployment", "repeated_sequence"} <= set(domain["rejections"]))
    return {"passed": not blocked and domain_pass, "max_ratios": worst, "argmax_flips": flips, "raw_outside": raw}


def summarize(path, expected_sha, date, batch):
    raw = path.read_bytes()
    exact(digest(raw), expected_sha)
    report = decode(raw)
    return _summarize(report, expected_sha, date, batch, folded_report=False)


def _summarize(report, expected_sha, date, batch, *, folded_report):
    if folded_report:
        from .folded_target import REPORT_SCHEMA, RESOURCE_MODE
        schema, scope = REPORT_SCHEMA, "V100_FOLDED_SYNTHETIC_ONLY"
    else:
        schema, scope, RESOURCE_MODE = "ahr_v100_synthetic_v2", "V100_SYNTHETIC_ONLY", "unfolded_native"
    if (report["schema"] != schema or report["scope"] != scope
            or report["date"] != date or report["batch"] != batch
            or (report["atol"], report["rtol"]) != (ATOL, RTOL) or report["numeric_settings"] != ONLINE_SETTINGS
            or report["cpu_status"] != "NUMERICAL_HOLD" or report["real_inputs"] != 0 or report["real_updates"] != 0
            or set(report["models"]) != {"initial", "synthetic_checkpoint"} or report["frozen"]["raw_pass"] is not True):
        raise ValueError("V100 target report identity, scope or batch differs")
    for run in report["models"].values():
        if set(run["arms"]) != set(ARMS):
            raise ValueError("incomplete V100 arm qualification")

    # Full details remain with the target report. Recompute the strict decision for the brief receipt.
    arms, raw_outside = {}, 0
    for arm in ARMS:
        weights = {name: _score(model["arms"][arm], arm, folded_ahr=folded_report and arm == "AHR")
                   for name, model in report["models"].items()}
        blocked = any(row[1] == arm for row in report["blockers"])
        arm_raw = sum(x["raw_outside"] for x in weights.values())
        raw_outside += arm_raw
        arms[arm] = {"numerical": "PASS" if all(x["passed"] for x in weights.values()) and not blocked else "HOLD",
                     "weights": weights, "raw_outside": arm_raw}
    numeric = all(r["numerical"] == "PASS" for r in arms.values())
    if (raw_outside != report["raw_outside"] or report["raw_status"] != ("WARN" if raw_outside else "PASS")
            or report["numerical"] != ("NUMERICAL_READY" if numeric else "NUMERICAL_HOLD")):
        raise ValueError("V100 numeric and raw-WARN summaries do not reproduce")
    resources = report["resources"]
    pairs = [(r["order"], r["arms"]["OFF"]["turn_seconds"], r["arms"]["AHR"]["turn_seconds"])
             for r in resources["reports"]]
    ratios, latency_pass = latency_ratios(pairs)
    if (resources["shape"] != [1, 128] or resources["warmup"] != 20 or resources["repeats"] != 100
            or resources["mode"] != RESOURCE_MODE or resources["ratios"] != ratios
            or resources["matched_latency_pass"] is not latency_pass
            or set(resources["B16_L128_training_memory"]) != set(ARMS)):
        raise ValueError("V100 resource measurement identity differs")
    for arm in ARMS:
        row = resources["B16_L128_training_memory"][arm]
        if (row["optimizer_updates"] != 0 or row["shape"] != [16, 128] or row["finite_gradients"] is not True
                or set(row["denominators"].values()) != {2048}
                or not row["forward_backward_seconds"] > 0 or not isfinite(row["forward_backward_seconds"])
                or row["required_free_bytes"] - row["free_before_bytes"] != GIB - row["headroom_lower_bound_bytes"]):
            raise ValueError("V100 B16 L128 resource evidence differs")
        arms[arm]["resource"] = {k: row[k] for k in ("headroom_lower_bound_bytes", "required_free_bytes",
                                                     "forward_backward_seconds")}
    headroom = all(r["resource"]["headroom_lower_bound_bytes"] >= GIB for r in arms.values())
    passed = headroom and latency_pass
    if (resources["headroom_pass"] is not headroom or resources["passed"] is not passed
            or report["resource_status"] != ("PASS" if passed else "HOLD")):
        raise ValueError("V100 resource verdict does not reproduce")
    stem = "V100_FOLDED_SYNTHETIC" if folded_report else "V100_SYNTHETIC"
    status = stem + "_HOLD"
    if numeric and passed:
        status = stem + ("_RAW_REVIEW" if raw_outside else "_PASS")
    return {"status": status, "sha256": expected_sha, "head": report["head"], "batch": batch, "date": date,
            "plan_sha": report["plan_sha"], "sources_sha256": json_identity(report["source_sha256"]),
            "environment": report["environment"], "arms": arms, "step_p95_ratios": ratios,
            "raw_status": report["raw_status"], "resources": report["resource_status"],
            "cpu_status": report["cpu_status"], "formal_best_online": "REMOTE_REQUIRED"}


def summarize_folded(path, expected_sha, date, batch):
    from models.experimental.v2_ahr import folded
    from scripts.workflows.benchmarks.run_merc_v2_ahr import checked
    from .folded_target import (PARENT, REPORT_SCHEMA, TARGET_ROOT as FOLDED_ROOT, WEIGHTS,
                                attempt_identity, parent_evidence, timing_identity)
    from .spec import ROOT

    checked(path.relative_to(ROOT))
    raw = path.read_bytes()
    exact(digest(raw), expected_sha)
    report = decode(raw)
    if report.get("schema") != REPORT_SCHEMA:
        raise ValueError("a folded V100 receipt is required")
    attempt = FOLDED_ROOT / "attempt.json"
    checked(attempt.relative_to(ROOT))
    if decode(attempt.read_bytes()) != attempt_identity(date, batch, report["head"], report["plan_sha"]):
        raise ValueError("folded V100 attempt identity differs")
    parent = parent_evidence()
    layout = {"parameters": folded.PARAMETERS, "matrix_mac": folded.MATRIX_MAC,
              "main_state_bytes": folded.STATE_BYTES}
    if (report["parent"] != PARENT or report["head"] == PARENT["head"] or batch == PARENT["batch"]
            or report["folded_layout"] != layout or report["checkpoint_provenance"] != parent["checkpoint_provenance"]
            or set(report["models"]) != set(WEIGHTS)):
        raise ValueError("folded V100 parent, candidate or source checkpoint differs")
    for label, scope in WEIGHTS.items():
        row = report["models"][label]
        seal = row["artifact"]
        metadata = seal["identity"]
        folded.validate_identity(metadata)
        if (set(seal) != {"sha256", "identity"} or row["identity"] != parent["models"][label]["identity"]
                or metadata["seed"] != 100 or metadata["source_scope"] != scope
                or (label == "synthetic_checkpoint"
                    and metadata["checkpoint_sha256"] != parent["checkpoint_provenance"]["serialized_sha256"])):
            raise ValueError("folded artifact source snapshot differs")
        artifact = path.with_name(f"{label}.folded.pt")
        checked(artifact.relative_to(ROOT))
        folded.load(artifact.read_bytes(), expected_sha256=seal["sha256"], expected_identity=metadata)
    if report["resources"]["timed_weights"] != timing_identity(report["models"]["synthetic_checkpoint"]):
        raise ValueError("folded V100 timing weights differ")
    for group in report["resources"]["reports"]:
        for item in group["arms"].values():
            if item["state"]["sums"] != folded.STATE_BYTES or item["state"]["support"] != 0:
                raise ValueError("folded target timing state differs")
    receipt = _summarize(report, expected_sha, date, batch, folded_report=True)
    return {**receipt, "schema": folded.SCHEMA, "parent_sha256": PARENT["sha256"],
            "artifacts": {label: row["artifact"] for label, row in report["models"].items()}}


def certify(args, binding, environment, accept_raw_warning):
    date, batch = args.experiment_date, args.batch_id
    folded_gate = binding.get("deployment_gate")
    if folded_gate is not None:
        from models.experimental.v2_ahr.folded import SCHEMA
        from .folded_target import location as folded_location
        if folded_gate != SCHEMA:
            raise ValueError("unknown approved deployment schema")
        receipt = summarize_folded(folded_location(date, batch), args.target_receipt_sha or "", date, batch)
        stem = "V100_FOLDED_SYNTHETIC"
    else:
        receipt = summarize(location(date, batch), args.target_receipt_sha or "", date, batch)
        stem = "V100_SYNTHETIC"
    if (receipt["head"] != binding["head"] or receipt["plan_sha"] != binding["plan_sha"]
            or receipt["sources_sha256"] != json_identity(binding["sources"])
            or json_identity(receipt["environment"]) != json_identity(environment)):
        raise ValueError("V100 receipt HEAD, sources, plan or live environment differs")
    if receipt["status"] not in (stem + "_PASS", stem + "_RAW_REVIEW"):
        raise ValueError("target V100 numerical or resource gate did not pass")
    if receipt["status"] == stem + "_RAW_REVIEW" and accept_raw_warning is not True:
        raise ValueError("target raw cumulative WARN requires explicit reviewer acknowledgement")
    return receipt
