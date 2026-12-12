"""Mandatory normalized-state and readout checks. This executable accepts synthetic CPU inputs only."""
import argparse
import io
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter
import zipfile

import torch
from models.experimental.v2_ahr.model import make_model
from models.experimental.v2_ahr.online import AHROnline
from models.experimental.v2_ahr.ordered_step import OrderedCPU
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_chain04.synthetic import fixture, causal_and_domain
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from .numerical_trace import common_identity, compare, fingerprint, isolate, observe, violations
from .qualification import resources, state_stress, zero_history, math64
from .reference import SOURCES, digest, exact, freeze, decode
from .runtime import make_runtime
from .spec import ROOT

PARENT = "050eadbcb90a99d4bfa82cc84dc34135f11efa070baaf950aefddd26d4166179"
BEST = "e8b5ebac82631a2212c8dfb74e015b59af4843b07ca6d5e80dd835398bc1a3f8"
SOURCE = ("models/experimental/v2_ahr/ordered_step.py", "scripts/runtime/multidag_cl_v2_ahr/numerical_trace.py",
          "scripts/runtime/multidag_cl_v2_ahr/numerical_gate.py")
LENGTHS = ((1,), (1, 2, 3), (128, 13, 6), (384, 128, 17))
CASES = ("dev1", "dev2", "one", "short", "medium", "long")
WEIGHTS = ("initial", "synthetic_Best")
ROUTES = ("scan", "step", "fixed_x")
CRITICAL = ("normalized", "logits", "probabilities", "c1", "c2", "c3", "c4")
EXPECTED = {"initial": (7, [5, 3, 0, 305]), "synthetic_Best": (8, [7, 0, 0, 3])}


class NumericalHold(ValueError):
    """A missing or failing observation cannot certify an online path."""


def _metric(item, count, label):
    if (type(item.get("values")) is not int or item["values"] != count or count <= 0
            or type(item.get("outside")) is not int or not 0 <= item["outside"] <= count
            or any(not math.isfinite(item[k]) or item[k] < 0
                   for k in ("max_absolute", "max_tolerance_ratio", "p50", "p95", "p99"))
            or (item["outside"] == 0) != (item["max_tolerance_ratio"] <= 1)):
        raise NumericalHold(f"incomplete or inconsistent metric {label}")
    return item["outside"]


def require_native(report, targets):
    """Call on every batch, with the actual dense valid count from the bound population."""
    if type(targets) is not int or targets <= 0 or set(report) != set(ROUTES):
        raise NumericalHold("incomplete route coverage")
    reasons = []
    for route in ROUTES:
        row = report[route]
        if type(row["argmax_flips"]) is not int or row["argmax_flips"] != 0:
            reasons.append(route + ".argmax")
        errors = row["errors"]
        for key in CRITICAL:
            width = 3072 if key == "normalized" else (6 if key in ("logits", "probabilities") else 1)
            if _metric(errors[key], targets * width, key):
                reasons.append(route+"."+key)
        for key in ("normalized", "raw"):
            n = sum(_metric(errors[f"{key}_{i}"], targets*768, key) for i in range(4))
            if _metric(errors[key], targets*3072, key) != n:
                raise NumericalHold("state totals disagree")
    if reasons:
        raise NumericalHold(" | ".join(reasons))


def certify_batch(dense, adapter, inputs):
    """Use the actual candidate at both endpoints. Unknown results raise, never imply approval."""
    paths, _ = observe(dense, adapter, inputs)
    report = compare(paths)
    require_native(report, int(inputs["attention_mask"].sum()))
    return report


def _decision(report, count):
    try:
        require_native(report, count)
    except NumericalHold as exc:
        return {"status": "NUMERICAL_HOLD", "reason": str(exc)}
    return {"status": "NUMERICAL_READY"}


def archive_identity():
    parent = ROOT / "MERC-AHR-S00-01_HANDOFF.zip"
    exact(sha256_file(parent), PARENT)
    with zipfile.ZipFile(parent) as z:
        for key in SOURCES:
            exact(sha256_file(ROOT / key), digest(z.read(key)))
        with zipfile.ZipFile(io.BytesIO(z.read("evidence/synthetic_calendar.zip"))) as sub:
            result = decode(sub.read("result.json"))
            desc = decode(sub.read("descriptor.json"))
    if (result["synthetic_only"] is not True or result["experiment"]["arm"] != "AHR"
            or result["optimizer_steps"] != 210 or result["best_epoch"] != 1
            or result["checkpoints"]["best_model.pt"] != BEST or desc["binding"]["synthetic_only"] is not True
            or sys.version_info[:3] != (3, 9, 25) or str(torch.__version__) != "2.6.0+cpu"
            or torch.get_num_threads() != 1 or torch.get_default_dtype() != torch.float32):
        raise ValueError("S00-01 synthetic identity required")
    return result


def synthetic_best():
    # Fixed local fixture. Check the exact bytes to be deserialized, not a supplied path.
    path = ROOT / "tmp/MERC-AHR-S00-01/batches/s00calendar01/run/checkpoints/best_model.pt"
    if path.resolve() != path or path.is_symlink():
        raise ValueError("fixture must be a local file")
    data = path.read_bytes()
    exact(digest(data), BEST)
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if (obj["synthetic_only"] is not True or obj["epoch"] != 1 or obj["optimizer_steps"] != 7
            or obj["experiment"]["profile"] != "calendar"):
        raise ValueError("wrong synthetic checkpoint")
    return obj["model_state_dict"]


def matched(weights):
    v1, ahr = make_model("OFF").eval(), make_model("AHR").eval()
    if weights == "synthetic_Best":
        ahr.load_state_dict(synthetic_best())
        # A V1 shell on AHR-trained common tensors. No separate V1 training claim.
        v1.load_state_dict(ahr.base.state_dict())
    elif weights != "initial":
        raise ValueError("unregistered weights")
    shared = {}
    native = v1.state_dict()
    for key, item in ahr.base.state_dict().items():
        target = native[key]
        if torch.is_tensor(item):
            if not torch.equal(item, target):
                raise ValueError("unpaired common tensor")
            shared[key] = fingerprint(item)
        elif item != target:
            raise ValueError("common metadata drift")
    return v1, ahr, shared


def _sample(label, inputs, ids, interfaces, timing, *, parent=None):
    reference, runtime, before, ordered = interfaces
    targets = int(inputs["attention_mask"].sum())
    def capture(dense, adapter):
        start = perf_counter()
        data, positions = observe(dense, adapter, inputs)
        report = compare(data)
        timing.append(perf_counter()-start)
        status = _decision(report, targets)
        return data, positions, {"report": report, **status,
                                 "witnesses": violations(data, positions, ids)}
    state = {}
    def save_states(paths, key):
        route = "dense" if key == "dense" else "step"
        state[key] = {name: paths[route][name].clone() for name in ("normalized", "logits", "probabilities", "x")}

    v1, pos, baseline = capture(*reference)
    common = common_identity(v1)
    save_states(v1, "v1")
    del v1
    old, p, native = capture(runtime, before)
    save_states(old, "dense")
    save_states(old, "native")
    if common != common_identity(old) or not torch.equal(pos, p):
        raise ValueError("common native observation mismatch")
    identity = digest(json.dumps(common, sort_keys=True).encode())
    if label == "dev1":
        native["isolation"] = isolate(runtime.model, old, p, ids)
    dense_id = {k: fingerprint(v) for k, v in old["dense"].items()}
    del old
    path, cp, candidate = capture(runtime, ordered)
    save_states(path, "ordered")
    if not torch.equal(cp, pos) or dense_id != {k: fingerprint(v) for k, v in path["dense"].items()}:
        raise ValueError("original training Dense changed")
    if label == "dev1":
        candidate["tracked"] = isolate(runtime.model, path, cp, ids)["coordinates"]
    alignment = {}
    if parent is not None:
        # Same true prefix, no fill rows. A causal step cannot use the Dense batch geometry.
        full, start = parent
        for route in ("v1", "native", "ordered"):
            for key, v in state[route].items():
                if not torch.equal(v, full[route][key][start:start+targets]):
                    raise NumericalHold("Step changed with unrelated batch contents or future length")
        for key in ("normalized", "logits", "probabilities", "x"):
            a = state["dense"][key].double()
            b = full["dense"][key][start:start+targets].double()
            gap = (a-b).abs() / (2e-6 + 1e-5*(a.abs()+b.abs()))
            alignment[key] = {"step_bitwise_same": True, "reference_max_absolute": float((a-b).abs().max()),
                              "disjoint_intervals": int((gap > 1).sum()), "max_interval_ratio": float(gap.max())}
    item = {"targets": targets, "dialogues": ids, "lengths": inputs["lengths"].tolist(),
            "inputs": {k: fingerprint(v) for k, v in inputs.items()}, "paired_observations_sha256": identity,
            "common_tensors_bitwise_equal": True, "training_dense_unchanged": True,
            "v1": baseline, "native": native, "ordered": candidate, "prefix_alignment": alignment}
    return item, state


def _prefixes(inputs, ids):
    start = 0
    for i, n in enumerate(inputs["lengths"].tolist()):
        for t in range(1, n+1):
            data = {k: x[i:i+1, :t] for k, x in inputs.items() if k != "lengths"}
            data["lengths"] = inputs["lengths"].new_tensor([t])
            yield f"{ids[i]}_t{t}", data, [ids[i]], start
        start += n


def evaluate_suite(suite, choice):
    if choice not in ("native", "ordered") or set(suite["models"]) != set(WEIGHTS):
        raise NumericalHold("incomplete population")
    reasons, raw, prefix_raw = [], 0, 0
    for weights in WEIGHTS:
        batches = suite["models"][weights]["cases"]
        if set(batches) != set(CASES):
            raise NumericalHold("incomplete shape coverage")
        prefix = suite["models"][weights]["prefixes"]
        expected = {f"synthetic_dev_{i}_t{t}": t for i in range(20) for t in range(1, 3+i%2)}
        if set(prefix) != set(expected):
            raise NumericalHold("incomplete prefix coverage")
        expected.update(dict(zip(CASES, [40, 10] + [sum(ns) for ns in LENGTHS])))
        for key, item in {**batches, **prefix}.items():
            count = item["targets"]
            true_count = expected[key]
            if (count != true_count or not item["training_dense_unchanged"]
                    or not item["common_tensors_bitwise_equal"]):
                raise NumericalHold("coverage or reference mismatch")
            report = item[choice]["report"]
            if key in prefix:
                prefix_raw += report["step"]["errors"]["raw"]["outside"]
                if not all(item["prefix_alignment"][k]["step_bitwise_same"]
                           for k in ("x", "normalized", "logits", "probabilities")):
                    raise NumericalHold("changed online prefix")
            else:
                raw += report["step"]["errors"]["raw"]["outside"]
            try:
                require_native(report, count)
            except NumericalHold as exc:
                reasons.append(f"{weights}/{key}: {exc}")
    stress = suite["stress"]
    for j in range(4):
        if _metric(stress[str(j)]["normalized"], 2048*768, "stress"):
            reasons.append(f"stress/{j}")
    if any(max(item.values()) > 1e-12 for item in suite["math64"].values()):
        reasons.append("decomposition")
    for precision, bound in (("fp32", 1e-6), ("fp64", 1e-12)):
        if any(max(item.values()) > bound for item in suite["zero_history"][precision].values()):
            reasons.append(precision + " zero history")
    return {"online_qualification": "NUMERICAL_HOLD" if reasons else "NUMERICAL_READY", "blockers": reasons,
            "raw_step_outside": raw, "raw_prefix_outside": prefix_raw,
            "raw_stress_outside": sum(v["raw"]["outside"] for v in stress.values()),
            "raw_status": "WARN" if raw or prefix_raw or any(v["raw"]["outside"] for v in stress.values()) else "PASS"}


def run():
    result = archive_identity()
    source = freeze(synthetic=True)
    source["S00_02"] = {p: sha256_file(ROOT/p) for p in SOURCE}
    runtime = make_runtime("AHR", "calendar", synthetic_only=True, binding="matched_observation")
    if runtime.pairing["population"] != result["batch_pairing"]["population"]:
        raise ValueError("synthetic population changed")
    batches = list(runtime.loader("dev"))
    if runtime.pairing["dev"] != result["batch_pairing"]["dev"]:
        raise ValueError("synthetic dev order changed")
    suite = {"schema": "ahr_synthetic_numeric_v2", "source": source, "parent": PARENT, "fixture": BEST,
             "models": {}, "scope": "CPU_SYNTHETIC_ONLY", "formal_authorization": False,
             "deployment_permitted": False, "optimizer_updates": 0, "real_inputs": 0,
             "synthetic_training": "S00_01_COMMITTED_REUSED",
             "synthetic_analysis": "S00_01_PUBLISHED_REUSED",
             "timing_includes_instrumentation_seconds": []}
    for weights in WEIGHTS:
        v, m, shared = matched(weights)
        target = m.deployment()
        interfaces = ((PTrack(v), PTrack(v.deployment())), AHROnline(m), AHROnline(target), OrderedCPU(target))
        jobs = [(checked_input(b, "cpu"), list(b["dialogue_ids"])) for b in batches]
        jobs += [(fixture("cpu", lengths=ns)[0], [f"{key}_{i}" for i in range(len(ns))])
                 for key, ns in zip(CASES[2:], LENGTHS)]
        cases, prefixes = {}, {}
        for label, (inputs, names) in zip(CASES, jobs):
            item, full = _sample(label, inputs, names, interfaces, suite["timing_includes_instrumentation_seconds"])
            if label in ("dev1", "dev2"):
                for arm in ("native", "v1"):
                    observed = item[arm]["report"]["step"]["errors"]["normalized"]
                    if (observed["outside"], observed["first"]) != (EXPECTED[weights] if label == "dev1" else (0, None)):
                        raise NumericalHold("S00-01 native witness drift")
                for tag, x, ids, start in _prefixes(inputs, names):
                    prefixes[tag], _ = _sample(tag, x, ids, interfaces,
                                               suite["timing_includes_instrumentation_seconds"],
                                               parent=(full, start))
            cases[label] = item
        suite["models"][weights] = {"cases": cases, "prefixes": prefixes, "shared": shared,
                                    "domain": causal_and_domain(interfaces[-1], jobs[-2][0])}
    suite.update(stress=state_stress(), math64=math64(), zero_history=zero_history(), resources=resources())
    suite["before"] = evaluate_suite(suite, "native")
    suite["after"] = evaluate_suite(suite, "ordered")
    return suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--assess", choices=("native", "ordered"), required=True)
    args = parser.parse_args(argv)
    try:
        if not re.fullmatch("[a-z][a-z0-9_-]{0,39}", args.batch_id):
            raise ValueError("invalid batch")
        folder = ROOT / "tmp/MERC-AHR-S00-02" / args.batch_id
        if folder.resolve() != folder or folder.is_reserved():
            raise ValueError("unsafe folder")
        folder.mkdir(parents=True, exist_ok=False)
        suite = run()
        evidence = folder / "numeric.json"
        write_json_atomic(evidence, suite)
        verdict = evaluate_suite(decode(evidence.read_bytes()), args.assess)
        status = {**verdict, "route": args.assess, "scope": suite["scope"],
                  "synthetic_training": suite["synthetic_training"], "synthetic_analysis": suite["synthetic_analysis"],
                  "evidence_sha256": sha256_file(evidence), "formal_authorization": False,
                  "deployment_permitted": False}
        write_json_atomic(folder / "status.json", status)
        print(json.dumps(status))
        return 0 if status["online_qualification"] == "NUMERICAL_READY" else 2
    except Exception as exc:
        print(json.dumps({"online_qualification": "NUMERICAL_HOLD", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
