"""Qualify one committed seed100 Best against native paths and registered V1."""
from statistics import median
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.v2_ahr import folded
from scripts.runtime.multidag_cl_chain04.checks import load_verified, step_rows
from scripts.runtime.multidag_cl_chain04.history import archive_evidence, reload_best
from scripts.runtime.multidag_cl_chain04.synthetic import causal_and_domain, fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

from .protocol_a import prepare
from .folded_evidence import folded_domain, observe_folded, score_folded
from .qualification import latency_ratios, stats
from .reference import decode, digest, exact
from .v100 import ATOL, RTOL, adapter, configure_online, latency, observe_native, prefixes, score_paths, stress


def row_key(row):
    return tuple(row[key] for key in ("utterance_id", "dialogue_id", "position", "speaker", "true_label"))


def dev_jobs(dev, tape, device):
    samples = {row["dialogue_id"]: row for row in dev}
    groups = tape["dev"]["1"]
    order = [did for group in groups for did in group["dialogue_ids"]]
    if len(order) != len(dev) or len(samples) != len(dev) or set(order) != set(samples):
        raise ValueError("Best online requires the exact ordered Dev tape")
    jobs = []
    for group in groups:
        batch = collate([samples[did] for did in group["dialogue_ids"]])
        if int(batch["lengths"].sum()) != group["valid_targets"]:
            raise ValueError("Dev tape target count differs")
        keys = [(uid, did, t, int(batch["speaker_ids_int"][b, t]), int(batch["labels"][b, t]))
                for b, (did, uids) in enumerate(zip(batch["dialogue_ids"], batch["utterance_ids"]))
                for t, uid in enumerate(uids)]
        exact(json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"]))), group["sha256"])
        jobs.append((checked_input(batch, device), keys))
    return jobs


@torch.inference_mode()
def qualify_dev(interfaces, jobs, predictions, *, local=False, folded_ahr=False, budget_check=None):
    dense, online = interfaces
    expected = {row_key(row): row for row in predictions}
    if len(expected) != len(predictions):
        raise ValueError("duplicate committed Best Dev identity")
    checks, blockers, raw = [], [], 0
    observe, score = (observe_folded, score_folded) if folded_ahr else (observe_native, score_paths)
    for number, (inputs, keys) in enumerate(jobs, 1):
        if budget_check is not None:
            budget_check()
        paths = observe(dense, online, inputs)
        if len(keys) != len(paths["dense"]["logits"]) or any(key not in expected for key in keys):
            raise ValueError("committed Best differs from the Dev tape population")
        reference = [expected.pop(key) for key in keys]
        native = score(paths)
        raw += sum(r["raw_outside"] for r in native.values())
        for route in ("scan", "step"):
            if native[route]["blockers"]:
                blockers.append([number, route, native[route]["blockers"]])
        comparison = {}
        for field in ("logits", "probabilities"):
            actual = paths["dense"][field]
            archived = actual.new_tensor([row[field] for row in reference], dtype=torch.float64)
            comparison[field] = stats(actual, archived)
            if comparison[field]["outside"]:
                blockers.append([number, "committed_dense", field])
        if paths["dense"]["logits"].argmax(-1).tolist() != [row["predicted_label"] for row in reference]:
            blockers.append([number, "committed_dense", "argmax"])
        if local and any(torch.count_nonzero(paths[route]["increment"]) for route in ("dense", "scan", "step")):
            blockers.append([number, "LOCAL", "history_increment"])
        # True single-dialogue prefixes at a fixed interior cut. Native Step
        # is independently matched for every turn of the complete Dev tape.
        starts = [0]
        lengths = inputs["lengths"].tolist()
        for length in lengths:
            starts.append(starts[-1] + length)
        prefix_checks = []
        for b, length, prefix in prefixes(inputs):
            if length != max(1, lengths[b] // 2):
                continue
            count = length
            prefix_logits = (online.scan(**prefix) if folded_ahr else dense.dense(**prefix)).logits_ta[0]
            base = paths["dense"]["logits"][starts[b]:starts[b]+count]
            difference = stats(prefix_logits, base)
            flips = int((prefix_logits.argmax(-1) != base.argmax(-1)).sum())
            if difference["outside"] or flips:
                blockers.append([number, "causal_dense_prefix", b])
            prefix_checks.append({"dialogue": b, "length": count, "argmax_flips": flips, **difference})
        checks.append({"batch": number, "targets": len(keys), "native": native,
                       "committed_dense": comparison, "prefix": prefix_checks})
    if expected:
        raise ValueError("unvisited committed Best Dev targets")
    return {"batches": checks, "targets": len(predictions), "blockers": blockers,
            "raw_outside": raw, "numerical": "HOLD" if blockers else "PASS"}


@torch.inference_mode()
def _b16(interfaces, inputs, device, budget_check):
    results = {}
    for route, interface in zip(("dense", "scan"), interfaces):
        call = getattr(interface, route)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        call(**inputs)
        for _ in range(20):
            budget_check()
            call(**inputs)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(100):
            budget_check()
            start = perf_counter()
            call(**inputs)
            torch.cuda.synchronize(device)
            times.append(perf_counter() - start)
        results[route] = {"seconds": times, "p50": median(times), "p95": sorted(times)[94],
                          "targets_per_second": 100 * int(inputs["lengths"].sum()) / sum(times),
                          "allocated": torch.cuda.max_memory_allocated(device),
                          "reserved": torch.cuda.max_memory_reserved(device)}
    return results


def measure_resources(candidate, v1, jobs, device, arm, budget_check):
    if not jobs or jobs[0][0]["attention_mask"].size(0) != 16:
        return {"status": "REMOTE_REQUIRED", "reason": "registered natural Dev timings require the canonical B16 batch"}
    streams = [turns for inputs, _ in jobs for turns in step_rows(inputs)]
    if len(streams) != 20 or sum(map(len, streams)) != 980:
        return {"status": "REMOTE_REQUIRED", "reason": "registered natural Dev timing cohort is incomplete"}
    modes = {"OFF": v1, arm: candidate}
    groups = []
    for order in ("AB", "BA", "AB"):
        measured = {}
        for name in (("OFF", arm) if order == "AB" else (arm, "OFF")):
            model = modes[name]
            measured[name] = {"synthetic_step": latency(model[1], device, budget_check=budget_check),
                              "natural_dev_step": latency(model[1], device, streams=streams, budget_check=budget_check),
                              "canonical_b16_dev": _b16(model, jobs[0][0], device, budget_check)}
        groups.append({"order": order, "arms": measured})
    ratios = {}
    for scope, n in (("synthetic_step", 12800), ("natural_dev_step", 980)):
        series = [(row["order"], row["arms"]["OFF"][scope]["turn_seconds"], row["arms"][arm][scope]["turn_seconds"])
                  for row in groups]
        ratios[scope], _ = latency_ratios(series, n=n)
    passed = arm != "AHR" or all(r <= 1.25 for values in ratios.values() for r in values)
    return {"status": "PASS" if passed else "HOLD", "groups": groups, "step_p95_ratios": ratios,
            "matched_latency_policy": "AHR_1.25" if arm == "AHR" else "SCIENTIFIC_CONTROL_DESCRIPTIVE",
            "scope": "device_resident_FP32_features_to_logits", "natural_dev_cohort": [20, 980]}


def convert_best(model, checkpoint_sha, artifact, device):
    """Called with the validated committed native Best. Publish and reload its deployment bytes."""
    raw, metadata = folded.convert(model, checkpoint_sha256=checkpoint_sha, source_scope="formal_best")
    sha = digest(raw)
    with artifact.open("xb") as stream:
        stream.write(raw)
    online = folded.load(artifact.read_bytes(), expected_sha256=sha, expected_identity=metadata, device=device)
    return online, {"sha256": sha, "identity": metadata, "file": artifact.name}


def certify_best(args, bind, desc, result, run, tape, environment, budget_check, *, folded_artifact=None):
    """Enter only after the distinct externally approved Best action and result SHA."""
    require_fold = args.arm == "AHR" and bind.get("deployment_gate") == folded.SCHEMA
    if require_fold != (folded_artifact is not None):
        raise ValueError("Best conversion path must match the approved deployment schema")
    recipe = desc["recipe"]
    exact(json_identity(recipe["runtime"]["data_identity"]), args.data_sha or "")
    exact(result["checkpoints"]["best_model.pt"], args.best_sha or "")
    runtime, actual_tape, cert = prepare(bind, args, verify_weights=False)
    budget_check()
    if (json_identity(actual_tape) != json_identity(tape) or runtime.identity != recipe["runtime"]
            or any(json_identity(cert[k]) != json_identity(desc["certificate"][k]) for k in cert)):
        raise ValueError("Best runtime, historical inputs or sampler differ from the approved preflight")
    seed = bind["config"]["seed"]
    start = perf_counter()
    state = load_verified(run / "checkpoints/best_model.pt", args.best_sha)
    runtime.validate_checkpoint(state)
    if state["epoch"] != result["best_epoch"] or state["synthetic_only"] is not False:
        raise ValueError("Best epoch or formal checkpoint scope differs")
    model = runtime.model
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model.eval()
    artifact = None
    if folded_artifact is not None:
        deployment, artifact = convert_best(model, args.best_sha, folded_artifact, runtime.device)
    else:
        deployment = adapter(model.deployment())
    candidate = adapter(model), deployment
    torch.cuda.synchronize(runtime.device)
    candidate_load = perf_counter() - start
    _, _, runs, _ = archive_evidence(args.original_archive, args.paired_archive)
    budget_check()
    start = perf_counter()
    v1_dense, v1_online, v1_cert = reload_best(seed, runs[seed], runtime.device)
    torch.cuda.synchronize(runtime.device)
    v1_load = perf_counter() - start
    expected_v1 = desc["certificate"]["weight_certificates"][str(seed)]
    if any(v1_cert[k] != expected_v1[k] for k in ("training", "deployment", "files", "best_epoch", "selector")):
        raise ValueError("V1 Best identity differs from the registered preflight")
    settings = configure_online()
    jobs = dev_jobs(runtime.dataset("dev"), tape, runtime.device)
    if sum(len(keys) for _, keys in jobs) != 980:
        raise ValueError("formal Best qualification requires all 980 certified Dev targets")
    arms = {
        args.arm: qualify_dev(candidate, jobs, result["Best"]["predictions"], local=args.arm == "LOCAL",
                             folded_ahr=artifact is not None, budget_check=budget_check),
        "OFF": qualify_dev((v1_dense, v1_online), jobs, runs[seed]["predictions"], budget_check=budget_check),
    }
    for name, pair in ((args.arm, candidate), ("OFF", (v1_dense, v1_online))):
        budget_check()
        try:
            domain = folded_domain if name == args.arm and artifact is not None else causal_and_domain
            arms[name]["domain"] = domain(pair[1], fixture(runtime.device)[0])
        except (ValueError, AssertionError) as exc:
            arms[name]["domain"] = {"status": "HOLD", "reason": str(exc)}
            arms[name]["numerical"] = "HOLD"
    if artifact is not None:
        budget_check()
        item = arms["AHR"]
        item["stress"] = stress(deployment)
        item["raw_outside"] += sum(row["raw"]["outside"] for row in item["stress"].values())
        if any(row["normalized"]["outside"] for row in item["stress"].values()):
            item["numerical"] = "HOLD"
            item["blockers"].append(["folded", "2048_state_stress"])
    raw = sum(item["raw_outside"] for item in arms.values())
    try:
        resource = measure_resources(candidate, (v1_dense, v1_online), jobs, runtime.device, args.arm, budget_check)
    except (TimeoutError, torch.cuda.OutOfMemoryError) as exc:
        resource = {"status": "HOLD", "reason": str(exc), "type": type(exc).__name__}
    passed = all(item["numerical"] == "PASS" for item in arms.values()) and resource["status"] == "PASS"
    status = "BEST_ONLINE_HOLD"
    if resource["status"] == "REMOTE_REQUIRED" and all(item["numerical"] == "PASS" for item in arms.values()):
        status = "REMOTE_REQUIRED"
    elif passed:
        status = "BEST_ONLINE_RAW_REVIEW" if raw else "BEST_ONLINE_PASS"
    return {"status": status, "scope": "FORMAL_BEST_DEV_ONLY", "arm": args.arm, "seed": seed,
            "batch": args.batch_id, "date": args.experiment_date, "run": bind["run"], "head": bind["head"],
            "sources_sha256": json_identity(bind["sources"]), "environment": environment, "numeric_settings": settings,
            "preflight_sha": args.preflight_sha, "target_receipt_sha": args.target_receipt_sha,
            "result_sha": args.result_sha, "data_sha": args.data_sha, "best_sha": args.best_sha,
            "best_epoch": result["best_epoch"], "v1_best_sha": v1_cert["files"]["best_model.pt"]["sha256"],
            "weights_load_seconds": {args.arm: candidate_load, "OFF": v1_load}, "optimizer_updates": 0,
            "criteria": {"atol": ATOL, "rtol": RTOL, "main_state_bytes": 12288},
            "raw_status": "WARN" if raw else "PASS", "raw_outside": raw,
            "mechanism": "NO_HISTORY_INCREMENT" if args.arm == "LOCAL" else "FROZEN_READOUT",
            "arms": arms, "resources": resource, "scientific_decision": "OUTSIDE_ONLINE_QUALIFICATION",
            **({"folded_artifact": artifact} if artifact is not None else {})}


def load_qualified_best(receipt_bytes, artifact_bytes, *, receipt_sha, head, best_sha,
                        device="cpu", accept_raw_warning=False):
    """Consumer entry point for the externally reviewed Best online receipt and artifact."""
    exact(digest(receipt_bytes), receipt_sha)
    review = decode(receipt_bytes)
    if (review["scope"] != "FORMAL_BEST_DEV_ONLY" or review["arm"] != "AHR"
            or review["head"] != head or review["best_sha"] != best_sha
            or review["resources"]["status"] != "PASS"
            or any(review["arms"][arm]["numerical"] != "PASS" for arm in ("AHR", "OFF"))
            or review["status"] not in ("BEST_ONLINE_PASS", "BEST_ONLINE_RAW_REVIEW")
            or review["status"] == "BEST_ONLINE_RAW_REVIEW" and accept_raw_warning is not True):
        raise ValueError("Best deployment requires a passing externally reviewed online receipt")
    seal = review["folded_artifact"]
    metadata = seal["identity"]
    if (metadata.get("source_scope") != "formal_best" or metadata.get("seed") != review["seed"]
            or metadata.get("checkpoint_sha256") != best_sha):
        raise ValueError("folded Best artifact does not match the qualified native checkpoint")
    return folded.load(artifact_bytes, expected_sha256=seal["sha256"], expected_identity=metadata, device=device)
