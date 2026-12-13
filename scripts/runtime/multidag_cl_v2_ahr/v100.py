"""Independent native V100 qualification. Every feature and weight fixture is synthetic."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import io
import json
from math import ceil
import os
import platform
from statistics import median
import sys
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.v2_ahr.model import MODES, make_model
from models.experimental.v2_ahr.online import AHROnline
from scripts.runtime.multidag_cl_chain04.checks import snapshot_identity, step_rows
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_chain04.synthetic import causal_and_domain, fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks.run_original_dev_alignment import environment_details

from .numerical_trace import batch_fields, complete, fingerprint, state_fields, sums_of
from .qualification import latency_ratios, resources, stats
from .reference import digest
from .runtime import synthetic
from .spec import ROOT

ARMS = ("OFF", *MODES)
SHAPES = ((1,), (1, 2, 3), (128, 13, 6), (384, 128, 17))
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
ATOL, RTOL = 1e-6, 1e-5
RESOURCE_LENGTHS = (128,) * 16
TARGET_ROOT = ROOT / "tmp/MERC-AHR-SOL-001-v100"


def target_environment():
    if (not sys.platform.startswith("linux") or sys.version_info[:3] != (3, 9, 25)
            or torch.__version__ != "2.6.0+cu118" or torch.version.cuda != "11.8"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
            or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
            or any(key in os.environ for key in THREAD_VARIABLES)):
        raise ValueError("require Ubuntu/Python3.9.25/Torch2.6.0+cu118 and the registered GPU/process environment")
    torch.set_num_threads(24)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("require exactly one visible CUDA device")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    if ("V100-PCIE-16GB" not in gpu.name or not (15 << 30) <= gpu.total_memory < (17 << 30)
            or torch.get_default_dtype() != torch.float32 or torch.get_num_threads() != 24):
        raise ValueError("wrong GPU, dtype or Torch thread count")
    driver = environment_details("cuda")
    if not driver["gpu_driver"] or driver["gpu_driver"] == "UNKNOWN":
        raise ValueError("V100 driver identity is unavailable")
    return device, {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
                    "cuda": torch.version.cuda, "gpu": gpu.name, "total_bytes": gpu.total_memory,
                    "host": platform.node(), "capability": list(torch.cuda.get_device_capability(device)),
                    "device_uuid": str(getattr(gpu, "uuid", "")),
                    "threads": torch.get_num_threads(), "dtype": "float32",
                    "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                    "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                    **driver}


def configure_online():
    """Called only by online qualification processes. Preserve the historical training flags elsewhere."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return {"cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def adapter(model):
    return PTrack(model) if not hasattr(model, "base") else AHROnline(model)


@contextmanager
def readout_hooks(interface):
    records, handles = defaultdict(list), []
    model = interface.model
    def hook(layer, name, *, input_value=False):
        def record(_module, args, output):
            records[name].append((args[0] if input_value else output).detach())
        handles.append(layer.register_forward_hook(record))
    hook(model.classifier[0], "input", input_value=True)
    hook(model.classifier[3], "hidden")
    hook(model.classifier[4], "delta", input_value=True)
    if hasattr(interface, "candidate"):
        hook(interface.candidate.anchor, "anchor")
    try:
        yield records
    finally:
        for h in handles:
            h.remove()


def readouts(rows, interface, valid=None):
    count = 1 if valid is not None else len(rows["delta"])
    def select(values):
        if len(values) != count:
            raise ValueError("readout call signature differs")
        return values[0][valid] if valid is not None else torch.stack(values)
    if not hasattr(interface, "candidate"):
        return {"U": select(rows["input"]), "BU": select(rows["hidden"])}
    a, b = (select(rows["hidden"][i::2]) for i in range(2))
    u, c = (select(rows["input"][i::2]) for i in range(2))
    delta = select(rows["delta"])
    mode = interface.candidate.mode
    expected = {"AHR": a - b, "SKIP": a, "LOCAL": torch.zeros_like(a)}[mode]
    if not torch.equal(delta, expected):
        raise ValueError("native paired hidden/Dropout value differs")
    return {"U": u, "C": c, "BU": a, "BC": b, "difference": delta,
            "anchor_logits": select(rows["anchor"]) + interface.model.classifier[5].bias}


@torch.inference_mode()
def observe_native(dense, online, inputs):
    valid = inputs["attention_mask"]
    positions = valid.nonzero()
    t = positions[:, 1].double() + 1
    paths, metadata = {}, {}
    for name, interface in (("dense", dense), ("scan", online)):
        with readout_hooks(interface) as hooks:
            out, view = getattr(interface, name)(**inputs, observe=True)
        if not torch.equal(view.valid, valid) or torch.count_nonzero(out.logits_ta[~valid]):
            raise ValueError("native mask/padding differs")
        values = {**batch_fields(view), **readouts(hooks, interface, valid)}
        if name == "dense":
            reference = view
            if not torch.equal(out.h_ta[valid], values["U"]):
                raise ValueError("Dense trace is not the training-tree representation")
        paths[name] = complete(values, out.logits_ta[valid], sums_of(view), t)
        metadata[name] = {k: getattr(view, k)[valid] for k in ("history_speaker_seen", "history_block_available")}
    projected = online.dense(**inputs)
    if not torch.equal(projected.logits_ta[valid], paths["dense"]["logits"]):
        raise ValueError("deployed Dense differs from the original training tree")
    turns = step_rows(inputs)
    stepped, fixed = [], []
    with readout_hooks(online) as hooks:
        for dialogue in turns:
            state = online.initial_state(track_support=True)
            for turn in dialogue:
                logits, state, view = online.step(state, **turn, observe=True)
                if state.storage_bytes()["sums"] != 12288:
                    raise ValueError("native state size differs")
                stepped.append((logits, state.sums, view))
    def get(k):
        return torch.stack([getattr(row[2], k) for row in stepped])
    values = state_fields(*(get(k) for k in ("h0", "speaker_slot", "track_states", "strict_history",
                                            "current_coeff", "availability")))
    values.update(readouts(hooks, online))
    paths["step"] = complete(values, torch.stack([r[0] for r in stepped]),
                             torch.stack([r[1] for r in stepped]), t)
    for name in ("scan", "step"):
        for key, value in metadata["dense"].items():
            actual = get(key) if name == "step" else metadata[name][key]
            if not torch.equal(actual, value):
                raise ValueError("causal support differs")
        for key in ("slot", "availability"):
            if not torch.equal(paths[name][key], paths["dense"][key]):
                raise ValueError("speaker slots or availability differ")
    # Fixed x is an observation-only control after native Step.
    for b, dialogue in enumerate(turns):
        state = online.initial_state()
        speakers = []
        for j, turn in enumerate(dialogue):
            if turn["speaker_id"] not in speakers:
                speakers.append(turn["speaker_id"])
            slot = int(reference.speaker_slot[b, j])
            row = online._step_h0(state, reference.h0[b, j], slot, observe=True)
            fixed.append(row)
            state = type(state)(row[1], j + 1, tuple(speakers))
    y, sums, mixed, hist, diag = [torch.stack(col) for col in zip(*fixed)]
    ref = paths["dense"]
    paths["fixed_x"] = complete(state_fields(ref["x"], ref["slot"], mixed, hist, diag, ref["availability"]), y, sums, t)
    for row in paths.values():
        if "anchor_logits" in row:
            row["increment"] = row["logits"] - row["anchor_logits"]
    return paths


def score_paths(paths, *, routes=("scan", "step", "fixed_x"), extra_required=()):
    ref, result = paths["dense"], {}
    for route in routes:
        value = paths[route]
        errors = {key: stats(actual, ref[key]) for key, actual in value.items()
                  if key not in ("raw", "normalized")}
        for key in ("raw", "normalized"):
            for i in range(4):
                errors[f"{key}_{i}"] = stats(value[key][:, i], ref[key][:, i])
        flips = int((value["logits"].argmax(-1) != ref["logits"].argmax(-1)).sum())
        required = {"U", "C", "anchor_logits", "difference", "increment", "logits", "probabilities", *extra_required,
                    *(f"{key}{i}" for key in ("c", "H", "M") for i in range(1, 5)),
                    *(f"normalized_{i}" for i in range(4))}
        failures = [key for key, row in errors.items() if row["outside"] and key in required]
        result[route] = {"errors": errors, "argmax_flips": flips,
                         "blockers": failures + (["argmax"] if flips else []),
                         "raw_outside": sum(errors[f"raw_{i}"]["outside"] for i in range(4))}
    return result


@torch.inference_mode()
def stress(online, n=2048):
    state = online.initial_state()
    target = state.sums.double()
    vectors = torch.randn(n, 384, generator=torch.Generator().manual_seed(113)).to(state.sums.device)
    actual, reference = [], []
    for i, x in enumerate(vectors, 1):
        slot = (i - 1) % 2
        logits, sums = online._step_h0(state, x, slot)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite state-stress output")
        state = type(state)(sums, i, (0,) if i == 1 else (0, 1))
        start = torch.zeros_like(target[0])
        start[slot] = x
        writes = [start]
        for level in range(3):
            writes.append((target[level] + writes[-1]) / i + .1 * start)
        target = target + torch.stack(writes)
        reference.append(target)
        actual.append(sums)
    actual, reference = torch.stack(actual).double(), torch.stack(reference)
    t = torch.arange(1, n + 1, device=actual.device, dtype=actual.dtype)[:, None, None]
    return {str(j): {"raw": stats(actual[:, j], reference[:, j]),
                     "normalized": stats(actual[:, j] / t, reference[:, j] / t)} for j in range(4)}


def synthetic_checkpoint():
    """One ephemeral AHR CPU update with fixed synthetic input. Never imports an S00 weight file."""
    batch, labels = fixture(torch.device("cpu"), lengths=(1, 2, 3), seed=17931)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(100)
        model = make_model("AHR").train()
        out = model(**batch)
        ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
        losses, _ = objectives(out, labels, ce)
        optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["learning_rate"],
                                     betas=tuple(TRAINING["betas"]), eps=TRAINING["eps"],
                                     weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])
        losses["objective"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    raw = buffer.getvalue()
    return torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu"), {
        "scope": "synthetic_one_update_AHR_CPU", "seed": 100, "feature_seed": 17931, "lengths": [1, 2, 3],
        "optimizer_updates": 1, "serialized_sha256": digest(raw)}


def models_for(device, checkpoint=None):
    models = {arm: make_model(arm).to(device).eval() for arm in ARMS}
    off = models["OFF"]
    if checkpoint is not None:
        models["AHR"].load_state_dict(checkpoint)
        off.load_state_dict(models["AHR"].base.state_dict(), strict=True)
        for arm in ("SKIP", "LOCAL"):
            model = models[arm]
            model.load_state_dict({**checkpoint, "_extra_state": model.get_extra_state()})
    shared = snapshot_identity(off.state_dict())
    anchor = fingerprint(models["AHR"].anchor.weight)
    for arm in MODES:
        m = models[arm]
        if snapshot_identity(m.base.state_dict()) != shared or fingerprint(m.anchor.weight) != anchor:
            raise ValueError("common tensors or private initialization differ across arms")
    return {arm: (adapter(m), adapter(m.deployment())) for arm, m in models.items()}, {
        "shared": shared, "anchor_sha256": anchor}


def jobs(device):
    dev = synthetic("dev", 20)
    regular = {f"dev{i + 1}": checked_input(collate([dev[j] for j in range(start, min(start + 16, 20))]), device)
               for i, start in enumerate((0, 16))}
    # Preserve the original two Dev batch geometries and legal prefix population.
    for name, lengths in zip(("one", "short", "medium", "long"), SHAPES):
        regular[name] = fixture(device, lengths=lengths)[0]
    return regular


def prefixes(inputs):
    for b, length in enumerate(inputs["lengths"].tolist()):
        for n in range(1, length + 1):
            yield b, n, {**{key: value[b:b+1, :n] for key, value in inputs.items() if key != "lengths"},
                         "lengths": inputs["lengths"].new_tensor([n])}


@torch.inference_mode()
def latency(online, device, *, streams=None, budget_check=None):
    natural = streams is not None
    if streams is None:
        streams = step_rows(fixture(device, lengths=(128,))[0])
    torch.cuda.empty_cache()
    free_before, total = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    persistent = online.initial_state().storage_bytes()
    cold_first_turn = None
    # Synthetic warmup is separate from the one natural-cohort replay in each timing group.
    warmup_streams = step_rows(fixture(device, lengths=(128,))[0]) if natural else streams
    for i in range(121 if not natural else 22):
        if budget_check is not None:
            budget_check()
        for turns in warmup_streams if i <= 20 else streams:
            state = online.initial_state()
            for turn in turns:
                torch.cuda.synchronize(device)
                tick = perf_counter()
                _, state = online.step(state, **turn)
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - tick
                if cold_first_turn is None:
                    cold_first_turn = elapsed
                if i > 20:
                    samples.append(elapsed)
    ordered = sorted(samples)
    return {"turn_seconds": samples, "p50": median(samples), "cold_first_turn": cold_first_turn,
            "p95": ordered[ceil(.95 * len(samples))-1], "state": persistent,
            "turns_per_second": len(samples) / sum(samples),
            "allocated": torch.cuda.max_memory_allocated(device), "reserved": torch.cuda.max_memory_reserved(device),
            "device_free_before": free_before, "device_total": total}


def training_memory(device, *, lengths=RESOURCE_LENGTHS):
    """Synthetic full TAV B16 backward on the training tree. No optimizer."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError("training_memory requires inference mode to be disabled")
    inputs, labels = fixture(device, lengths=lengths)
    inputs["availability"].fill_(True)
    targets = int(inputs["attention_mask"].sum())
    results = {}
    for arm in ARMS:
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        baseline = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        cuda_devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices), torch.enable_grad():
            model = make_model(arm).to(device).train()
            start = perf_counter()
            out = model(**inputs)
            ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
            losses, counts = objectives(out, labels, ce)
            losses["objective"].backward()
            torch.cuda.synchronize(device)
            forward_backward_seconds = perf_counter() - start
        if set(counts.values()) != {targets} or not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError(f"V100 synthetic B16 full TAV gradient/support failed: {arm}")
        peak = torch.cuda.max_memory_reserved(device)
        parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        adam_temporary = 4 * parameter_bytes + 4 * sum(1 for _ in model.parameters())
        required_free = max(0, peak - baseline) + adam_temporary + (1 << 30)
        results[arm] = {"allocated_peak_bytes": torch.cuda.max_memory_allocated(device),
                        "reserved_peak_bytes": peak, "free_before_bytes": free, "total_bytes": total,
                        "headroom_lower_bound_bytes": free - max(0, peak - baseline) - adam_temporary,
                        "required_free_bytes": required_free, "denominators": counts, "shape": [len(lengths), max(lengths)],
                        "forward_backward_seconds": forward_backward_seconds, "finite_gradients": True,
                        "optimizer_updates": 0}
        del model, out, ce, losses
    return results


def resource_probe(interfaces, device, *, mode="unfolded_native"):
    reports, series = [], []
    for order in ("AB", "BA", "AB"):
        rows = {arm: latency(interfaces[arm][1], device)
                for arm in (("OFF", "AHR") if order == "AB" else ("AHR", "OFF"))}
        series.append((order, rows["OFF"]["turn_seconds"], rows["AHR"]["turn_seconds"]))
        reports.append({"order": order, "arms": rows})
    ratios, passed = latency_ratios(series)
    memory = training_memory(device)
    memory_pass = all(r["headroom_lower_bound_bytes"] >= 1 << 30 for r in memory.values())
    return {"mode": mode, "shape": [1, 128], "warmup": 20, "repeats": 100,
            "scope": "synthetic_device_resident_step", "reports": reports, "ratios": ratios,
            "matched_latency_pass": passed, "B16_L128_training_memory": memory, "headroom_pass": memory_pass,
            "passed": passed and memory_pass, "analytic": resources()}


def evaluate_arm(label, arm, dense, online, inputs, *, observe=observe_native, score=score_paths,
                 domain=causal_and_domain):
    blocked, raw = [], 0
    item = {"regular": {}, "prefixes": {}, "domain": {},
            "train_parameters": sum(p.numel() for p in dense.model.parameters()) +
            (dense.candidate.anchor.weight.numel() if arm != "OFF" else 0)}

    def save(section, key, paths):
        nonlocal raw
        scores = score(paths)
        item[section][key] = scores
        for route, record in scores.items():
            raw += record["raw_outside"]
            if record["blockers"] and route != "fixed_x":
                blocked.append([label, arm, section, key, route, record["blockers"]])

    for key, batch in inputs.items():
        native = observe(dense, online, batch)
        save("regular", key, native)
        if key.startswith("dev"):
            starts = [0]
            for n in batch["lengths"].tolist():
                starts.append(starts[-1] + n)
            for b, n, prefix in prefixes(batch):
                got = observe(dense, online, prefix)
                case = f"{key}/{b}/{n}"
                for field in ("x", "normalized", "logits", "probabilities"):
                    if not torch.equal(native["step"][field][starts[b]:starts[b]+n], got["step"][field]):
                        blocked.append([label, arm, "prefix_alignment", case, field])
                save("prefixes", case, got)
    try:
        item["domain"] = domain(online, inputs["medium"])
    except (ValueError, AssertionError) as exc:
        item["domain"] = {"status": "HOLD", "reason": str(exc)}
        blocked.append([label, arm, "causal_and_domain", str(exc)])
    item["stress"] = stress(online)
    for level, result in item["stress"].items():
        raw += result["raw"]["outside"]
        if result["normalized"]["outside"]:
            blocked.append([label, arm, "stress", level])
    if set(item["regular"]) != set(inputs) or len(item["prefixes"]) != 50:
        raise ValueError("incomplete target synthetic population")
    return item, blocked, raw


def evaluate(device, environment, binding, args):
    checkpoint, provenance = synthetic_checkpoint()
    report = {"scope": "V100_SYNTHETIC_ONLY", "environment": environment, "atol": ATOL, "rtol": RTOL,
              "cpu_status": "NUMERICAL_HOLD", "real_inputs": 0, "real_updates": 0,
              "checkpoint_provenance": provenance, "frozen": binding["frozen"], "models": {},
              "source_sha256": binding["sources"], "head": binding["head"],
              "plan_sha": binding["plan_sha"], "batch": args.batch_id, "date": args.experiment_date,
              "numeric_settings": configure_online(), "schema": "ahr_v100_synthetic_v2"}
    inputs = jobs(device)
    blocked, raw = [], 0
    for label, state in (("initial", None), ("synthetic_checkpoint", checkpoint)):
        interfaces, identity = models_for(device, state)
        row = report["models"][label] = {"identity": identity, "arms": {}}
        for arm, (dense, online) in interfaces.items():
            row["arms"][arm], failures, outside = evaluate_arm(label, arm, dense, online, inputs)
            blocked.extend(failures)
            raw += outside
        if label == "synthetic_checkpoint":
            report["resources"] = resource_probe(interfaces, device)
    report.update(numerical="NUMERICAL_HOLD" if blocked else "NUMERICAL_READY", blockers=blocked,
                  raw_status="WARN" if raw else "PASS", raw_outside=raw,
                  resource_status="PASS" if report["resources"]["passed"] else "HOLD",
                  formal_best_online="REMOTE_REQUIRED")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--target-synthetic", action="store_true")
    mode.add_argument("--summary", action="store_true", help="verify the report SHA and print a compact receipt")
    p.add_argument("--batch-id", required=True)
    p.add_argument("--experiment-date", required=True)
    p.add_argument("--approved-head")
    p.add_argument("--receipt-sha")
    args = p.parse_args(argv)
    try:
        from .target_receipt import location, summarize
        from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
        from scripts.workflows.benchmarks.run_merc_v2_ahr import atomic, checked
        evidence = location(args.experiment_date, args.batch_id)
        directory = evidence.parent
        checked(directory.relative_to(ROOT))
        if args.summary:
            summary = summarize(evidence, args.receipt_sha or "", args.experiment_date, args.batch_id)
        else:
            from scripts.workflows.benchmarks import run_merc_ahr_protocol_a as workflow
            device, env = target_environment()
            args.synthetic, args.arm = False, "AHR"
            batch = workflow.plan(args)
            bind = workflow.binding(args, batch, workflow.paths_for(args, args.arm).run_root)
            if bind.get("deployment_gate"):
                raise ValueError("unfolded target is historical; use the approved folded target entry point")
            TARGET_ROOT.mkdir(parents=True, exist_ok=True)
            with batch_lock(TARGET_ROOT / ".gpu.lock"):
                directory.mkdir(parents=True, exist_ok=False)
                try:
                    report = evaluate(device, env, bind, args)
                except BaseException as exc:
                    atomic(directory / "failure.json", {"status": "HOLD", "detail": str(exc), "type": type(exc).__name__})
                    raise
                atomic(evidence, report)
                summary = summarize(evidence, digest(evidence.read_bytes()), args.experiment_date, args.batch_id)
        if args.summary and args.approved_head:
            if summary["head"] != args.approved_head:
                raise ValueError("approved HEAD differs from the target receipt")
        print(json.dumps(summary, allow_nan=False))
        return 0 if summary["status"] != "V100_SYNTHETIC_HOLD" else 2
    except Exception as exc:
        print(json.dumps({"status": "V100_SYNTHETIC_HOLD", "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
