"""Matched CPU/CUDA measurements from synthetic device-resident inputs."""

from pathlib import Path
from shutil import disk_usage
from statistics import median
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from models.experimental.v2_r04.model import NEW_NAMES, R04
from scripts.runtime.multidag_cl_chain04.checks import step_rows
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy

from .online import build_interface


def measure(device, *, max_length=128, output_path=None, repeats=5, warmup=2):
    device = torch.device(device)
    gpu = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if gpu else (lambda: None)
    free = torch.cuda.mem_get_info(device)[0] if gpu else None
    disk = disk_usage(Path(output_path or ".")).free
    before = training_rng_identity(device)
    results = {}
    for name, model in (("V1", DeepIntegrated003(PRODUCT)), ("R04", R04())):
        model = model.to(device).eval()
        interface = build_interface(model.deployment())
        online_inputs, _ = fixture(device, lengths=(128,))
        bulk, labels = fixture(device, lengths=(max_length,) * 16)
        rows, = step_rows(online_inputs)

        def elapsed(call):
            sync()
            start = perf_counter()
            result = call()
            sync()
            return (perf_counter() - start) * 1000, result

        def benchmark(call):
            for _ in range(warmup):
                call()
            return median(elapsed(call)[0] for _ in range(repeats))

        def step_times(measured):
            state = interface.initial_state()
            times = []
            for row in rows:
                if measured:
                    time, (_, state) = elapsed(lambda: interface.step(state, **row))
                    times.append(time)
                else:
                    _, state = interface.step(state, **row)
            return times, state.storage_bytes()

        with torch.inference_mode():
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            latency = {shape: {path: benchmark(lambda: getattr(interface, path)(**inputs)) for path in ("dense", "scan")}
                       for shape, inputs in (("B1_L128", online_inputs), ("B16_max_length", bulk))}
            for _ in range(warmup):
                step_times(False)
            samples = []
            for _ in range(repeats):
                times, state = step_times(True)
                samples.extend(times)
            p50, p95 = torch.tensor(samples, dtype=torch.float64, device="cpu").quantile(torch.tensor([.5, .95], dtype=torch.float64, device="cpu"))
            inference_peak = torch.cuda.max_memory_allocated(device) if gpu else None
        del interface
        model.train()
        forward, backward = [], []
        devices = [device.index or 0] if gpu else []
        with torch.random.fork_rng(devices=devices):
            for n in range(warmup + repeats):
                model.zero_grad(set_to_none=True)
                if gpu and n == warmup:
                    torch.cuda.reset_peak_memory_stats(device)

                def forward_loss():
                    output = model(**bulk)
                    main = masked_cross_entropy(output.logits_ta, labels, output.mask)[0]
                    return objectives(output, labels, main)[0]["objective"]

                a, loss = elapsed(forward_loss)
                b, _ = elapsed(loss.backward)
                if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError("nonfinite B16 synthetic loss or gradient in the resource probe")
                if n >= warmup:
                    forward.append(a)
                    backward.append(b)
            train_peak = torch.cuda.max_memory_allocated(device) if gpu else None
        adam = sum(p.numel() * 2 * p.element_size() for p in model.parameters())
        linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear)
                     and m not in model.auxiliary_heads.values())
        if name == "R04":
            linear += sum(getattr(model, param).numel() for param in NEW_NAMES)
        results[name] = {"median_forward_ms": latency, "step_p50_ms": float(p50), "step_p95_ms": float(p95),
                         "step_observations": len(samples), "persistent_numeric_bytes": state["sums"] + state.get("modality_counts", 0),
                         "inference_peak_allocated_bytes": inference_peak, "train_peak_allocated_bytes": train_peak,
                         "train_forward_ms": median(forward), "train_backward_ms": median(backward),
                         "adamw_two_moment_bytes": adam, "deployment_linear_macs": linear}
        del model, loss
    if training_rng_identity(device) != before:
        raise ValueError("R04 resource probe changed the training RNG")
    if gpu and results["R04"]["train_peak_allocated_bytes"] + results["R04"]["adamw_two_moment_bytes"] >= free:
        raise ValueError("insufficient CUDA memory for the frozen R04 peak plus optimizer moments")
    if gpu and disk < 512 * (1 << 20):
        raise ValueError("insufficient disk for the gated Protocol A transaction")
    ratio = results["R04"]["step_p95_ms"] / results["V1"]["step_p95_ms"]
    return {**results, "device": str(device), "torch_threads": torch.get_num_threads(), "warmup": warmup,
            "repeats": repeats, "pressure_shape": [16, max_length], "output_disk_free_bytes": disk,
            "cuda_free_before_bytes": free, "step_p95_ratio": ratio, "step_p95_review_target": 1.25,
            "step_p95_meets_review_target": ratio <= 1.25, "optimizer_updates": 0, "real_inferences": 0}
