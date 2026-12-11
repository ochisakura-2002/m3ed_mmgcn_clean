"""Matched synthetic Step timing and native peak-memory measurements."""

import argparse
import json
import platform
from shutil import disk_usage
from statistics import median
import subprocess
import sys
from time import perf_counter

import torch

from models.experimental.v2_r05.model import MACS, build_model
from models.experimental.v2_r05.online import build_interface
from scripts.runtime.multidag_cl_chain04.checks import step_rows
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives as v1_objectives
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy

from .runtime import main_ce, objectives


def process_peak_rss():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_working_set", "working_set", "peak_paged_pool",
                "paged_pool", "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile")]

        kernel = ctypes.windll.kernel32
        memory = ctypes.windll.psapi.GetProcessMemoryInfo
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        values = Counters()
        values.length = ctypes.sizeof(values)
        if not memory(kernel.GetCurrentProcess(), ctypes.byref(values), values.length):
            raise OSError("reading worker peak working set failed")
        return values.peak_working_set
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def arm_measure(device, *, enabled, max_length, repeats, warmup):
    gpu = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if gpu else (lambda: None)
    deployed = build_model(enabled=enabled, deploy=True).to(device).eval()
    interface = build_interface(deployed)
    inputs, _ = fixture(device, lengths=(128,))
    rows, = step_rows(inputs)
    samples = []
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for repeat in range(warmup + repeats):
            state = interface.initial_state()
            for row in rows:
                sync()
                started = perf_counter()
                _, state = interface.step(state, **row)
                sync()
                if repeat >= warmup:
                    samples.append((perf_counter() - started) * 1000)
        state_bytes = state.storage_bytes()
        step_peak = torch.cuda.max_memory_allocated(device) if gpu else process_peak_rss()
        del interface, state, deployed
    model = build_model(enabled=enabled).to(device).train()
    bulk, labels = fixture(device, lengths=(max_length,) * 16)
    bulk.pop("availability")
    forward, backward = [], []
    for n in range(warmup + repeats):
        model.zero_grad(set_to_none=True)
        if gpu and n == warmup:
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        t0 = perf_counter()
        output = model(**bulk)
        if enabled:
            loss = objectives(output, labels, main_ce(output, labels))[0]["objective"]
        else:
            ce = masked_cross_entropy(output.logits_ta, labels, output.mask)[0]
            loss = v1_objectives(output, labels, ce)[0]["objective"]
        sync()
        t1 = perf_counter()
        loss.backward()
        sync()
        t2 = perf_counter()
        if n >= warmup:
            forward.append((t1 - t0) * 1000)
            backward.append((t2 - t1) * 1000)
        if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all()
                                               for p in model.parameters()):
            raise ValueError("R05 resource probe encountered nonfinite loss or gradient")
        del output, loss
    p50, p95, p99 = torch.tensor(samples, dtype=torch.float64).quantile(torch.tensor([.5, .95, .99], dtype=torch.float64))
    return {"step_p50_ms": float(p50), "step_p95_ms": float(p95), "step_p99_ms": float(p99),
            "step_samples": len(samples), "step_peak_bytes": step_peak, "state_bytes": state_bytes,
            "train_peak_bytes": torch.cuda.max_memory_allocated(device) if gpu else process_peak_rss(),
            "train_forward_p50_ms": median(forward), "train_backward_p50_ms": median(backward),
            "classification_affine_macs": MACS if enabled else 667800,
            "adamw_two_moment_bytes": sum(2 * p.numel() * p.element_size() for p in model.parameters())}


def measure(device, *, max_length=128, output_path=None, repeats=8, warmup=3):
    device = torch.device(device)
    gpu = device.type == "cuda"
    free = torch.cuda.mem_get_info(device)[0] if gpu else None
    disk = disk_usage(output_path or ".").free
    results = {}
    for arm, enabled in (("V1", False), ("R05", True)):
        if gpu:
            with torch.random.fork_rng(devices=[device.index or 0]):
                results[arm] = arm_measure(device, enabled=enabled, max_length=max_length, repeats=repeats, warmup=warmup)
        else:
            result = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "--worker", arm, "--length",
                                     str(max_length), "--repeats", str(repeats), "--warmup", str(warmup)],
                                    check=True, capture_output=True, text=True)
            results[arm] = json.loads(result.stdout)
    if gpu and (results["R05"]["train_peak_bytes"] + results["R05"]["adamw_two_moment_bytes"] >= free
                or disk < 512 * (1 << 20)):
        raise ValueError("insufficient CUDA memory or disk for the R05 training transaction")
    ratio = results["R05"]["step_p95_ms"] / results["V1"]["step_p95_ms"]
    return {**results, "device": str(device), "torch": str(torch.__version__), "platform": platform.platform(),
            "torch_threads": torch.get_num_threads() if gpu else 1, "warmup": warmup, "repeats": repeats,
            "length": 128, "pressure_shape": [16, max_length], "peak_kind": "cuda_allocated" if gpu else
                "isolated_process_high_water_rss", "step_p95_ratio": ratio, "step_p95_review_target": 1.25,
            "step_p95_meets_review_target": ratio <= 1.25, "cuda_free_before_bytes": free,
            "output_disk_free_bytes": disk, "optimizer_updates": 0, "real_inferences": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("V1", "R05"))
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = (arm_measure(torch.device("cpu"), enabled=args.worker == "R05", max_length=args.length,
                          repeats=args.repeats, warmup=args.warmup) if args.worker else
              measure("cpu", max_length=args.length, repeats=args.repeats, warmup=args.warmup))
    print(json.dumps(report, indent=2))
