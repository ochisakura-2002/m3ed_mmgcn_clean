"""E0 pairing and deferred V100 resource measurements for CIE."""

from time import perf_counter

import numpy as np
import torch

from models.multidag_cl.deep_integrated_003.model import ORIGINAL, PRODUCT, DeepIntegrated003
from models.experimental.multidag_cl_design005_cie import build_model
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_design005_cie.runtime import historical_signature, update_signature
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import causal_probe, profile_shape, synthetic_batch


def pair_first_update(runtime, batch):
    device = runtime.device
    devices = [device.index] if device.type == "cuda" else []
    candidate = runtime.model
    reference = build_model(enabled=False).to(device)
    tensors = dict(candidate.named_parameters())
    if any(not torch.equal(weight, tensors[name]) for name, weight in reference.named_parameters()):
        raise ValueError("shared CIE and P tensors differ at E0")
    initial_rng = training_rng_identity(device)
    results = []
    try:
        for model in (reference, candidate):
            runtime.model = model
            with torch.random.fork_rng(devices=devices):
                out, ce, signature = update_signature(runtime, batch, capture_mask=True)
                loss, counts = objectives(out, batch["labels"].to(device), ce)
                params = dict(model.named_parameters())
                grads = torch.autograd.grad(loss["objective"], tuple(params.values()))
                results.append((out.logits_ta.detach(), {k: v.detach() for k, v in loss.items()},
                                counts, signature, dict(zip(params, grads))))
    finally:
        runtime.model = candidate

    p, cie = results
    if training_rng_identity(device) != initial_rng or p[2:4] != cie[2:4]:
        raise ValueError("E0 P/CIE loss support or dropout/RNG signature differs")
    if runtime.rng_chain is not None and historical_signature(cie[3]) != runtime.rng_chain[0]:
        raise ValueError("E0 update RNG differs from historical P")
    torch.testing.assert_close(cie[0], p[0], atol=0, rtol=0)
    torch.testing.assert_close(cie[1], p[1], atol=0, rtol=0)
    gradient_error = 0.
    for name, grad in p[4].items():
        torch.testing.assert_close(cie[4][name], grad, atol=2e-7, rtol=2e-5)
        gradient_error = max(gradient_error, float((cie[4][name] - grad).abs().max()))
    head = cie[4]["history_to_classifier.weight"]
    if (not torch.isfinite(head).all() or not head.count_nonzero()
            or any(g.count_nonzero() for k, g in cie[4].items() if k.startswith("cie."))):
        raise ValueError("representative E0 gradient routing differs from zero-head contract")
    if runtime.optimizer_steps or runtime.optimizer.state:
        raise ValueError("E0 verification must leave the optimizer untouched")
    return {"logits_max_abs": 0., "l0_max_abs": 0., "shared_gradient_max_abs": gradient_error,
            "shared_gradient_tolerance": {"atol": 2e-7, "rtol": 2e-5},
            "head_gradient_norm": float(head.norm()), "denominators": cie[2], "dropout_rng": cie[3],
            "first_batch_dialogues": list(batch["dialogue_ids"])}


@torch.no_grad()
def active_causality(runtime):
    head = runtime.model.history_to_classifier.weight
    prior = head.detach().clone()
    mode = runtime.model.training
    try:
        head.copy_(torch.linspace(-.01, .01, steps=head.numel(), device=head.device).reshape_as(head))
        result = causal_probe(runtime)
        inputs = checked_input(synthetic_batch([7, 4]), runtime.device)
        output = runtime.model(**inputs)
        deployed = runtime.model.deployment()(**inputs)
        torch.testing.assert_close(deployed.logits_ta, output.logits_ta, atol=0, rtol=0)
        if not output.readout_components["history_first"].count_nonzero():
            raise ValueError("causality probe needs a nonzero history contribution")
        return {**result, "active_history": True, "deployment_max_abs": 0.}
    finally:
        head.copy_(prior)
        runtime.model.train(mode)


@torch.inference_mode()
def deployment_resources(runtime, representative, *, warmup=20, repetitions=100):
    device = runtime.device
    samples = {}
    for label, lengths in [("B1_L16", [16]), ("B1_L64", [64]), ("B1_L128", [128]), ("B16", representative)]:
        inputs = checked_input(synthetic_batch(lengths), device)
        comparisons = {}
        for name in ("CIE", PRODUCT, ORIGINAL):
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            reserved_before = torch.cuda.memory_reserved(device)
            allocated_before = torch.cuda.memory_allocated(device)
            model = (runtime.model.deployment() if name == "CIE"
                     else DeepIntegrated003(name, deploy=True).to(device).eval())
            for _ in range(warmup):
                model(**inputs)
            timings, allocated, reserved = [], [], []
            for _ in range(repetitions):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                model(**inputs)
                torch.cuda.synchronize(device)
                timings.append(perf_counter() - start)
                allocated.append(torch.cuda.max_memory_allocated(device))
                reserved.append(torch.cuda.max_memory_reserved(device))
            p50, p95 = np.quantile(timings, (.50, .95))
            margin = max(1 << 30, round(.1 * total))
            comparisons[name] = {"p50_seconds": float(p50), "p95_seconds": float(p95),
                                 "mean_seconds": float(np.mean(timings)), "std_seconds": float(np.std(timings)),
                                 "utterances_per_second": sum(lengths) / float(np.mean(timings)),
                                 "allocated_inclusive_bytes": max(allocated), "reserved_inclusive_bytes": max(reserved),
                                 "allocated_above_input_and_runtime_bytes": max(allocated) - allocated_before,
                                 "samples": list(zip(timings, allocated, reserved)),
                                 "device_free_before": free, "device_total": total, "margin_bytes": margin,
                                 "resource_pass": max(reserved) + margin <= free + reserved_before}
            del model
        samples[label] = {"lengths": lengths, "dtype": "float32", "models": comparisons}
    return {"warmup": warmup, "repetitions": repetitions, "timing": "host with CUDA synchronization",
            "shapes": samples}


def measure_resources(runtime, tape, dataset):
    counts = {row["dialogue_id"]: len(row["utterance_ids"]) for row in dataset}
    full = [[counts[did] for did in batch["dialogue_ids"]]
            for batches in tape["train"].values() for batch in batches if len(batch["dialogue_ids"]) == 16]
    full.sort(key=max)
    representative = full[len(full) // 2]
    with torch.random.fork_rng(devices=[runtime.device.index]):
        train = {key: profile_shape(runtime, lengths) for key, lengths in
                 (("typical", representative), ("upper_bound", [max(counts.values())] * 16))}
    deployments = deployment_resources(runtime, representative)
    passed = (all(r["resource_pass"] for r in train.values())
              and all(r["models"]["CIE"]["resource_pass"] for r in deployments["shapes"].values()))
    return {"training": train, "deployment": deployments, "pass": passed}
