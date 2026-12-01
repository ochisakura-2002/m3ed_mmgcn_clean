"""Same-device semantic and resource gates. CUDA entry points are deferred."""

from time import perf_counter

import numpy as np
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.multidag_cl_p2 import P2Model, REGRESSION
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    checked_input, objectives as original_objectives, observe_dropout,
)
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import causal_probe, synthetic_batch
from .runtime import objectives


@torch.no_grad()
def model_gates(runtime):
    model = runtime.model.eval()
    proof = causal_probe(runtime)
    inputs = checked_input(synthetic_batch([6, 4]), runtime.device)
    full = model(**inputs)
    speaker = inputs["speaker_ids_int"]
    rebased = model(**{**inputs, "speaker_ids_int": torch.where(speaker == 0, 713, 91)})
    torch.testing.assert_close(full.logits_ta, rebased.logits_ta, atol=0, rtol=0)
    modified = {name: value.clone() for name, value in inputs.items()}
    for name in ("text_features", "audio_features", "visual_features"):
        modified[name][1, :4] *= -3
    torch.testing.assert_close(full.logits_ta[0], model(**modified).logits_ta[0], atol=0, rtol=0)
    for selector in ("TA", "TV", "AV", "A", "V", "T", "TAV"):
        masked = model(**inputs, active_modalities=selector, collect_mechanism=True)
        for name in ("TA", "TV"):
            if any(m not in selector for m in name) and masked.interactions[name].count_nonzero():
                raise ValueError("missing modality generated a nonzero pair")
        for n, x in masked.encoded_modalities.items():
            if n not in selector and x.count_nonzero():
                raise ValueError("missing modality generated a nonzero private state")
    target = model.deployment()
    deployed = target(**inputs)
    torch.testing.assert_close(full.logits_ta, deployed.logits_ta, atol=0, rtol=0)
    if hasattr(target, "auxiliary_heads") or hasattr(deployed, "auxiliary"):
        raise ValueError("deployment kept auxiliary paths")
    model.train()
    return {**proof, "speaker_reindex": "EXACT", "dialogue_isolation": "EXACT",
            "missing": "PASS", "deploy": "EXACT"}


def regression(device):
    frozen, candidate = DeepIntegrated003(PRODUCT).to(device), P2Model(REGRESSION).to(device)
    old, new = dict(frozen.named_parameters()), dict(candidate.named_parameters())
    if old.keys() != new.keys() or any(not torch.equal(old[k], new[k]) for k in old):
        raise ValueError("G0L0 and historical P initialization differ")
    batch = synthetic_batch([6, 4])
    inputs = checked_input(batch, device)
    before = training_rng_identity(device)
    results = []
    devices = [device.index] if device.type == "cuda" else []
    for model, loss_function in ((frozen, original_objectives), (candidate, objectives)):
        with torch.random.fork_rng(devices=devices):
            out = model(**inputs)
            rng = training_rng_identity(device)
            targets = batch["labels"].to(device)
            ce, _ = masked_cross_entropy(out.logits_ta, targets, out.mask)
            loss, counts = loss_function(out, targets, ce)
            loss["objective"].backward()
            results.append((out, loss, counts, rng))
    a, b = results
    if a[2:] != b[2:] or any(not torch.equal(a[1][k], b[1][k]) for k in a[1]):
        raise ValueError("G0L0 loss, denominators or training RNG differ")
    for key in ("h_ta", "logits_ta", "prob_ta", "mask", "adjacency"):
        torch.testing.assert_close(getattr(a[0], key), getattr(b[0], key), atol=0, rtol=0)
    for key, param in old.items():
        torch.testing.assert_close(param.grad, new[key].grad, atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(frozen.deployment()(**inputs).logits_ta,
                                   candidate.deployment()(**inputs).logits_ta, atol=0, rtol=0)
    if before != training_rng_identity(device):
        raise ValueError("G0L0 regression consumed caller RNG")
    return {"parameters": "EXACT", "forward": "EXACT", "loss": "EXACT", "gradients": "EXACT",
            "training_rng": "EXACT", "deployment": "EXACT"}


def profile_train(runtime, tape, *, dataset):
    samples = {row["dialogue_id"]: row for row in dataset}
    shapes = [batch["dialogue_ids"] for rows in tape["train"].values() for batch in rows]

    def cost(ids):
        t = max(len(samples[k]["utterance_ids"]) for k in ids)
        return (len(ids) * t * t, t, len(ids))

    ids = max(shapes, key=cost)
    batch = collate([samples[k] for k in ids])
    device = runtime.device
    first = collate([samples[k] for k in tape["train"]["1"][0]["dialogue_ids"]])
    with torch.no_grad(), torch.random.fork_rng(devices=[device.index]), observe_dropout(runtime.model.classifier[4]) as calls:
        start_rng = json_identity(training_rng_identity(device))
        runtime.forward_batch(first, split="train")
        end_rng = json_identity(training_rng_identity(device))
    if runtime.rng_chain[0] != [start_rng, end_rng, calls]:
        raise ValueError("preflight first legal Fit batch differs from P training RNG")
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[device.index]):
        start = perf_counter()
        out, ce = runtime.forward_batch(batch, split="train")
        torch.cuda.synchronize(device)
        forward = perf_counter() - start
        losses, counts = objectives(out, batch["labels"].to(device), ce)
        start = perf_counter()
        losses["objective"].backward()
        torch.cuda.synchronize(device)
        backward = perf_counter() - start
        parameters = tuple(runtime.model.parameters())
        if (len(set(counts.values())) != 1 or not torch.isfinite(losses["objective"])
                or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)):
            raise ValueError("formal preflight gradient, loss or denominators invalid")
        peak = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        runtime.model.zero_grad(set_to_none=True)
    if runtime.optimizer_steps or runtime.optimizer.state:
        raise ValueError("preflight produced optimizer updates")
    size = sum(p.numel() * p.element_size() for p in parameters)
    adam = 2 * size + 4 * len(parameters)
    temporary = 2 * size
    margin = max(1 << 30, round(.1 * total))
    required = max(peak + adam + temporary, peak_reserved) + margin
    return {"dialogue_ids": ids, "shape": list(batch["attention_mask"].shape), "forward_seconds": forward,
            "backward_seconds": backward, "peak_allocated": peak, "peak_reserved": peak_reserved,
            "adamw_state_estimate": adam, "temporary_estimate": temporary, "device_free": free,
            "physical_bytes": total, "headroom_margin": margin, "estimated_required": required,
            "pass": required <= min(total, free + reserved), "updates": 0, "first_dropout": calls,
            "first_training_rng": [start_rng, end_rng]}


@torch.inference_mode()
def profile_deployment(runtime):
    device = runtime.device
    torch.cuda.synchronize(device)
    runtime_resident = torch.cuda.memory_allocated(device)
    candidate = runtime.model.deployment()
    torch.cuda.synchronize(device)
    both_before_frozen = torch.cuda.memory_allocated(device)
    frozen = DeepIntegrated003(PRODUCT, deploy=True).to(device).eval()
    torch.cuda.synchronize(device)
    resident = torch.cuda.memory_allocated(device)
    model_allocated = {"P": resident - both_before_frozen, "P2": both_before_frozen - runtime_resident}
    result = {}
    for length in (16, 64, 128):
        x = checked_input(synthetic_batch([length]), device)
        measurements = {"P": [], "P2": []}
        input_bytes = torch.cuda.memory_allocated(device) - resident
        for _ in range(20):
            frozen(**x)
            candidate(**x)
        for cycle in range(100):
            sequence = (("P", frozen), ("P2", candidate))
            for name, model in sequence[::1 if cycle % 2 == 0 else -1]:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                before = perf_counter()
                model(**x)
                torch.cuda.synchronize(device)
                measurements[name].append([perf_counter() - before, torch.cuda.max_memory_allocated(device),
                                           torch.cuda.max_memory_reserved(device)])
        stats = {}
        for name, values in measurements.items():
            timing = np.asarray(values)[:, 0]
            stats[name] = {"p50": float(np.quantile(timing, .50)), "p95": float(np.quantile(timing, .95)),
                           "std": float(timing.std()), "peak_allocated": max(v[1] for v in values) - resident + model_allocated[name],
                           "inclusive_peak_allocated": max(v[1] for v in values), "input_allocated": input_bytes,
                           "peak_reserved": max(v[2] for v in values), "samples": values}
        a, b = stats["P2"], stats["P"]
        result[str(length)] = {**stats, "pass": a["peak_allocated"] <= 1.15 * b["peak_allocated"]
            and all(a[k] <= 1.10 * b[k] for k in ("p50", "p95"))
            and a["inclusive_peak_allocated"] <= min(16 << 30, torch.cuda.get_device_properties(device).total_memory)}
    return result


def e0_ratio(e0):
    left, right = e0["P2-Add"]["E0_Fit_batch"], e0["P2"]["E0_Fit_batch"]
    if (left["count"], left["ids_sha256"]) != (right["count"], right["ids_sha256"]):
        raise ValueError("P2 and P2-Add E0 inputs differ")
    ratios = {}
    for key in ("TA", "TV", "y", "q"):
        a, b = left["scale"][key]["rms"], right["scale"][key]["rms"]
        ratios[key] = a / b if a is not None and b else None
    return {"add_over_product": ratios, "operator_attribution_limited":
            any(r is None or not .8 <= r <= 1.2 for r in ratios.values())}
