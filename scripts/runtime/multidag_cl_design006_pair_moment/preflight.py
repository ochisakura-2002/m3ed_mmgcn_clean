"""Dry-run PM gates and the separately authorized V100 resource protocol."""

from time import perf_counter

import numpy as np
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.multidag_cl_design006_pair_moment import ARM, BLOCKS, PARAMETERS
from models.multidag_cl.deep_integrated_003.model import ORIGINAL, PRODUCT, DeepIntegrated003
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import causal_probe, synthetic_batch

from .runtime import observe_update


def first_update(runtime, batch, history=None):
    rng, mode = training_rng_identity(runtime.device), runtime.model.training
    devices = [runtime.device.index] if runtime.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            output, ce, signature = observe_update(runtime, batch, first=True)
            losses, counts = objectives(output, batch["labels"].to(runtime.device), ce)
            grads = torch.autograd.grad(losses["objective"], tuple(runtime.training_parameters()))
            if not torch.isfinite(losses["objective"]) or not all(torch.isfinite(g).all() for g in grads):
                raise ValueError("PM preflight dry backward is nonfinite")
            if counts["hard_ce"] != sum(map(len, batch["utterance_ids"])):
                raise ValueError("first update valid population differs")
            if history is not None and (signature[0] != history["rng_chain"][0][0]
                                        or len(set(counts.values())) != 1):
                raise ValueError("first update pre-dropout RNG or loss support differs from certified P")
    finally:
        runtime.model.train(mode)
    if training_rng_identity(runtime.device) != rng or runtime.optimizer_steps or runtime.optimizer.state:
        raise ValueError("dry run changed training RNG or optimizer progress")
    return {"dropout_rng": signature, "denominators": counts, "first_batch_dialogues": list(batch["dialogue_ids"]),
            "loss": {k: float(v.detach()) for k, v in losses.items()},
            "p_first_rng_after_sha256": history["rng_chain"][0][1] if history is not None else None,
            "max_grad_abs": max(float(g.abs().max()) for g in grads)}


def step_inputs(inputs, index, *, dialogue=0, available=None):
    return {**{key: inputs[key][dialogue, index] for key in ("audio_features", "visual_features", "text_features")},
            "speaker_id": int(inputs["speaker_ids_int"][dialogue, index]), "availability": available}


@torch.inference_mode()
def active_causality(runtime):
    model = runtime.model
    mode = model.training
    try:
        result = causal_probe(runtime)
        inputs = checked_input(synthetic_batch([7, 4]), runtime.device)
        availability = inputs["attention_mask"].bool()[..., None].expand(-1, -1, len(BLOCKS)).clone()
        availability[0, 1, 1] = False
        availability[0, 3] = False
        availability[0, 5, 2] = False
        output = model(**inputs, availability=availability, collect_mechanism=True)
        if not output.history["cells"][0, 1:].count_nonzero():
            raise ValueError("PM causal probe did not activate the historical readout")
        deployed = model.deployment()
        projected = deployed(**inputs, availability=availability)
        torch.testing.assert_close(projected.logits_ta, output.logits_ta, atol=0, rtol=0)
        if sum(p.numel() for p in deployed.parameters()) != PARAMETERS[1] or projected.auxiliary:
            raise ValueError("invalid PM deploy parameter projection")
        states = [deployed.initial_state(), deployed.initial_state()]
        streamed = [[], []]
        for index in range(7):
            for dialogue, length in enumerate((7, 4)):
                if index < length:
                    kwargs = step_inputs(inputs, index, dialogue=dialogue, available=availability[dialogue, index])
                    logits, states[dialogue] = deployed.step(states[dialogue], **kwargs)
                    streamed[dialogue].append(logits)
        errors = []
        for dialogue, rows in enumerate(streamed):
            actual, expected = torch.stack(rows), projected.logits_ta[dialogue, :len(rows)]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            errors.append(float((actual - expected).abs().max()))
            if states[dialogue].count != len(rows) or not torch.isfinite(states[dialogue].sums).all():
                raise ValueError("PM stream cache is invalid")
        reset, _ = deployed.step(deployed.initial_state(), **step_inputs(inputs, 0, available=availability[0, 0]))
        torch.testing.assert_close(reset, streamed[0][0], atol=0, rtol=0)
        return {**result, "active_history": True, "deployment_max_abs": 0., "stream_max_abs": max(errors),
                "stream_payload_bytes": states[0].sums.numel() * states[0].sums.element_size(),
                "stream_interleaved": True, "stream_reset": True}
    finally:
        model.train(mode)


def training_resources(runtime, batch):
    device, model = runtime.device, runtime.model
    free, total = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device)
    margin = max(1 << 30, round(.1 * total))
    parameters = tuple(model.parameters())
    params = sum(p.numel() * p.element_size() for p in parameters)
    adam = 2 * params + 4 * len(parameters)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    output, ce = runtime.forward_batch(batch, split="train")
    loss, _ = objectives(output, batch["labels"].to(device), ce)
    torch.cuda.synchronize(device)
    forward = perf_counter() - started
    started = perf_counter()
    loss["objective"].backward()
    torch.cuda.synchronize(device)
    backward = perf_counter() - started
    finite = torch.isfinite(loss["objective"]) and all(torch.isfinite(p.grad).all() for p in parameters)
    if not finite:
        raise ValueError("PM resource probe found nonfinite loss or gradients")
    del output, loss, ce
    model.zero_grad(set_to_none=True)
    model.eval()
    started = perf_counter()
    with torch.no_grad():
        model(**checked_input(batch, device))
    torch.cuda.synchronize(device)
    evaluation = perf_counter() - started
    allocated, reserved = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    required = max(allocated + adam + 2 * params, reserved) + margin
    return {"lengths": batch["lengths"].tolist(), "valid_utterances": int(batch["lengths"].sum()),
            "dialogue_ids": list(batch["dialogue_ids"]), "dtype": "float32",
            "forward_seconds": forward, "backward_seconds": backward, "evaluation_seconds": evaluation,
            "peak_allocated": allocated, "peak_reserved": reserved, "device_budget_bytes": available,
            "adamw_state_bytes_estimate": adam, "extra_temporary_bytes_estimate": 2 * params,
            "estimated_required_bytes": required, "safety_margin_bytes": margin,
            "resource_pass": required <= available, "optimizer_updates": 0}


def timed(device, call, valid_utterances, *, warmup, repetitions):
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device)
    margin = max(1 << 30, round(.1 * total))
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repetitions):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        call()
        torch.cuda.synchronize(device)
        samples.append([perf_counter() - started, torch.cuda.max_memory_allocated(device),
                        torch.cuda.max_memory_reserved(device)])
    timings, allocated, reserved = map(list, zip(*samples))
    p50, p95 = np.quantile(timings, (.5, .95))
    return {"p50_seconds": float(p50), "p95_seconds": float(p95),
            "utterances_per_second": valid_utterances / float(np.mean(timings)), "samples": samples,
            "peak_allocated": max(allocated), "peak_reserved": max(reserved),
            "resource_pass": max(reserved) + margin <= available, "safety_margin_bytes": margin}


@torch.inference_mode()
def deployment_resources(runtime, typical, *, warmup=20, repetitions=100):
    device = runtime.device
    data = {f"B1_L{n}": synthetic_batch([n]) for n in (16, 64, 128)}
    data["B16_typical"] = typical
    shapes = {}
    for label, batch in data.items():
        inputs = checked_input(batch, device)
        lengths = batch["lengths"].tolist()
        measurements = {}
        for name in (ARM, PRODUCT, ORIGINAL):
            model = (runtime.model.deployment() if name == ARM
                     else DeepIntegrated003(name, deploy=True).eval().to(device))
            measurements[name] = timed(device, lambda: model(**inputs), sum(lengths),
                                       warmup=warmup, repetitions=repetitions)
            del model
        shapes[label] = {"lengths": lengths, "dialogue_ids": list(batch["dialogue_ids"]), "models": measurements}
    deployed = runtime.model.deployment()
    inputs = checked_input(data["B1_L128"], device)
    steps = [step_inputs(inputs, i) for i in range(128)]
    state = deployed.initial_state()
    for kwargs in steps[:-1]:
        _, state = deployed.step(state, **kwargs)
    stream = timed(device, lambda: deployed.step(state, **steps[-1]), 1, warmup=warmup, repetitions=repetitions)
    return {"dtype": "float32", "warmup": warmup, "repetitions": repetitions, "shapes": shapes, "stream": stream,
            "timing": "host wall clock with CUDA synchronization and device-resident inputs; stream at step 128"}


def measure_resources(runtime, tape, dataset):
    rows = {row["dialogue_id"]: row for row in dataset}
    batches = [b for epoch in tape["train"].values() for b in epoch if len(b["dialogue_ids"]) == 16]
    batches.sort(key=lambda b: (max(len(rows[k]["utterance_ids"]) for k in b["dialogue_ids"]), b["valid_targets"]))
    typical = collate([rows[did] for did in batches[len(batches) // 2]["dialogue_ids"]])
    upper = collate([rows[did] for did in batches[-1]["dialogue_ids"]])
    longest = max(len(row["utterance_ids"]) for row in rows.values())
    probes = {"typical": typical, "largest_real_padded_batch": upper, "upper_bound": synthetic_batch([longest] * 16)}
    mode = runtime.model.training
    try:
        with torch.random.fork_rng(devices=[runtime.device.index]):
            train = {name: training_resources(runtime, batch) for name, batch in probes.items()}
        deployment = deployment_resources(runtime, typical)
    finally:
        runtime.model.zero_grad(set_to_none=True)
        runtime.model.train(mode)
    passed = (all(row["resource_pass"] for row in train.values())
              and all(shape["models"][ARM]["resource_pass"] for shape in deployment["shapes"].values())
              and deployment["stream"]["resource_pass"])
    if runtime.optimizer_steps or runtime.optimizer.state:
        raise ValueError("PM resource preflight touched optimizer")
    return {"training": train, "deployment": deployment, "pass": passed}
