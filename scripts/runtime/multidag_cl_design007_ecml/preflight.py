"""Zero-update pairing, strict deployment tests and deferred CUDA resource gates."""

from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.multidag_cl_design007_ecml import ATOL, RTOL, evidence
from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_design006_pair_moment.preflight import step_inputs, timed
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch

from scripts.runtime.multidag_cl_design005_cie.runtime import dropout_trace

from .runtime import deployment_reload, objective, traced_forward, weight_snapshot


def close(expected, actual):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    return float((expected - actual).detach().abs().max())


def first_update(runtime, batch):
    model, device = runtime.model, runtime.device
    devices = [device.index] if device.type == "cuda" else []
    before = training_rng_identity(device)
    first = []
    gradient_max_error = 0.
    inputs = checked_input(batch, device)
    inputs["active_modalities"] = None
    labels = batch["labels"].to(device)
    reference = DeepIntegrated003(PRODUCT).to(device).train()
    state = weight_snapshot(reference.state_dict())[1]
    if state != weight_snapshot(model.state_dict())[1]:
        raise ValueError("P and A1 initial model states differ")
    start_mode = model.training
    try:
        with torch.random.fork_rng(devices=devices):
            with dropout_trace(reference.classifier[4], capture_mask=True) as calls:
                p = reference(**inputs)
            p_after = json_identity(training_rng_identity(device))
            p_ce, _ = masked_cross_entropy(p.logits_ta, labels, p.mask)
            p_gradient = torch.autograd.grad(p_ce, tuple(reference.parameters()), allow_unused=True)
            p_logits, p_value = p.logits_ta.detach(), p_ce.detach()
            del p, p_ce
        for i in (0, 1):
            with torch.random.fork_rng(devices=devices):
                a, ce, total, condition, signature = objective(runtime, batch, i, first=True)
                torch.testing.assert_close(a.logits_ta, p_logits, atol=0, rtol=0)
                torch.testing.assert_close(ce, p_value, atol=0, rtol=0)
                if signature != [json_identity(before), p_after, calls]:
                    raise ValueError("A1 first RNG/dropout trace differs from P")
                a_gradient = torch.autograd.grad(ce, tuple(model.parameters()), allow_unused=True)
                for p_grad, a_grad in zip(p_gradient, a_gradient):
                    if p_grad is None or a_grad is None:
                        if p_grad is not a_grad:
                            raise ValueError("main CE connectivity differs from P")
                    else:
                        gradient_max_error = max(gradient_max_error, close(p_grad, a_grad))
                first.append({"target": ("q", "h")[i], "hard_ce": float(ce.detach()),
                              "condition": float(condition.loss.detach()), **condition.counts()})
                del a, ce, total, condition, a_gradient
    finally:
        model.train(start_mode)
    if training_rng_identity(device) != before or runtime.optimizer_steps or runtime.optimizer.state:
        raise ValueError("dry P/A1 pairing advanced RNG or optimizer")
    return {"first_batch_dialogues": list(batch["dialogue_ids"]), "dropout_rng": signature, "dry_targets": first,
            "main_ce_gradient_max_error": gradient_max_error,
            "match": ["P full train logits", "hard CE", "main CE gradients", "dropout and RNG"], "state_sha256": state[1]}


@torch.inference_mode()
def deployment_probe(model, path, *, save=False):
    device = next(model.parameters()).device
    deployed, digest = deployment_reload(model, path, save=save)
    mode = model.training
    model.eval()
    try:
        inputs = checked_input(synthetic_batch([128, 13]), device)
        valid = inputs["attention_mask"]
        availability = valid[..., None].expand(-1, -1, 3).clone()
        availability[:, 1::4, 0] = False
        availability[:, 2::5, 2] = False
        availability[:, 4::7] = False
        inputs["availability"] = availability
        dense, _, affine = traced_forward(model, lambda: (model(**inputs), None))
        historical = evidence(model, dense, inputs["speaker_ids_int"], "h")
        if not torch.count_nonzero(historical) or torch.count_nonzero(historical[:, 0]):
            raise ValueError("deployment probe must exercise nonzero strict history")
        history_max = float(historical.abs().max())
        scan = deployed(**inputs).logits_ta
        batch_error = close(dense.logits_ta, scan)
        if torch.count_nonzero(scan[~valid]):
            raise ValueError("scan did not zero padding logits")
        stream_errors, byte_count = [], 0
        states = [deployed.initial_state() for _ in inputs["lengths"]]
        streamed = [[] for _ in states]
        lengths = inputs["lengths"].tolist()
        for i in range(128):
            for b, length in enumerate(lengths):
                if i < length:
                    kwargs = step_inputs(inputs, i, dialogue=b, available=availability[b, i])
                    logits, states[b] = deployed.step(states[b], **kwargs)
                    streamed[b].append(logits)
        for b, rows in enumerate(streamed):
            stream_errors.append(close(dense.logits_ta[b, :len(rows)], torch.stack(rows)))
            byte_count = states[b].sums.numel() * states[b].sums.element_size()
        restart, reset_state = deployed.step(deployed.initial_state(),
            **step_inputs(inputs, 0, available=availability[0, 0]))
        close(streamed[0][0], restart)
        if reset_state.count != 1 or byte_count != 12288:
            raise ValueError("stream reset or byte count differs")
        invalid = step_inputs(inputs, 0, available=availability[0, 0])
        invalid["speaker_id"] = max(states[0].speakers) + 1
        try:
            deployed.step(states[0], **invalid)
        except ValueError as exc:
            if "at most two speakers" not in str(exc):
                raise
        else:
            raise ValueError("stream accepted a third speaker")
        future = {key: value.clone() for key, value in inputs.items()}
        boundary = 9
        for name in ("text_features", "audio_features", "visual_features"):
            future[name][:, boundary:] *= -2
        future["availability"][:, boundary:] = False
        future["speaker_ids_int"][0, boundary:] ^= 1
        future_error = close(scan[:, :boundary], deployed(**future).logits_ta[:, :boundary])
        crop = {k: v[:1, :boundary] for k, v in inputs.items() if k != "lengths"}
        crop["lengths"] = inputs["lengths"].new_tensor([boundary])
        prefix_error = close(scan[:1, :boundary], deployed(**crop).logits_ta)
        parts = [evidence(model, dense, inputs["speaker_ids_int"], k) for k in ("p", "q")]
        affine_error = close(affine, sum(parts) + historical + model.classifier[0].bias)
        return {"weight_sha256": digest, "device": str(device), "history_max": history_max,
                "dense_scan_max_error": batch_error, "dense_step_max_error": max(stream_errors),
                "future_max_error": future_error, "prefix_max_error": prefix_error, "affine_max_error": affine_error,
                "cache_tensor_bytes": byte_count, "lengths": [128, 13], "third_speaker_rejected": True,
                "mixed_missing": True, "atol": ATOL, "rtol": RTOL}
    finally:
        model.train(mode)


def _training_resource(runtime, batch, index):
    device, model = runtime.device, runtime.model
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    budget = free + torch.cuda.memory_reserved(device)
    margin = max(1 << 30, round(.1 * total))
    params = sum(p.numel() * p.element_size() for p in model.parameters())
    adam = 2 * params + 4 * len(tuple(model.parameters()))
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    _, _, loss, _, _ = objective(runtime, batch, index)
    torch.cuda.synchronize(device)
    forward = perf_counter() - start
    start = perf_counter()
    loss.backward()
    torch.cuda.synchronize(device)
    backward = perf_counter() - start
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("A1 resource probe found a nonfinite gradient")
    allocated, reserved = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    required = max(allocated + adam + 2 * params, reserved) + margin
    model.zero_grad(set_to_none=True)
    return {"lengths": batch["lengths"].tolist(), "target": ("q", "h")[index],
            "forward_seconds": forward, "backward_seconds": backward,
            "estimated_step_compute_seconds": forward + backward, "peak_allocated": allocated,
            "peak_reserved": reserved, "device_budget_bytes": budget, "safety_margin_bytes": margin,
            "estimated_required_bytes": required, "resource_pass": required <= budget}


@torch.inference_mode()
def _deploy_resources(runtime, typical):
    model, device = runtime.model, runtime.device
    deployed, _ = deployment_reload(model)
    batches = {"B1_L128": synthetic_batch([128]), "B16_typical": typical}
    options = {"warmup": 20, "repetitions": 100}
    shapes = {}
    for name, batch in batches.items():
        inputs = checked_input(batch, device)
        n = int(inputs["lengths"].sum())
        shapes[name] = {"p_dense": timed(device, lambda: model(**inputs), n, **options),
                        "a1_scan": timed(device, lambda: deployed(**inputs), n, **options)}
    inputs = checked_input(batches["B1_L128"], device)
    state = deployed.initial_state()
    for i in range(127):
        _, state = deployed.step(state, **step_inputs(inputs, i))
    kwargs = step_inputs(inputs, 127)
    stream = timed(device, lambda: deployed.step(state, **kwargs), 1, **options)
    return {"shapes": shapes, "stream": stream, **options, "stream_position": 128, "cache_tensor_bytes": 12288,
            "scope": "device-resident supplied features to logits, synchronized FP32"}


def measure_resources(runtime, tape, dataset):
    rows = {row["dialogue_id"]: row for row in dataset}
    batches = [b for epoch in tape["train"].values() for b in epoch if len(b["dialogue_ids"]) == 16]
    batches.sort(key=lambda b: (max(len(rows[k]["utterance_ids"]) for k in b["dialogue_ids"]), b["valid_targets"]))
    typical = collate([rows[did] for did in batches[len(batches) // 2]["dialogue_ids"]])
    upper = collate([rows[did] for did in batches[-1]["dialogue_ids"]])
    longest = max(len(row["utterance_ids"]) for row in rows.values())
    samples = {"typical": typical, "largest_real_padded_batch": upper, "upper_bound": synthetic_batch([longest] * 16)}
    mode = runtime.model.training
    before = training_rng_identity(runtime.device)
    try:
        with torch.random.fork_rng(devices=[runtime.device.index]):
            training = {f"{name}_{target}": _training_resource(runtime, batch, i)
                        for name, batch in samples.items() for i, target in enumerate(("q", "h"))}
            runtime.model.eval()
            deployment = _deploy_resources(runtime, typical)
    finally:
        runtime.model.zero_grad(set_to_none=True)
        runtime.model.train(mode)
    if runtime.optimizer_steps or runtime.optimizer.state or training_rng_identity(runtime.device) != before:
        raise ValueError("A1 resource preflight advanced optimizer or RNG")
    passed = (all(item["resource_pass"] for item in training.values())
              and all(item["a1_scan"]["resource_pass"] for item in deployment["shapes"].values())
              and deployment["stream"]["resource_pass"])
    return {"training": training, "deployment": deployment, "pass": passed, "optimizer_updates": 0}
