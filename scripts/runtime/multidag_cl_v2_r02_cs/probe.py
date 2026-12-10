"""FP32 equivalence and device-resource probes on synthetic inputs only."""

from time import perf_counter

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.runtime.multidag_cl_chain04.checks import compare_paths
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_chain04.synthetic import causal_and_domain, fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy

from .pairing import Turn, generator, replay_batch
from .runtime import capture_first_affine, captured_affine, cross_session_loss, mixed_tail
from .spec import ETA

ATOL = 1e-6
RTOL = 1e-5


def affine_probe(device):
    model = DeepIntegrated003(PRODUCT).to(device).eval()
    inputs, labels = fixture(device, lengths=(9, 8, 6))
    inputs.pop("availability")
    with capture_first_affine(model.classifier) as captures:
        output = model(**inputs)
    actual = captured_affine(captures, output.mask)[output.mask]
    evidence = output.h_ta[output.mask]
    indices = torch.tensor([[1, 11], [11, 1], [12, 19], [19, 12]], device=device)
    left, right = indices.unbind(1)
    weights = torch.tensor([[.18], [.41], [.57], [.76]], device=device)
    y = labels[output.mask][left]
    shared = [(n, p) for n, p in model.named_parameters() if not n.startswith("auxiliary_heads.")]
    results = []
    for explicit in (True, False):
        complete = evidence if explicit else actual
        a, b = complete[left], complete[right]
        mixed = weights * a + (1 - weights) * b
        affine = model.classifier[0](mixed) if explicit else mixed
        logits = mixed_tail(model.classifier, affine, generator("dropout", device))
        ce = F.cross_entropy(logits, y)
        gradients = torch.autograd.grad(ce, (a, b, *[p for _, p in shared]), retain_graph=explicit)
        ends = (gradients[0] @ model.classifier[0].weight, gradients[1] @ model.classifier[0].weight) if not explicit else gradients[:2]
        results.append(dict(zip(("logits", "ce", "left_evidence_gradient", "right_evidence_gradient",
                                  *(name for name, _ in shared)), (logits, ce, *ends, *gradients[2:]))))
    errors = {}
    for name, a in results[0].items():
        b = results[1][name]
        torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL)
        errors[name] = float((a - b).detach().abs().max())
    endpoints = torch.tensor([[-2.], [1.]], device=device)
    before_relu = float(endpoints.mean().relu())
    after_relu = float(endpoints.relu().mean())
    if before_relu == after_relu:
        raise ValueError("ReLU interpolation counterexample must differ")
    return {"atol": ATOL, "rtol": RTOL, "max_abs_error": max(errors.values()), "errors": errors,
            "relu_counterexample": {"before_relu": before_relu, "after_relu": after_relu}}


def resource_probe(device, *, repeats):
    model = DeepIntegrated003(PRODUCT).to(device).train()
    cuda = device.type == "cuda"
    inputs, labels = fixture(device, lengths=(128, 103, 83, 73, 62, 59, 56, 47, 44, 39, 33, 28, 22, 17, 12, 7))
    inputs.pop("availability")
    mask = inputs["attention_mask"]
    turns = [Turn(f"{b}:{t}", label, f"Ses{b % 4 + 1:02d}", f"Ses{b % 4 + 1:02d}F", t)
             for b, row in enumerate(labels.cpu()) for t, label in enumerate(row.tolist()) if label >= 0]
    edges, weights, stats = replay_batch(turns, generator("pairing"), generator("lambda"))
    modes = {}
    for enabled in (False, True):
        times, peaks = [], []
        for iteration in range(repeats + 2):
            model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            mark = perf_counter()
            if enabled:
                with capture_first_affine(model.classifier) as captures:
                    out = model(**inputs)
            else:
                out = model(**inputs)
            ce, _ = masked_cross_entropy(out.logits_ta, labels, mask)
            losses, _ = objectives(out, labels, ce)
            loss = losses["objective"]
            if enabled:
                cs = cross_session_loss(model.classifier, captured_affine(captures, mask), mask, labels,
                                        edges, weights, generator("dropout", device))
                loss = loss + ETA * cs
                del captures, cs
            loss.backward()
            if cuda:
                torch.cuda.synchronize(device)
            if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise ValueError("nonfinite or missing synthetic GPU-probe gradient")
            if iteration >= 2:
                times.append(perf_counter() - mark)
                if cuda:
                    peaks.append(torch.cuda.max_memory_allocated(device))
            del loss, losses, out, ce
        modes["on" if enabled else "off"] = {"median_seconds": float(torch.tensor(times).median()),
                                              "peak_allocated_bytes": max(peaks) if peaks else None}
    return {"scope": "synthetic 16-dialogue V1 forward and backward without optimizer step", "repeats": repeats,
            "valid": stats["real_denominator"], "pairs": stats["pair_count"], **modes,
            "on_minus_off_allocated_bytes": modes["on"]["peak_allocated_bytes"] - modes["off"]["peak_allocated_bytes"]
            if cuda else None}


def deployment_probe(model):
    model.eval()
    device = model.classifier[0].weight.device
    dense, deploy = PTrack(model), PTrack(model.deployment())
    inputs, _ = fixture(device, lengths=(32, 13, 8))
    paths, _ = compare_paths(dense, deploy, inputs)
    if not paths["required_pass"]:
        raise ValueError("frozen Dense/Scan/Step qualification failed")
    return {"synthetic_only": True, "path_parity": paths, "causal": causal_and_domain(deploy, inputs)}


def qualification(device, *, measure=False):
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        return {**deployment_probe(DeepIntegrated003(PRODUCT).to(device)), "optimizer_updates": 0,
                "affine": affine_probe(device), "resources": resource_probe(device, repeats=10) if measure else None}
