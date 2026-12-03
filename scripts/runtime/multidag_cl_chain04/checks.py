"""Numerical, causal and schema checks for the deployed P-Track interfaces."""

from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import torch

from models.experimental.multidag_cl_design007_ecml import ATOL, RTOL
from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from models.multidag_cl.graph_core_variants.common import row_operator
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy

from .integration import FEATURES, PTrack


FIELDS = ("h0", "track_states", "strict_history", "current_coeff", "speaker_slot", "valid",
          "availability", "history_speaker_seen", "history_block_available", "speaker_ids_int")
NUMERIC = ("h0", "track_states", "strict_history", "current_coeff")


def new_model(seed, *, deploy=False):
    if type(seed) is not int:
        raise ValueError("expected an explicit registered seed")
    if seed == 100:
        return DeepIntegrated003(PRODUCT, deploy=deploy)
    return SeededTrack(PRODUCT, seed=seed, deploy=deploy)


def snapshot_identity(state):
    snapshot = cpu_snapshot(state)
    return {"extra_state": snapshot["_extra_state"], "tensors": {
        k: {"shape": list(t.shape), "dtype": str(t.dtype),
            "sha256": sha256(t.contiguous().numpy().tobytes()).hexdigest()}
        for k, t in snapshot.items() if isinstance(t, torch.Tensor)
    }}


def _strict_load(model, state):
    expected = model.state_dict()
    if not isinstance(state, Mapping) or expected.keys() != state.keys():
        raise ValueError("checkpoint state keys differ from the original schema")
    if json.dumps(state["_extra_state"], sort_keys=True) != json.dumps(expected["_extra_state"], sort_keys=True):
        raise ValueError("checkpoint metadata types or values differ from the original schema")
    model.set_extra_state(state["_extra_state"])
    for key, target in expected.items():
        if key == "_extra_state":
            continue
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != target.dtype or value.shape != target.shape
                or value.layout != torch.strided or not torch.isfinite(value).all()):
            raise ValueError(f"invalid original checkpoint tensor {key}")
    model.load_state_dict(state, strict=True)


def load_verified(path, expected_hash):
    """Original Best contains NumPy/Python RNG objects. Bind bytes before trusted load."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"registered checkpoint SHA256 differs: {Path(path).name}")
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=False)


def certify_weights(seed, checkpoint, deployment, device):
    train = new_model(seed)
    if not isinstance(checkpoint, Mapping) or "model_state_dict" not in checkpoint:
        raise ValueError("expected the original Best checkpoint envelope")
    _strict_load(train, checkpoint["model_state_dict"])
    train.to(device).eval()
    before = snapshot_identity(train.state_dict())
    if before != snapshot_identity(checkpoint["model_state_dict"]):
        raise ValueError("training state changed during strict load or device transfer")
    original = train.deployment()
    deployed = new_model(seed, deploy=True).to(device).eval()
    _strict_load(deployed, deployment)
    registered = snapshot_identity(deployment)
    restored = snapshot_identity(deployed.state_dict())
    projected = snapshot_identity(original.state_dict())
    removed = set(before["tensors"]) - set(restored["tensors"])
    expected_removed = {f"auxiliary_heads.{head}.{field}" for head in ("T", "AV")
                        for field in ("weight", "bias")}
    if (registered != restored or restored != projected or removed != expected_removed
            or {k: t for k, t in before["tensors"].items() if k not in removed} != restored["tensors"]
            or before != snapshot_identity(train.state_dict())):
        raise ValueError("original deployment projection or tensor identity differs")
    return PTrack(train), PTrack(deployed), {
        "seed": seed, "training": before, "deployment": restored, "auxiliary_removed": sorted(removed),
        "strict_native_schema": True, "snapshot_device": "cpu", "model_device": str(device),
    }


def difference(actual, reference):
    if actual.shape != reference.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("comparison shapes differ or contain nonfinite values")
    actual, reference = actual.double(), reference.double()
    delta = (actual - reference).abs()
    tolerance = ATOL + RTOL * reference.abs()
    bad = delta > tolerance
    return {"values": actual.numel(), "outside": int(bad.sum()),
            "max_absolute": float(delta.max()) if delta.numel() else 0.,
            "max_tolerance_ratio": float((delta / tolerance).max()) if delta.numel() else 0.}


def step_rows(inputs):
    """Prepare device-resident feature views and host speaker IDs once."""
    lengths = inputs["lengths"].tolist()
    ids = inputs["speaker_ids_int"].tolist()
    visible = inputs.get("availability")
    return [[{**{k: inputs[k][b, t] for k in FEATURES}, "speaker_id": ids[b][t],
              "availability": None if visible is None else visible[b, t],
              "active_modalities": inputs.get("active_modalities")}
             for t in range(length)] for b, length in enumerate(lengths)]


def stream(interface, inputs, dense_views):
    result = dense_views.h0.new_zeros((*dense_views.valid.shape, 6))
    views = {name: torch.zeros_like(getattr(dense_views, name)) for name in FIELDS}
    storage = []
    for b, rows in enumerate(step_rows(inputs)):
        state = interface.initial_state(track_support=True)
        for t, row in enumerate(rows):
            result[b, t], state, observation = interface.step(state, **row, observe=True)
            for name in FIELDS:
                views[name][b, t] = getattr(observation, name)
        storage.append(state.storage_bytes())
    views["speaker_slot"].masked_fill_(~dense_views.valid, -1)
    return result, views, storage


@torch.inference_mode()
def compare_paths(dense, deploy, inputs):
    original, reference = dense.dense(**inputs, observe=True)
    restored = deploy.dense(**inputs)
    scan, scan_views = deploy.scan(**inputs, observe=True)
    step, step_views, storage = stream(deploy, inputs, reference)
    valid = original.mask
    records = {}
    for name, logits, views in (("scan", scan.logits_ta, vars(scan_views)), ("step", step, step_views)):
        numeric = {k: difference(views[k][valid], getattr(reference, k)[valid]) for k in NUMERIC}
        metadata = {k: torch.equal(views[k][valid], getattr(reference, k)[valid])
                    for k in FIELDS if k not in NUMERIC}
        metadata["padding"] = all(not torch.count_nonzero(views[k][~valid]) for k in
                                  (*NUMERIC, "valid", "availability", "history_speaker_seen",
                                   "history_block_available"))
        metadata["padding"] &= bool((views["speaker_slot"][~valid] == -1).all()
                                    and not torch.count_nonzero(logits[~valid]))
        records[name] = {"numeric": numeric, "metadata": metadata,
                         "logits": difference(logits[valid], original.logits_ta[valid]),
                         "argmax_changes": int((logits[valid].argmax(-1) !=
                                                original.logits_ta[valid].argmax(-1)).sum())}
    records["deploy_dense_equal"] = torch.equal(restored.logits_ta, original.logits_ta)
    records["state_storage"] = storage
    records["required_pass"] = records["deploy_dense_equal"] and all(
        row["logits"]["outside"] == row["argmax_changes"] == 0 and all(row["metadata"].values())
        and row["numeric"]["current_coeff"]["outside"] == 0
        for row in (records["scan"], records["step"]))
    records["all_native_tensor_bounds_pass"] = all(
        not result["outside"] for name in ("scan", "step") for result in records[name]["numeric"].values())
    return records, {"dense": original.logits_ta, "scan": scan.logits_ta, "step": step}


@torch.inference_mode()
def fixed_h0(interface, inputs):
    # Use the actual frozen dense graph/readout as the independent fixed-h0 reference.
    output, views = interface.dense(**inputs, observe=True)
    x, valid = views.h0, views.valid
    first = valid & (views.speaker_slot == 0)
    assigned = torch.stack((first, valid & ~first), -1)
    core = interface.model.graph_core
    relations = interface.model.relation_builder.build(inputs["speaker_ids_int"], inputs["attention_mask"])
    layer_states = core(x, output.adjacency, relations, inputs["attention_mask"])
    expected = interface.model.classifier(torch.cat((x, *layer_states), -1)) * valid[..., None]
    operator = row_operator(output.adjacency, valid, self_terms=True)
    sources = x[..., None, :] * assigned[..., None]
    dense_tracks = interface._dense_tracks(sources, operator)
    identity = torch.diag_embed(valid.double())
    kernel = operator.double()
    weights, strict = identity, []
    for _ in core.readouts:
        weights = kernel @ weights + core.initial_residual * identity
        strict.append(torch.einsum("btj,bjsd->btsd", weights.tril(diagonal=-1), sources.double()))
    dense_history = torch.stack(strict, dim=3)
    scan, mixed, history, c = interface._scan_h0(x, valid, first, assigned, observe=True)
    logits, step_mixed, step_history, step_c = [torch.zeros_like(t) for t in
                                               (expected, mixed, history, c)]
    for b, length in enumerate(inputs["lengths"].tolist()):
        state = interface.initial_state()
        for t, slot in enumerate(views.speaker_slot[b, :length].tolist()):
            values = interface._step_h0(state, x[b, t], slot, observe=True)
            logits[b, t], sums, step_mixed[b, t], step_history[b, t], step_c[b, t] = values
            state = type(state)(sums, t + 1)
    comparisons = {}
    for name, current, ref in (
            ("scan_mixed", mixed, dense_tracks), ("step_mixed", step_mixed, dense_tracks),
            ("scan_direct_history", history, dense_history), ("step_direct_history", step_history, dense_history),
            ("step_coefficient", step_c, c),
            ("scan_logits", scan.logits_ta, expected), ("step_logits", logits, expected)):
        comparisons[name] = difference(current, ref)
    return comparisons


def training_identity(seed, inputs, labels):
    device = labels.device
    before = torch.get_rng_state()
    reference, candidate = new_model(seed).to(device).train(), new_model(seed).to(device).train()
    initialization = snapshot_identity(reference.state_dict())
    if initialization != snapshot_identity(candidate.state_dict()) or not torch.equal(before, torch.get_rng_state()):
        raise ValueError("original initialization or RNG identity differs")
    outputs = []
    for model, call in ((reference, reference), (candidate, PTrack(candidate).dense)):
        with torch.random.fork_rng(devices=[]):
            dropout = []
            handle = model.classifier[4].register_forward_hook(
                lambda _, args, result: dropout.append((args[0].detach().clone(), result.detach().clone())))
            try:
                result = call(**inputs) if model is reference else call(**inputs, observe=True)[0]
            finally:
                handle.remove()
            rng = torch.get_rng_state()
            ce, _ = masked_cross_entropy(result.logits_ta, labels, result.mask)
            losses, counts = objectives(result, labels, ce)
            main = torch.autograd.grad(ce, tuple(model.parameters()), allow_unused=True, retain_graph=True)
            total = torch.autograd.grad(losses["objective"], tuple(model.parameters()), allow_unused=True)
            outputs.append((result, losses, counts, rng, dropout, main, total))
    a, b = outputs
    matched = (torch.equal(a[0].logits_ta, b[0].logits_ta) and a[2] == b[2]
               and a[1].keys() == b[1].keys() and all(torch.equal(v, b[1][k]) for k, v in a[1].items())
               and torch.equal(a[3], b[3]) and not torch.equal(a[3], before)
               and len(a[4]) == len(b[4]) == 1
               and all(torch.equal(x, y) for x, y in zip(a[4][0], b[4][0]))
               and tuple(dict(reference.named_parameters())) == tuple(dict(candidate.named_parameters()))
               and all(x is y if x is None or y is None else torch.equal(x, y)
                       for aa, bb in zip(a[5:], b[5:]) for x, y in zip(aa, bb))
               and snapshot_identity(candidate.state_dict()) == initialization
               and torch.equal(before, torch.get_rng_state()))
    if not matched:
        raise ValueError("original Dense, L0, Dropout, RNG or per-parameter gradients differ")
    return {"seed": seed, "supports": a[2], "parameters": sum(p.numel() for p in candidate.parameters()),
            "parameter_tensors": len(tuple(candidate.parameters())), "dropout_calls": 1,
            "main_ce_l0_gradients_bitwise_equal": True, "rng_equal": True, "initialization": initialization}
