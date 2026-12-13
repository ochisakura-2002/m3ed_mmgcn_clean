"""Inference-only exact AHR fold and its standalone weight artifact."""
from hashlib import sha256
from io import BytesIO
import json
import re

import torch
from torch import nn
from torch.nn import functional as F

from models.experimental.multidag_cl_design006_pair_moment import strict_scan
from models.experimental.multidag_cl_design007_ecml import DeploymentOutput, coefficients
from models.multidag_cl.deep_integrated_003.model import BLOCKS, BOTTLENECK, FACTOR, PRIVATE, RAW, ResidualEncoder
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import streams

from .model import AHRModel, WIDTH

SCHEMA = "ahr_folded_deploy_v1"
ALGORITHM = "astra04_w1_relation_fp64_cpu_once_fp32_v1"
PARAMETERS, MATRIX_MAC, STATE_BYTES = 1608694, 2156520, 12288
SCOPES = ("synthetic_initial", "synthetic_checkpoint", "formal_best")


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def parameter_sha(state):
    records = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            raw = value.detach().cpu().contiguous()
            records[key] = [list(raw.shape), str(raw.dtype), sha256(raw.numpy().tobytes()).hexdigest()]
        else:
            records[key] = value
    return identity(records)


def validate_identity(metadata):
    if (not isinstance(metadata, dict)
            or set(metadata) != {"schema", "algorithm", "arm", "seed", "source_schema", "source_scope",
                                 "checkpoint_sha256", "source_parameters_sha256", "folded_parameters_sha256"}
            or metadata["schema"] != SCHEMA or metadata["algorithm"] != ALGORITHM
            or metadata["arm"] != "AHR" or metadata["source_schema"] != "ahr_train_v1"
            or metadata["source_scope"] not in SCOPES
            or type(metadata["seed"]) is not int
            or any(not isinstance(metadata[k], str) or not re.fullmatch("[0-9a-f]{64}", metadata[k])
                   for k in ("checkpoint_sha256", "source_parameters_sha256", "folded_parameters_sha256"))):
        raise ValueError("invalid folded deployment identity")
    streams(metadata["seed"])


class FoldedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.current = nn.Linear(WIDTH, 300, device="cpu", dtype=torch.float32)
        self.same = nn.Parameter(torch.empty(300, 4 * WIDTH, dtype=torch.float32))
        self.other = nn.Parameter(torch.empty_like(self.same))
        self.hidden = nn.Linear(300, 300, dtype=torch.float32)
        self.output = nn.Linear(300, 6, dtype=torch.float32)
        self.anchor = nn.Linear(WIDTH, 6, bias=False, dtype=torch.float32)

    def forward(self, x, c, history, first):
        current = (c[..., :, None] * x[..., None, :]).flatten(-2)
        a_c = self.current(x) + F.linear(current, self.same)
        same, other = history.unbind(-3)
        first = first[..., None, None]
        h_s = torch.where(first, same, other).flatten(-2)
        h_o = torch.where(first, other, same).flatten(-2)
        a_h = F.linear(h_s, self.same) + F.linear(h_o, self.other)
        a_u = a_c + a_h
        delta = self.hidden(a_u.relu()).relu() - self.hidden(a_c.relu()).relu()
        direct = self.anchor(x)
        return self.output(delta) + direct, a_c, a_u, delta, direct


class FoldedWeights(nn.Module):
    """Holds the retained frontend, nine folded blocks, and the retained tail."""
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleDict({m: ResidualEncoder(RAW[m], PRIVATE[m], BOTTLENECK[m]) for m in BLOCKS})
        self.interaction = nn.Linear(2 * FACTOR, FACTOR, bias=False)
        self.readout = FoldedReadout()
        self.float()
        self.requires_grad_(False)
        self.eval()

    @property
    def classifier(self):
        # TrackDeployment._current uses the first affine weight for its device check.
        return (self.readout.current,)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        expected = self.state_dict()
        if (strict is not True or assign is not False or not isinstance(state_dict, dict)
                or state_dict.keys() != expected.keys()):
            raise ValueError("folded weights require an exact tensor inventory")
        for key, ref in expected.items():
            value = state_dict[key]
            if (not isinstance(value, torch.Tensor) or value.shape != ref.shape
                    or value.dtype != torch.float32 or value.layout != torch.strided
                    or not torch.isfinite(value).all()):
                raise ValueError(f"invalid folded tensor at {key}")
        return super().load_state_dict(state_dict, strict=True)


class FoldedAHR(PTrack):
    """Only the deployment tree is held here. PTrack owns the input/state boundary."""
    def __init__(self, model, metadata):
        self.model = model
        self.identity = dict(metadata)

    @property
    def candidate(self):
        """Weight owner for the existing stream- and sequence-bound Session."""
        return self.model

    def dense(self, *, observe=False, **inputs):
        """Batch convenience entry point with Scan semantics."""
        return self.scan(observe=observe, **inputs)

    def _scan_h0(self, h0, valid, first, assigned, *, observe=False):
        initial = h0[..., None, :] * assigned[..., None]
        history = strict_scan(initial, valid)
        c = torch.cat(tuple(coefficients(valid, h0.dtype)), -1)
        logits, a_c, a_u, _, _ = self.model.readout(h0, c, history, first)
        if not torch.isfinite(torch.cat((a_c, a_u, logits), -1)).all():
            raise ValueError("nonfinite folded scan result")
        logits = logits * valid[..., None]
        result = DeploymentOutput(logits, logits.softmax(-1), valid)
        if observe:
            mixed = history + c[..., None, :, None] * initial.unsqueeze(-2)
            return result, mixed, history, c
        return result

    def _step_h0(self, state, x, slot, *, observe=False):
        first = x.new_tensor(slot == 0, dtype=torch.bool)
        initial = torch.stack((x * first, x * ~first))
        strict = torch.zeros_like(initial)
        c, inv = 1., 1. / (1 + state.count)
        histories, mixed, diagonal = [], [], []
        for i in range(4):
            strict = inv * (state.sums[i] + strict)
            c = inv * c + .1
            histories.append(strict)
            diagonal.append(c)
            if i < 3 or observe:
                mixed.append(strict + c * initial)
        c = x.new_tensor(diagonal)
        history = torch.stack(histories, 1)
        logits, a_c, a_u, _, _ = self.model.readout(x, c, history, first)
        # PTrack commits only finite logits/state. A nonfinite preactivation can be
        # hidden by ReLU, so include it in the same transactional check.
        logits = torch.where(torch.isfinite(torch.cat((a_c, a_u))).all(), logits, torch.nan)
        sums = state.sums + torch.stack([initial, *mixed[:3]])
        return (logits, sums, torch.stack(mixed, 1), history, c) if observe else (logits, sums)


def _layout(model):
    parameters = sum(p.numel() for p in model.parameters())
    linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    # Second hidden call, plus the same matrix used for current and both history matrices.
    mac = linear + model.readout.hidden.weight.numel() + 2 * model.readout.same.numel() + model.readout.other.numel()
    if (parameters, mac) != (PARAMETERS, MATRIX_MAC):
        raise ValueError("folded parameter or MAC inventory differs")


@torch.no_grad()
def convert(source, *, checkpoint_sha256, source_scope):
    """Convert a caller-authenticated native training snapshot. Return artifact bytes and identity."""
    if type(source) is not AHRModel or source.mode != "AHR" or source.deploy or source.training:
        raise ValueError("expected the original eval AHR training-tree snapshot")
    original = source.state_dict()
    source.validate_state(original)
    if any(t.dtype != torch.float32 for t in original.values() if isinstance(t, torch.Tensor)):
        raise ValueError("conversion requires original FP32 source tensors")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = FoldedWeights()
    model.encoders.load_state_dict(source.base.encoders.state_dict())
    model.interaction.load_state_dict(source.base.interaction.state_dict())
    model.readout.hidden.load_state_dict(source.classifier[2].state_dict())
    model.readout.output.load_state_dict(source.classifier[5].state_dict())
    model.readout.anchor.load_state_dict(source.anchor.state_dict())
    first = source.classifier[0]
    original_blocks = first.weight.detach().cpu().double().split(WIDTH, dim=1)
    same, other = [], []
    for block, layer in zip(original_blocks[1:], source.base.graph_core.readouts):
        r_s, r_o = layer.weight.detach().cpu().double().split(WIDTH, dim=1)
        same.append((block @ r_s).float())
        other.append((block @ r_o).float())
    model.readout.current.weight.copy_(first.weight[:, :WIDTH])
    model.readout.current.bias.copy_(first.bias)
    model.readout.same.copy_(torch.cat(same, -1))
    model.readout.other.copy_(torch.cat(other, -1))
    _layout(model)
    tensors = model.state_dict()
    model.load_state_dict(tensors)
    metadata = {"schema": SCHEMA, "algorithm": ALGORITHM, "arm": "AHR", "seed": source.seed,
                "source_schema": original["_extra_state"]["schema"], "source_scope": source_scope,
                "checkpoint_sha256": checkpoint_sha256, "source_parameters_sha256": parameter_sha(original),
                "folded_parameters_sha256": parameter_sha(tensors)}
    validate_identity(metadata)
    stream = BytesIO()
    torch.save({"identity": metadata, "weights": tensors}, stream)
    return stream.getvalue(), metadata


def load(raw, *, expected_sha256, expected_identity, device="cpu"):
    """Strict weights-only loader. Both expected identities come from the trusted conversion receipt."""
    validate_identity(expected_identity)
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("folded artifact SHA256 differs")
    payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or set(payload) != {"identity", "weights"}
            or identity(payload["identity"]) != identity(expected_identity)):
        raise ValueError("folded provenance differs")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = FoldedWeights()
    model.load_state_dict(payload["weights"])
    if parameter_sha(model.state_dict()) != expected_identity["folded_parameters_sha256"]:
        raise ValueError("folded parameter SHA256 differs")
    _layout(model)
    return FoldedAHR(model.to(device), expected_identity)
