"""DESIGN_003 P2 R2. The frozen P constructor owns shared initialization."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, RAW, SQRT2, CandidateOutput, DeepIntegrated003, PRODUCT,
    TAVOutput, build_causal_utterance_adjacency, interaction_pairs, valid_prefix,
)

TAU, DELTA, C, K, Q = sqrt(1 / 3), 0.05, 2 / 3, 6.0, 1.0
ARMS = {"P2": ("G1", "L1"), "G1L0": ("G1", "L0"), "G0L1": ("G0", "L1"),
        "RMS-only": ("RMS", "L0"), "P2-Add": ("ADD", "L1")}
REGRESSION = "G0L0-regression"
OTHER = ("A", "V")


def normalized(values, floor, *, smooth):
    """Divide by quadratic or hard RMS floor, without squaring raw values."""
    scale = values.detach().abs().amax(dim=-1, keepdim=True).clamp_min(floor)
    scaled = values / scale
    floor_scaled = floor / scale
    ms = scaled.square().mean(dim=-1, keepdim=True)
    threshold = floor_scaled.square()
    denominator = (ms + threshold if smooth else ms.clamp_min(threshold)).sqrt()
    return scaled / denominator


def radial(values):
    # A detached power-free rescaling cancels algebraically. vector_norm uses
    # the zero subgradient, including for loggable radii at the exact origin.
    scale = values.detach().abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(values.dtype).tiny)
    return (torch.linalg.vector_norm(values / scale, dim=-1, keepdim=True)
            / sqrt(values.shape[-1])) * scale


def extended_gate(values, unit):
    radius = radial(values)
    t = (radius.clamp_max(DELTA) / DELTA)
    return radial(unit) * t * (2 - t)


def bounded_weight(weight):
    scale = weight.detach().abs().amax().clamp_min(K)
    relative_k = K / scale
    scaled = weight / scale
    norm = torch.linalg.vector_norm(scaled)
    # Multiplying raw W by a scalar cap can overflow the backward reduction
    # sum(dL/dWbar * W), even when the forward result is small.
    projected = K * (scaled / norm.clamp_min(relative_k))
    return torch.where(norm >= relative_k, projected, weight)


@dataclass(frozen=True)
class P2Output(CandidateOutput):
    learning: str
    effective_weight: torch.Tensor


class P2Model(DeepIntegrated003):
    def __init__(self, arm, *, deploy=False):
        if arm != REGRESSION and arm not in ARMS:
            raise ValueError("unknown P2 R2 arm")
        super().__init__(PRODUCT, deploy=deploy)
        self.arm = arm
        self.geometry, self.learning = ARMS.get(arm, ("G0", "L0"))

    def get_extra_state(self):
        state = {"graph": "track", "depth": 4, "raw": RAW.copy(),
                 "dtype": "float32", "blocks": [*BLOCKS, "q"], "readout": [1920, 300, 300, 6],
                 "protocol": "ORIGINAL_CT_MULTIDAG_DEV", "test": "HOLD",
                 "arm": self.arm, "interaction": self.geometry,
                 "learning": None if self.deploy else self.learning,
                 "constants": [TAU, DELTA, C, K, Q], "revision": "R2"}
        state["schema"] = "merc_p2_deploy_v1" if self.deploy else "merc_p2_train_v1"
        return state

    def deployment(self):
        target = P2Model(self.arm, deploy=True).to(self.interaction.weight.device)
        state = {name: value for name, value in self.state_dict().items()
                 if not name.startswith("auxiliary_heads.")}
        target.load_state_dict({**state, "_extra_state": target.get_extra_state()})
        return target.eval()

    def _pairs(self, factors, availability):
        if self.geometry == "G0":
            return interaction_pairs(factors, availability, additive=False), {}
        bounded = self.geometry != "RMS"
        units = {m: normalized(e, TAU if bounded else 0.01, smooth=True)
                 for m, e in factors.items()}
        gates = ({m: extended_gate(factors[m], u) for m, u in units.items()}
                 if self.geometry == "ADD" else {})
        pairs = {}
        for index, m in enumerate(OTHER):
            if gates:
                value = C * (gates[m] * units["T"] + gates["T"] * units[m]) / SQRT2
            else:
                value = (C if bounded else 1 / 3) * (units["T"] * units[m])
            pairs["T" + m] = value.masked_fill(~(availability[..., 2] & availability[..., index])[..., None], 0)
        return pairs, units

    def _auxiliary(self, factors, availability, effective):
        pairs = {}
        if self.learning == "L0":
            text, extra = factors["T"], torch.cat((factors["A"], factors["V"]), dim=-1)
        else:
            directions = {m: normalized(e, DELTA, smooth=False) for m, e in factors.items()}
            text = TAU * directions["T"]
            blocks = []
            for i, (m, weight) in enumerate(zip(OTHER, effective.chunk(2, dim=1))):
                pair = ((directions["T"] * directions[m]) / 3).masked_fill(
                    ~(availability[..., 2] & availability[..., i])[..., None], 0)
                pairs[f"direction_T{m}"] = pair
                blocks.append(F.linear(pair, weight) / SQRT2)
            extra = torch.cat(blocks, dim=-1)
        return {"T": self.auxiliary_heads["T"](text), "AV": self.auxiliary_heads["AV"](extra)}, pairs

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        if self.deploy and collect_mechanism:
            raise ValueError("deployment has no diagnostic path")
        mask = valid_prefix(attention_mask)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        if any(x.device != mask.device for x in (*features.values(), lengths, speaker_ids_int)):
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64 or lengths.shape != mask.shape[:1] or not torch.equal(lengths, mask.sum(1)):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        if speaker_ids_int.dtype != torch.int64 or speaker_ids_int.shape != mask.shape:
            raise ValueError("speaker IDs must be int64 [B,L]")
        for name, values in features.items():
            if values.dtype != torch.float32 or values.shape != (*mask.shape, RAW[name]):
                raise TypeError(f"{name} features must be float32 [B,L,{RAW[name]}]")
            if not torch.isfinite(values).all() or torch.count_nonzero(values[~mask]):
                raise ValueError(f"{name} features must be finite with exact zero padding")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        elif (availability.shape != (*mask.shape, 3) or availability.dtype != torch.bool
              or availability.device != mask.device):
            raise ValueError("expected bool availability [B,L,3] on the input device")
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("invalid modality selector")
        if active_modalities is not None:
            availability = availability & mask.new_tensor([m in active_modalities for m in BLOCKS])
        availability = availability & mask[..., None]
        parts, factors = {}, {}
        for i, m in enumerate(BLOCKS):
            parts[m], factors[m] = self.encoders[m](features[m], availability[..., i])
        pairs, units = self._pairs(factors, availability)
        auxiliary_enabled = not self.deploy and (self.training or collect_mechanism)
        capped = self.geometry in ("G1", "ADD")
        weight = self.interaction.weight
        effective = bounded_weight(weight) if capped or auxiliary_enabled and self.learning == "L1" else weight
        y = F.linear(torch.cat(tuple(pairs.values()), dim=-1), effective if capped else weight) / SQRT2
        q = normalized(y, Q, smooth=True) * Q if capped else y
        h0 = torch.cat((*parts.values(), q), dim=-1)
        auxiliary, directional = self._auxiliary(factors, availability, effective) if auxiliary_enabled else ({}, {})
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        states = (h0, *self.graph_core(h0, adjacency, relations, attention_mask))
        representation = torch.cat(states, dim=-1)
        logits = self.classifier(representation) * mask[..., None]
        common = (representation, logits, logits.softmax(-1), mask, states, parts, adjacency)
        if self.deploy:
            return TAVOutput(*common)
        components = self._track_components(h0, adjacency, relations, attention_mask) if collect_mechanism else {}
        if collect_mechanism:
            pairs.update({f"u_{m}": normalized(e, TAU, smooth=True) if not units or self.geometry == "RMS" else units[m]
                          for m, e in factors.items()})
            pairs.update(directional)
        return P2Output(*common, availability, auxiliary, factors, {**pairs, "y": y, "q": q},
                        components, self.learning, effective)
