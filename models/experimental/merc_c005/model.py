"""C005 uses the frozen P-Track modules with separate local and graph inputs."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRODUCT, RAW, SQRT2, CandidateOutput, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix

ARM = "C005"
CONDITIONAL_WEIGHT = 0.5
PARAMETERS = (2328027, 2326863)


def helmert():
    basis = torch.zeros(6, 5, dtype=torch.float64, device="cpu")
    for j in range(1, 6):
        scale = sqrt(j * (j + 1))
        basis[:j, j - 1] = 1 / scale
        basis[j, j - 1] = -j / scale
    return basis.float()


def previous_positions(mask, first_slot):
    """Return one-based gather indices, with the zero row reserved for no edge."""
    position = 1 + torch.arange(mask.size(1), device=mask.device)
    slots = torch.stack((first_slot, mask & ~first_slot), dim=1)
    seen = torch.cummax(position * slots, dim=-1).values
    prior = F.pad(seen[..., :-1], (1, 0))
    return torch.where(first_slot, prior[:, 0], prior[:, 1]).masked_fill(~mask, 0)


def gather_previous(values, indices):
    sentinel = values.new_zeros((values.size(0), 1, *values.shape[2:]))
    batch = torch.arange(values.size(0), device=values.device)[:, None]
    return torch.cat((sentinel, values), dim=1)[batch, indices]


def change_pairs(factors, availability, previous):
    previous_availability = gather_previous(availability, previous)
    available_at_both = availability & previous_availability
    support = available_at_both[..., :2] & available_at_both[..., 2:]
    delta = {name: value - gather_previous(value, previous) for name, value in factors.items()}
    changes = tuple((0.5 * (delta["T"] * delta[name])).masked_fill(~support[..., i, None], 0)
                    for i, name in enumerate(("A", "V")))
    return changes, support


def pair_scores(unary, previous_unary, potential):
    association = previous_unary.log_softmax(-1).unsqueeze(-1) + potential
    correction = association.logsumexp(dim=-2)
    return unary + correction, association + unary.unsqueeze(-2), correction


def current_readouts(payload, core):
    """Compute the exact diagonal contribution using the native same-slot weights."""
    width = core.hidden_dim
    inverse_position = torch.arange(1, payload.size(1) + 1, device=payload.device,
                                    dtype=payload.dtype).reciprocal()
    alpha = torch.ones_like(inverse_position)
    current = []
    for readout in core.readouts:
        alpha = alpha * inverse_position + core.initial_residual
        current.append(alpha[:, None] * F.linear(payload, readout.weight[:, :width]))
    return torch.cat(current, dim=-1)


@dataclass(frozen=True)
class C005Output(CandidateOutput):
    payload: torch.Tensor
    unary: torch.Tensor
    previous: torch.Tensor
    previous_unary: torch.Tensor
    has_previous: torch.Tensor
    edge_support: torch.Tensor
    coefficients: torch.Tensor
    potential: torch.Tensor
    pair_scores: torch.Tensor
    correction: torch.Tensor


class LabelAssociation(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(25, 64, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.zeros(25, dtype=torch.float32, device=device))
        self.register_buffer("helmert", helmert().to(device))

    def potential(self, coefficients):
        return (self.helmert @ coefficients.unflatten(-1, (5, 5))) @ self.helmert.T

    def forward(self, changes):
        coefficients = F.linear(changes, self.weight, self.bias)
        return coefficients, self.potential(coefficients)


class C005(DeepIntegrated003):
    def __init__(self, native):
        if type(native) is not DeepIntegrated003 or native.arm != PRODUCT:
            raise ValueError("C005 requires the native P-Track module tree")
        nn.Module.__init__(self)
        self.arm, self.deploy, self.w100_fixture = native.arm, native.deploy, native.w100_fixture
        self.graph_width, self.relation_builder = native.graph_width, native.relation_builder
        self.export_mechanism = False
        for name, child in native.named_children():
            self.add_module(name, child)
        self.association = LabelAssociation(next(native.parameters()).device)
        self.train(native.training)

    def get_extra_state(self):
        return {**super().get_extra_state(), "candidate": ARM, "coordinate_version": 1,
                "local_blocks": [*BLOCKS, "q"], "payload_blocks": [*BLOCKS, "d"],
                "previous": "strict_same_speaker_previous_utterance", "basis": "helmert_6x5_fp32_v1",
                "conditional_weight": None if self.deploy else CONDITIONAL_WEIGHT}

    def deployment(self):
        model = make_model(enabled=True, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths, speaker_ids_int,
                attention_mask, active_modalities=None, availability=None, collect_mechanism=False):
        if attention_mask.dtype != torch.bool:
            raise TypeError("C005 expects a bool attention mask")
        mask = valid_prefix(attention_mask)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        if {x.device for x in (*features.values(), lengths, speaker_ids_int, mask)} != {mask.device}:
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64 or lengths.shape != mask.shape[:1] or not torch.equal(lengths, mask.sum(1)):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        relations = self.relation_builder.build(speaker_ids_int, mask)
        if (speaker_ids_int[~mask] != -1).any():
            raise ValueError("padded speaker IDs must equal -1")
        first = relations.same_speaker[:, 0, :] & mask
        if not torch.equal((first[:, :, None] == first[:, None, :]) & mask[:, :, None] & mask[:, None, :],
                           relations.same_speaker):
            raise ValueError("C005 supports at most two speaker groups")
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
            availability = availability & mask.new_tensor([name in active_modalities for name in BLOCKS])
        availability = availability & mask[..., None]

        parts, factors = {}, {}
        for i, name in enumerate(BLOCKS):
            parts[name], factors[name] = self.encoders[name](features[name], availability[..., i])
        interactions = interaction_pairs(factors, availability, additive=False)
        q = self.interaction(torch.cat(tuple(interactions.values()), dim=-1)) / SQRT2
        previous = previous_positions(mask, first)
        has_previous = previous != 0
        (g_ta, g_tv), support = change_pairs(factors, availability, previous)
        d = self.interaction(torch.cat((g_ta, g_tv), dim=-1)) / SQRT2
        interactions.update(q=q, d=d, g_TA=g_ta, g_TV=g_tv)
        local = torch.cat((*parts.values(), q), dim=-1)
        payload = torch.cat((*parts.values(), d), dim=-1)
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        states = (local, *self.graph_core(payload, adjacency, relations, mask))
        representation = torch.cat(states, dim=-1)
        unary = self.classifier(representation).masked_fill(~mask[..., None], 0)
        previous_unary = gather_previous(unary, previous)
        coefficients, potential = self.association(d)
        coefficients = coefficients.masked_fill(~has_previous[..., None], 0)
        potential = potential.masked_fill(~has_previous[..., None, None], 0)
        corrected, scores, correction = pair_scores(unary, previous_unary, potential)
        logits = torch.where(has_previous[..., None], corrected, unary)
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        if logits.dtype != torch.float32:
            raise TypeError("C005 requires FP32 computation")
        if not torch.stack([torch.isfinite(v).all() for v in (representation, payload, scores, logits)]).all():
            raise ValueError("nonfinite C005 representation or label-pair score")
        readouts = {}
        if collect_mechanism or self.export_mechanism:
            current = current_readouts(payload, self.graph_core)
            strict = torch.cat(states[1:], dim=-1) - current
            # The first valid row has no strict past. Suppress its subtraction noise.
            strict = torch.cat((torch.zeros_like(strict[:, :1]), strict[:, 1:]), dim=1)
            readouts = {"current": current, "strict": strict}
        return C005Output(representation, logits, logits.softmax(-1), mask, states, parts, adjacency,
                          availability, auxiliary, factors, interactions, readouts, payload, unary, previous,
                          previous_unary, has_previous, support, coefficients, potential, scores, correction)


def make_model(*, enabled=False, deploy=False, native=None):
    if native is None:
        native = DeepIntegrated003(PRODUCT, deploy=deploy)
    return C005(native) if enabled else native
