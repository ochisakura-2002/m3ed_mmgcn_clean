"""R04 source-conditioned P-Track with the frozen V1 encoders and graph."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.experimental.multidag_cl_design007_ecml import availability_mask, slots
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRIVATE, PRODUCT, RAW, SQRT2, CandidateOutput, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix


PRIVATE_WIDTHS = tuple(PRIVATE[m] for m in BLOCKS)
PRIVATE_WIDTH = sum(PRIVATE_WIDTHS)
WIDTH, RANK, HIDDEN, PRIVATE_SEED = 384, 32, 300, 10000404
P_NAMES = ("P_C", "P_S", "P_O")
J_NAMES = ("J_S", "J_O")
NEW_NAMES = (*P_NAMES, *J_NAMES)
ADDED_PARAMETERS = 51968
PARAMETERS = (2378370, 2377206)


def exclusive_prefix(values):
    return torch.cat((torch.zeros_like(values[:, :1]), values[:, :-1].cumsum(1)), dim=1)


def prefixes(h0, assigned, visible):
    """C0 private slice and the six modality counts before each utterance."""
    source = assigned[..., None]
    sums = exclusive_prefix(h0[..., None, :PRIVATE_WIDTH] * source)
    counts = exclusive_prefix((visible[..., None, :] & source).to(torch.int64))
    return sums, counts


@dataclass(frozen=True)
class Condition:
    sums: torch.Tensor
    counts: torch.Tensor
    means: torch.Tensor
    delta: torch.Tensor
    other: torch.Tensor
    same_support: torch.Tensor
    other_support: torch.Tensor
    u: torch.Tensor
    d: torch.Tensor
    e: torch.Tensor
    q_s: torch.Tensor
    q_o: torch.Tensor
    injection_s: torch.Tensor
    injection_o: torch.Tensor


@dataclass(frozen=True)
class R04Output(CandidateOutput):
    condition: Condition
    base_hidden: torch.Tensor


def build_model(*, enabled, deploy=False):
    if type(enabled) is not bool:
        raise TypeError("R04 enabled must be a boolean")
    return R04(deploy=deploy) if enabled else DeepIntegrated003(PRODUCT, deploy=deploy)


class R04(DeepIntegrated003):
    def __init__(self, *, deploy=False):
        super().__init__(PRODUCT, deploy=deploy)
        generator = torch.Generator(device="cpu").manual_seed(PRIVATE_SEED)
        for name, fan_in in zip(P_NAMES, (WIDTH, PRIVATE_WIDTH, PRIVATE_WIDTH)):
            bound = 1 / sqrt(fan_in)
            weight = torch.empty((RANK, fan_in), dtype=torch.float32, device="cpu")
            weight.uniform_(-bound, bound, generator=generator)
            self.register_parameter(name, nn.Parameter(weight))
        for name in J_NAMES:
            self.register_parameter(name, nn.Parameter(torch.zeros(HIDDEN, RANK, dtype=torch.float32, device="cpu")))
        modality = [idx for idx, width in enumerate(PRIVATE_WIDTHS) for _ in range(width)]
        self.register_buffer("private_modality", torch.tensor(modality, device="cpu"), persistent=False)

    def get_extra_state(self):
        return {**super().get_extra_state(),
                "schema": "v2_r04_deploy_v1" if self.deploy else "v2_r04_train_v1",
                "source_condition": {"rank": RANK, "seed": PRIVATE_SEED, "order": list(NEW_NAMES),
                                     "injection": "second_affine_before_relu", "state": "C0-C3_plus_int64_2x3"}}

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if not strict or assign:
            raise ValueError("R04 requires strict loading into the declared model schema")
        expected = self.state_dict()
        if not isinstance(state_dict, Mapping) or expected.keys() != state_dict.keys() or any(
            not isinstance(state_dict[key], torch.Tensor) or state_dict[key].shape != value.shape
            or state_dict[key].dtype != value.dtype or state_dict[key].layout != torch.strided
            or not torch.isfinite(state_dict[key]).all()
            for key, value in expected.items() if isinstance(value, torch.Tensor)
        ):
            raise ValueError("R04 checkpoint tensor keys, shapes, dtypes or values differ from the schema")
        return super().load_state_dict(state_dict, strict=True)

    def set_extra_state(self, state):
        if json.dumps(state, sort_keys=True) != json.dumps(self.get_extra_state(), sort_keys=True):
            raise ValueError("R04 checkpoint metadata differs from the declared schema")

    def deployment(self):
        model = R04(deploy=True).to(self.P_C.device)
        state = {key: value for key, value in self.state_dict().items() if not key.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state)
        return model.eval()

    def condition(self, h0, visible, first, sums, counts):
        expanded = self.private_modality
        means = sums / counts.clamp_min(1).to(dtype=h0.dtype).index_select(-1, expanded)
        mu0, mu1 = means.unbind(-2)
        n0, n1 = (counts > 0).unbind(-2)
        first = first[..., None]
        same_support = visible & torch.where(first, n0, n1)
        other_support = torch.where(first, n1, n0)
        delta = (h0[..., :PRIVATE_WIDTH] - torch.where(first, mu0, mu1)).masked_fill(
            ~same_support.index_select(-1, expanded), 0)
        other = torch.where(first, mu1, mu0).masked_fill(~other_support.index_select(-1, expanded), 0)
        u, d, e, q_s, q_o = self.interactions_from(h0, delta, other)
        return Condition(sums, counts, means, delta, other, same_support, other_support,
                         u, d, e, q_s, q_o, F.linear(q_s, self.J_S), F.linear(q_o, self.J_O))

    def interactions_from(self, h0, delta, other):
        u = F.linear(h0, self.P_C).tanh()
        d = F.linear(delta, self.P_S).tanh()
        e = F.linear(other, self.P_O).tanh()
        q_s = u * d
        q_o = (0.5 * (u + q_s)) * e
        return u, d, e, q_s, q_o

    def classify(self, representation, terms):
        w1, relu1, w2, relu2, dropout, w3 = self.classifier
        base = w2(relu1(w1(representation)))
        injected = base + terms.injection_s + terms.injection_o
        return w3(dropout(relu2(injected))), base

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        features = (audio_features, visual_features, text_features)
        if {x.device for x in (*features, lengths, speaker_ids_int, mask)} != {mask.device}:
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64 or lengths.shape != mask.shape[:1] or not torch.equal(lengths, mask.sum(1)):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        if (speaker_ids_int.dtype != torch.int64 or speaker_ids_int.shape != mask.shape
                or (mask & (speaker_ids_int < 0)).any()):
            raise ValueError("valid speaker IDs must be nonnegative int64 [B,L]")
        visible = availability_mask(mask, availability, active_modalities)
        private, factors = {}, {}
        for i, (name, values) in enumerate(zip(BLOCKS, features)):
            if values.dtype != torch.float32 or values.shape != (*mask.shape, RAW[name]):
                raise TypeError(f"{name} features must be float32 [B,L,{RAW[name]}]")
            if not torch.isfinite(values).all() or torch.count_nonzero(values[~mask]):
                raise ValueError(f"{name} features must be finite with exact zero padding")
            private[name], factors[name] = self.encoders[name](values, visible[..., i])
        interactions = interaction_pairs(factors, visible, additive=False)
        interactions["q"] = self.interaction(torch.cat(tuple(interactions.values()), -1)) / SQRT2
        h0 = torch.cat((*private.values(), interactions["q"]), -1)
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), -1))}
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        states = (h0, *self.graph_core(h0, adjacency, relations, attention_mask))
        representation = torch.cat(states, -1)
        first, assigned = slots(mask, speaker_ids_int)
        sums, counts = prefixes(h0, assigned, visible)
        terms = self.condition(h0, visible, first, sums * mask[..., None, None], counts * mask[..., None, None])
        logits, base = self.classify(representation, terms)
        logits = logits * mask[..., None]
        components = self._track_components(h0, adjacency, relations, attention_mask) if collect_mechanism else {}
        return R04Output(representation, logits, logits.softmax(-1), mask, states, private, adjacency,
                         visible, auxiliary, factors, interactions, components, terms, base)
