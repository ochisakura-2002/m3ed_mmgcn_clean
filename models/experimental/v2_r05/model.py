"""Candidate A: bounded class-probability transport over strict TrackCore history."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import log, sqrt
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from models.experimental.multidag_cl_design007_ecml import availability_mask, readout, slots
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRODUCT, RAW, SQRT2, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix

RATE, CURRENT_WEIGHT = .25, .25
HEAD_PARAMETERS = (207606, 471936)
PARAMETERS = (2337538, 2336374)
ADDED_PARAMETERS, MACS = 11136, 678600


def exclusive_sum(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1].cumsum(1)), dim=1)


def strict_tracks(initial, valid, *, dense=False, observe=False):
    """[B,L,2,384] -> strict, full and exclusive C0..C3 tracks."""
    position = torch.arange(1, valid.shape[1] + 1, device=valid.device)
    scale = (valid / position.to(initial.dtype))[..., None, None]
    strict = torch.zeros_like(initial)
    full = initial
    coefficient = 1.
    if dense:
        k = (valid[..., None] & valid[:, None, :] &
             (position[:, None] >= position)).to(initial.dtype) * scale[..., 0]
        eye = torch.eye(len(position), dtype=initial.dtype, device=valid.device)
        polynomial = eye
    histories, mixed, caches = [], [], []
    for _ in range(4):
        prefix = exclusive_sum(full) if observe or not dense else None
        if dense:
            polynomial = k @ polynomial + .1 * eye
            strict = torch.einsum("bij,bjsh->bish", polynomial.tril(-1), initial)
        else:
            strict = (prefix + strict) * scale
        coefficient = coefficient * scale + .1
        full = strict + coefficient * initial
        histories.append(strict)
        if observe:
            mixed.append(full)
            caches.append(prefix * valid[..., None, None])
    return tuple(torch.stack(sequence, dim=-2) for sequence in
                 ((histories, mixed, caches) if observe else (histories,)))


@dataclass(frozen=True)
class Output:
    logits_ta: torch.Tensor
    prob_ta: torch.Tensor
    log_p: torch.Tensor
    log_t: torch.Tensor
    past_available: torch.Tensor
    mask: torch.Tensor
    availability: Optional[torch.Tensor] = None
    auxiliary: Optional[dict] = None


def transport(log_p, log_t, past_available):
    """Compute log(pM) only on eligible targets, keeping other values exact."""
    def combine(lp, lt):
        moved = torch.logsumexp(lp[..., :, None] + lt, dim=-2)
        return torch.logaddexp(lp + log(1 - RATE), moved + log(RATE))

    if type(past_available) is bool:
        return combine(log_p, log_t) if past_available else log_p
    result = log_p.clone()
    result[past_available] = combine(log_p[past_available], log_t[past_available])
    return result


def build_model(*, enabled, deploy=False):
    if type(enabled) is not bool:
        raise TypeError("R05 enabled must be bool")
    return R05(deploy=deploy) if enabled else DeepIntegrated003(PRODUCT, deploy=deploy)


class R05(DeepIntegrated003):
    def __init__(self, *, seed=100, deploy=False):
        super().__init__(PRODUCT, deploy=deploy)
        self.history_seed = seed * 10**6 + 505
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            original = self.classifier[0]
            current = nn.Linear(384, 300, dtype=torch.float32)
            past = nn.Linear(1536, 300, dtype=torch.float32)
            matrix = nn.Linear(300, 36, dtype=torch.float32)
            generator = torch.Generator(device="cpu").manual_seed(self.history_seed)
            bound = .01 / sqrt(300)
            with torch.no_grad():
                current.weight.copy_(original.weight[:, :384])
                current.bias.copy_(original.bias)
                past.weight.copy_(original.weight[:, 384:])
                past.bias.zero_()
                matrix.weight.uniform_(-bound, bound, generator=generator)
                matrix.bias.view(6, 6).zero_().fill_diagonal_(log(45))
        self.classifier[0] = current
        self.history_head = nn.Sequential(past, nn.ReLU(), matrix)

    def get_extra_state(self):
        return {**super().get_extra_state(),
                "schema": "v2_r05_deploy_v1" if self.deploy else "v2_r05_train_v1",
                "readout": [384, 300, 300, 6], "history_readout": [1536, 300, 36],
                "rate": RATE, "history_seed": self.history_seed}

    def deployment(self):
        model = R05(seed=self.history_seed // 10**6, deploy=True).to(self.classifier[0].weight.device)
        state = {name: tensor for name, tensor in self.state_dict().items()
                 if not name.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state)
        return model.eval()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        expected = self.state_dict()
        if (not strict or assign or not isinstance(state_dict, Mapping) or expected.keys() != state_dict.keys()
                or any(not isinstance(state_dict[key], torch.Tensor) or state_dict[key].dtype != value.dtype
                       or state_dict[key].shape != value.shape or state_dict[key].layout != torch.strided
                       or not torch.isfinite(state_dict[key]).all()
                       for key, value in expected.items() if isinstance(value, torch.Tensor))):
            raise ValueError("R05 checkpoint tensor schema or values differ")
        return super().load_state_dict(state_dict)

    def encode(self, features, visible):
        parts, factors = {}, {}
        for i, (name, values) in enumerate(zip(BLOCKS, features)):
            parts[name], factors[name] = self.encoders[name](values, visible[..., i])
        pairs = interaction_pairs(factors, visible, additive=False)
        q = self.interaction(torch.cat(tuple(pairs.values()), -1)) / SQRT2
        return torch.cat((*parts.values(), q), -1), factors

    def predict(self, h0, strict, same, available, valid, visible=None, auxiliary=None):
        history = torch.cat([readout(layer, strict[..., i, :], same)
                             for i, layer in enumerate(self.graph_core.readouts)], -1)
        lp = self.classifier(h0).log_softmax(-1)
        lt = self.history_head(history).unflatten(-1, (6, 6)).log_softmax(-1)
        log_pi = transport(lp, lt, available)
        if type(available) is bool:
            available = valid.new_tensor(available)
        return Output(log_pi.masked_fill(~valid[..., None], 0.), log_pi.exp().masked_fill(~valid[..., None], 0.),
                      lp.masked_fill(~valid[..., None], 0.), lt, available, valid, visible, auxiliary)

    def encoded(self, h0, valid, same, assigned, visible, *, dense=False, observe=False, auxiliary=None):
        tracks = strict_tracks(h0[..., None, :] * assigned[..., None], valid, dense=dense, observe=observe)
        available = (exclusive_sum(visible.any(-1).to(torch.int64)) > 0) & valid
        return self.predict(h0, tracks[0], same, available, valid, visible, auxiliary), tracks

    def prepare(self, *, text_features, audio_features, visual_features, lengths, speaker_ids_int,
                attention_mask, active_modalities=None, availability=None):
        valid = valid_prefix(attention_mask)
        features = (audio_features, visual_features, text_features)
        if {x.device for x in (*features, lengths, speaker_ids_int, valid)} != {self.classifier[0].weight.device}:
            raise ValueError("R05 model and inputs must share a device")
        if lengths.dtype != torch.int64 or lengths.shape != valid.shape[:1] or not torch.equal(lengths, valid.sum(1)):
            raise ValueError("lengths must match the valid prefix")
        if (speaker_ids_int.dtype != torch.int64 or speaker_ids_int.shape != valid.shape
                or (valid & (speaker_ids_int < 0)).any()):
            raise ValueError("invalid speaker IDs")
        if availability is not None and availability.device != valid.device:
            raise ValueError("availability must share the input device")
        visible = availability_mask(valid, availability, active_modalities)
        same, assigned = slots(valid, speaker_ids_int)
        for name, x in zip(BLOCKS, features):
            if x.dtype != torch.float32 or x.shape != (*valid.shape, RAW[name]):
                raise ValueError(f"invalid {name} input")
            if not torch.isfinite(x).all() or torch.count_nonzero(x[~valid]):
                raise ValueError(f"{name} input requires finite values and exact zero padding")
        h0, factors = self.encode(features, visible)
        return h0, valid, same, assigned, visible, factors

    def forward(self, *, collect_mechanism=False, **inputs):
        *prepared, factors = self.prepare(**inputs)
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), -1))}
        return self.encoded(*prepared, auxiliary=auxiliary)[0]
