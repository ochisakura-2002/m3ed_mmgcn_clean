"""Experimental V2-R01-R with task-conditioned pairs and exclusive turn history."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, FACTOR, PRIVATE, PRODUCT, RAW, SEEDS, SQRT2, DeepIntegrated003,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.ta_v0 import LABEL_VOCAB

from .history import BANDS, SUPPORT, WIDTH, HistoryState, history_rows, speaker_slots

ARM = "V2-R01-R"
SEED = SEEDS["shared"]
ADDED_SEED = 10000304
PAIRS = ("TA", "TV", "AV")
RELATION_WIDTH = 2 * (WIDTH + SUPPORT)
PARAMETERS = 1625036


def helmert():
    rows = torch.zeros(5, 6, dtype=torch.float32, device="cpu")
    for i in range(1, 6):
        norm = sqrt(i * (i + 1))
        rows[i - 1, :i] = 1 / norm
        rows[i - 1, i] = -i / norm
    return rows


def condition(left, right, basis):
    return torch.cat((F.linear((left + right) * 0.5 - 1 / 6, basis),
                      F.linear(left - right, basis)), dim=-1)


@dataclass(frozen=True)
class CurrentEvidence:
    values: torch.Tensor
    support: torch.Tensor
    availability: torch.Tensor
    unimodal_logits: dict
    factors: dict
    products: dict
    gates: dict


@dataclass(frozen=True)
class Output:
    logits_ta: torch.Tensor
    prob_ta: torch.Tensor
    mask: torch.Tensor
    h_ta: torch.Tensor
    current_affine: torch.Tensor
    current: CurrentEvidence
    relations: torch.Tensor


class V2R01R(nn.Module):
    def __init__(self):
        super().__init__()
        # Use the actual frozen constructor, with its original RNG order,
        # to obtain shared random tensors. No trained weights enter here.
        v1 = DeepIntegrated003(PRODUCT)
        self.encoders = v1.encoders
        self.register_buffer("helmert", helmert(), persistent=False)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.heads = nn.ModuleDict({m: nn.Linear(PRIVATE[m], 6) for m in BLOCKS})
            self.gates = nn.ModuleDict({pair: nn.Linear(10, FACTOR) for pair in PAIRS})
            self.pair_projections = nn.ModuleDict({
                pair: nn.Linear(FACTOR, FACTOR, bias=False) for pair in PAIRS})
            self.current_readout = nn.Linear(WIDTH + 3, 300)
            self.history_readouts = nn.ModuleList(nn.Linear(RELATION_WIDTH, 300, bias=False) for _ in BANDS)
        self.hidden, self.dropout, self.head = (v1.classifier[i] for i in (2, 4, 5))
        self._reset_added(v1)
        self.float()

    @torch.no_grad()
    def _reset_added(self, v1):
        generator = torch.Generator(device="cpu").manual_seed(ADDED_SEED)
        for m, head in self.heads.items():
            bound = 1 / sqrt(PRIVATE[m])
            head.weight.uniform_(-bound, bound, generator=generator)
            head.bias.uniform_(-bound, bound, generator=generator)
        bound = 1 / sqrt(5 * RELATION_WIDTH)
        for layer in self.history_readouts:
            layer.weight.uniform_(-bound, bound, generator=generator)
        for gate in self.gates.values():
            gate.weight.zero_()
            gate.bias.zero_()
        for index, pair in enumerate(("TA", "TV")):
            self.pair_projections[pair].weight.copy_(
                v1.interaction.weight[:, index * FACTOR:(index + 1) * FACTOR])
        self.pair_projections["AV"].weight.zero_()
        self.current_readout.weight[:, :WIDTH].copy_(v1.classifier[0].weight[:, :WIDTH])
        self.current_readout.weight[:, WIDTH:].zero_()
        self.current_readout.bias.copy_(v1.classifier[0].bias)

    def get_extra_state(self):
        return {"schema": "multidag_cl_v2_r01_r_v1", "arm": ARM, "seed": SEED, "added_seed": ADDED_SEED,
                "labels": list(LABEL_VOCAB), "bands": [list(band) for band in BANDS], "dtype": "float32"}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("V2-R01-R model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.set_extra_state(state_dict.get("_extra_state"))
        expected = self.state_dict()
        if (not strict or expected.keys() != state_dict.keys()
                or any(not isinstance(state_dict[key], torch.Tensor) or state_dict[key].dtype != value.dtype
                       or state_dict[key].shape != value.shape for key, value in expected.items()
                       if isinstance(value, torch.Tensor))):
            raise ValueError("V2-R01-R state keys, dtypes or shapes differ")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _availability(self, valid, availability, active_modalities):
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("invalid modality selector")
        if availability is None:
            availability = valid[..., None].expand(*valid.shape, 3)
        elif (availability.shape != (*valid.shape, 3) or availability.dtype != torch.bool
              or availability.device != valid.device):
            raise ValueError("invalid bool A/V/T availability mask")
        if active_modalities is not None:
            availability = availability & valid.new_tensor([m in active_modalities for m in BLOCKS])
        return availability & valid[..., None]

    def encode(self, features, availability):
        """The input contract is checked by forward or step before encoding."""
        parts, factors, logits = {}, {}, {}
        visible = dict(zip(BLOCKS, availability.unbind(-1)))
        for m in BLOCKS:
            clean = features[m].masked_fill(~visible[m][..., None], 0)
            parts[m], factors[m] = self.encoders[m](clean, visible[m])
            logits[m] = self.heads[m](parts[m])
        posterior = {m: logits[m].softmax(-1) for m in BLOCKS}
        products, gates, supports = {}, {}, []
        for pair in PAIRS:
            m, n = pair
            features_mn = condition(posterior[m], posterior[n], self.helmert).detach()
            gates[pair] = 1 + 0.5 * self.gates[pair](features_mn).tanh()
            support = visible[m] & visible[n]
            products[pair] = (factors[m] * factors[n] * gates[pair]).masked_fill(~support[..., None], 0)
            supports.append(support)
        q = sum(self.pair_projections[pair](products[pair]) for pair in PAIRS) / SQRT2
        support = torch.cat((availability, torch.stack(supports, dim=-1).any(-1, keepdim=True)), dim=-1)
        return CurrentEvidence(torch.cat((*parts.values(), q), dim=-1), support,
                               availability, logits, factors, products, gates)

    def _preactivation(self, current, relations):
        current_affine = self.current_readout(torch.cat((current.values, current.availability.float()), dim=-1))
        full_affine = current_affine + sum(layer(relations[..., i, :])
                                           for i, layer in enumerate(self.history_readouts))
        return current_affine, full_affine

    def classify(self, affine, *, main):
        hidden = F.relu(self.hidden(F.relu(affine)))
        return self.head(self.dropout(hidden) if main else hidden)

    def _check_inputs(self, features, valid):
        device = self.current_readout.weight.device
        if torch.is_autocast_enabled(device.type) or self.current_readout.weight.dtype != torch.float32:
            raise ValueError("V2-R01-R requires FP32 and disabled autocast")
        if valid.device != device:
            raise ValueError("model and inputs must share one device")
        for m, values in features.items():
            if (values.device != device or values.dtype != torch.float32
                    or values.shape != (*valid.shape, RAW[m])):
                raise ValueError(f"invalid {m} feature device, dtype or shape")
            if not torch.isfinite(values).all() or (values.masked_fill(valid[..., None], 0) != 0).any():
                raise ValueError(f"{m} features must be finite with exact zero padding")

    def forward(self, *, text_features, audio_features, visual_features, lengths, speaker_ids_int,
                attention_mask, active_modalities=None, availability=None):
        valid = valid_prefix(attention_mask)
        if (lengths.device != valid.device or lengths.dtype != torch.int64
                or not torch.equal(lengths, valid.sum(-1))):
            raise ValueError("lengths must agree with the valid prefix")
        if (speaker_ids_int.device != valid.device or speaker_ids_int.dtype != torch.int64
                or speaker_ids_int.shape != valid.shape):
            raise ValueError("speaker IDs must be int64 with the same shape as the prefix")
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        self._check_inputs(features, valid)
        slots = speaker_slots(speaker_ids_int, valid)
        current = self.encode(features, self._availability(valid, availability, active_modalities))
        relations = history_rows(current.values, current.support, slots, valid)
        local, affine = self._preactivation(current, relations)
        logits = self.classify(affine, main=True).masked_fill(~valid[..., None], 0)
        return Output(logits, logits.softmax(-1), valid, affine, local, current, relations)

    def initial_state(self):
        return HistoryState.empty(self.current_readout.weight.device)

    @torch.inference_mode()
    def step(self, state, *, speaker_id, text_features, audio_features, visual_features,
             availability=None, active_modalities=None):
        if self.training:
            raise ValueError("step requires eval mode")
        device = self.current_readout.weight.device
        if not isinstance(state, HistoryState) or state.ring.device != device:
            raise ValueError("expected a HistoryState on the model device")
        slot, ids = state.bind(speaker_id)
        valid = torch.ones((), dtype=torch.bool, device=device)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        self._check_inputs(features, valid)
        current = self.encode(features, self._availability(valid, availability, active_modalities))
        _, affine = self._preactivation(current, state.read(slot))
        logits = self.classify(affine, main=False)
        if not torch.isfinite(logits).all() or not torch.isfinite(current.values).all():
            raise ValueError("nonfinite streaming output or evidence")
        return logits, state.advance(current.values, current.support, slot, ids)
