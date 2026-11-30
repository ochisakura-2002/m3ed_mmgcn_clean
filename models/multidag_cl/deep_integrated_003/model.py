"""Four DESIGN_003 arms sharing the unchanged causal graph implementations."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.dag_layer import MultiDAGLayer
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from models.multidag_cl.ta_v0 import LABEL_VOCAB
from models.multidag_cl.tav_full_audit_v1.model import TAVOutput

WIDE, ADDITIVE, PRODUCT, ORIGINAL = ARMS = ("W-Track", "N0-Track", "P-Track", "P-Original")
BLOCKS = ("A", "V", "T")
RAW = {"A": 1582, "V": 342, "T": 1024}
PRIVATE = {"A": 96, "V": 64, "T": 160}
BOTTLENECK = {"A": 128, "V": 96, "T": 224}
FACTOR = 64
SQRT2 = sqrt(2)
SEEDS = {"shared": 100, WIDE: 100, "track": 10000301, "original": 10000302,
         "shared_classifier_tail": 10000303}


@dataclass(frozen=True)
class CandidateOutput(TAVOutput):
    availability: torch.Tensor
    auxiliary: dict[str, torch.Tensor]
    factors: dict[str, torch.Tensor]
    interactions: dict[str, torch.Tensor]
    readout_components: dict[str, torch.Tensor]


class WidthEncoder(nn.Module):
    """Width adapter for the frozen F0 encoder topology and state keys."""

    def __init__(self, width):
        super().__init__()
        self.audio_projection = nn.Linear(RAW["A"], width)
        self.visual_projection = nn.Linear(RAW["V"], width)
        self.text_projection = nn.Linear(RAW["T"], width)
        self.text_encoder = nn.LSTM(width, width, batch_first=True)

    def forward(self, features, lengths):
        packed = pack_padded_sequence(self.text_projection(features["T"]), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        text, _ = self.text_encoder(packed)
        text, _ = pad_packed_sequence(text, batch_first=True, total_length=features["T"].shape[1])
        return {"A": F.relu(self.audio_projection(features["A"])),
                "V": F.relu(self.visual_projection(features["V"])), "T": text}


class ResidualEncoder(nn.Module):
    def __init__(self, inputs, width, bottleneck):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.input_norm = nn.LayerNorm(width, eps=1e-5)
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        self.output_norm = nn.LayerNorm(width, eps=1e-5)
        self.factor = nn.Linear(width, FACTOR, bias=False)

    def forward(self, values, visible):
        projected = self.input_norm(self.input(values))
        residual = self.up(F.gelu(self.down(projected), approximate="none"))
        encoded = self.output_norm(projected + residual).masked_fill(~visible[..., None], 0.0)
        return encoded, self.factor(encoded)


def interaction_pairs(factors, availability, *, additive):
    pairs = {}
    for index, modality in enumerate(("A", "V")):
        text, other = factors["T"], factors[modality]
        value = (text + other) / SQRT2 if additive else text * other
        visible = availability[..., 2] & availability[..., index]
        pairs["T" + modality] = value.masked_fill(~visible[..., None], 0.0)
    return pairs


def _seed_cpu(seed):
    torch.random.default_generator.manual_seed(seed)


class DeepIntegrated003(nn.Module):
    def __init__(self, arm, *, deploy=False, w100_fixture=False):
        super().__init__()
        if arm not in ARMS or w100_fixture and arm != WIDE:
            raise ValueError("unknown DESIGN_003 arm or unsupported W100 fixture")
        self.arm = arm
        self.deploy = deploy
        self.w100_fixture = w100_fixture
        width = 100 if w100_fixture else 128
        self.graph_width = width * 3 if arm == WIDE else 384
        self.relation_builder = SpeakerRelationBuilder()
        # Module construction restores the CPU generator and never seeds CUDA.
        # Allocate all shared tensors before any arm-private graph draws.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            _seed_cpu(SEEDS[WIDE] if arm == WIDE else SEEDS["shared"])
            if arm == WIDE:
                self.paper_encoder = WidthEncoder(width)
            else:
                self.encoders = nn.ModuleDict({
                    m: ResidualEncoder(RAW[m], PRIVATE[m], BOTTLENECK[m]) for m in BLOCKS})
                self.interaction = nn.Linear(2 * FACTOR, FACTOR, bias=False)
            first_classifier = nn.Linear(5 * self.graph_width, 300)
            if arm != WIDE and not deploy:
                self.auxiliary_heads = nn.ModuleDict({
                    "T": nn.Linear(FACTOR, 6), "AV": nn.Linear(2 * FACTOR, 6)})
            _seed_cpu(SEEDS["shared_classifier_tail"])
            self.classifier = nn.Sequential(first_classifier, nn.ReLU(), nn.Linear(300, 300),
                                            nn.ReLU(), nn.Dropout(0.4), nn.Linear(300, 6))
            _seed_cpu(SEEDS["original" if arm == ORIGINAL else "track"])
            if arm == ORIGINAL:
                self.graph_core = nn.ModuleList(MultiDAGLayer(self.graph_width) for _ in range(4))
            else:
                self.graph_core = TrackCore(self.graph_width, initial_residual=0.1)
        self.float()

    def get_extra_state(self):
        wide = self.arm == WIDE
        return {
            "schema": "deep_integrated_003_deploy_v1" if self.deploy else "deep_integrated_003_train_v1",
            "arm": self.arm, "w100_fixture": self.w100_fixture, "dtype": "float32",
            "raw": RAW.copy(), "private": dict.fromkeys(BLOCKS, self.graph_width // 3) if wide else PRIVATE.copy(),
            "bottleneck": None if wide else BOTTLENECK.copy(), "factor": None if wide else FACTOR,
            "blocks": list(BLOCKS) if wide else [*BLOCKS, "q"],
            "interaction": {WIDE: None, ADDITIVE: "additive", PRODUCT: "product", ORIGINAL: "product"}[self.arm],
            "graph": "original" if self.arm == ORIGINAL else "track", "depth": 4,
            "graph_width": self.graph_width, "readout": [5 * self.graph_width, 300, 300, 6],
            "labels": list(LABEL_VOCAB), "dropout": 0.4,
            "auxiliary_weights": {} if wide or self.deploy else {"T": 0.1, "AV": 0.1},
            "protocol": "ORIGINAL_CT_MULTIDAG_DEV", "test": "HOLD",
        }

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("DESIGN_003 checkpoint model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.set_extra_state(state_dict.get("_extra_state"))
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def deployment(self):
        model = DeepIntegrated003(self.arm, deploy=True, w100_fixture=self.w100_fixture)
        model.to(next(self.parameters()).device)
        state = {key: value for key, value in self.state_dict().items()
                 if not key.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        if {x.device for x in (*features.values(), lengths, speaker_ids_int, mask)} != {mask.device}:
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
        factors, interactions, auxiliary = {}, {}, {}
        if self.arm == WIDE:
            encoded = self.paper_encoder(features, lengths)
            parts = {m: encoded[m].masked_fill(~availability[..., i, None], 0.0)
                     for i, m in enumerate(BLOCKS)}
            h0 = torch.cat(tuple(parts.values()), dim=-1)
        else:
            parts = {}
            for i, m in enumerate(BLOCKS):
                parts[m], factors[m] = self.encoders[m](features[m], availability[..., i])
            interactions = interaction_pairs(factors, availability, additive=self.arm == ADDITIVE)
            q = self.interaction(torch.cat(tuple(interactions.values()), dim=-1)) / SQRT2
            interactions["q"] = q
            h0 = torch.cat((*parts.values(), q), dim=-1)
            if not self.deploy and (self.training or collect_mechanism):
                auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                             "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        first = relations.same_speaker[:, 0, :] & mask
        same = (first[:, :, None] == first[:, None, :]) & mask[:, :, None] & mask[:, None, :]
        if self.arm == ORIGINAL:
            if not torch.equal(same, relations.same_speaker):
                raise ValueError("DESIGN_003 supports at most two speaker groups")
            states = [h0]
            for layer in self.graph_core:
                states.append(layer(states[-1], adjacency, relations, attention_mask).state)
        else:
            states = [h0, *self.graph_core(h0, adjacency, relations, attention_mask)]
        representation = torch.cat(states, dim=-1)
        logits = self.classifier(representation) * mask[..., None]
        components = {}
        if collect_mechanism and self.arm in (ADDITIVE, PRODUCT):
            components = self._track_components(h0, adjacency, relations, attention_mask)
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, tuple(states),
                               parts, adjacency, availability, auxiliary, factors, interactions, components)

    @torch.no_grad()
    def _track_components(self, h0, adjacency, relations, attention_mask):
        q_only = torch.cat((torch.zeros_like(h0[..., :-FACTOR]), h0[..., -FACTOR:]), dim=-1)
        output = {}
        for name, inputs in (("p", h0 - q_only), ("q", q_only)):
            states = self.graph_core(inputs, adjacency, relations, attention_mask)
            output.update({f"track_{name}_depth_{i}": state for i, state in enumerate(states, 1)})
        return output
