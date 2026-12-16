"""A006-B uses a native product frontend and the original four-depth TrackCore."""

from dataclasses import dataclass
from math import sqrt
from copy import deepcopy
import json

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRODUCT, RAW, SQRT2, CandidateOutput, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix

ARM = "A006-B"
PARAMETERS = (2270152, 2268988)

BRANCHES = ("T", "AV", "J")
WIDTHS = (75, 75, 150)


@dataclass(frozen=True)
class A006BOutput(CandidateOutput):
    branch_states: tuple
    hidden: torch.Tensor


class BlockLinear(nn.Module):
    """Three disjoint affine maps. Off-diagonal weights are absent from the parameter tree."""

    def __init__(self, source, *, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.blocks = nn.ModuleList()
        offset = 0
        for width in WIDTHS:
            rows = slice(offset, offset + width)
            columns = rows if diagonal else slice(None)
            scale = sqrt(300 / width) if diagonal else 1.0
            with torch.device("meta"):
                layer = nn.Linear(width if diagonal else 1920, width)
            # The native runtime may already have moved its fresh V1 to CUDA.
            # Map on CPU so both environments certify the same FP32 source bytes.
            device = source.weight.device
            layer.weight = nn.Parameter((source.weight.detach()[rows, columns].cpu() * scale).to(device))
            layer.bias = nn.Parameter((source.bias.detach()[rows].cpu() * scale).to(device))
            self.blocks.append(layer)
            offset += width

    def forward(self, inputs):
        blocks = inputs.split(WIDTHS, dim=-1) if self.diagonal else inputs
        if not isinstance(blocks, tuple) or len(blocks) != 3:
            raise ValueError("expected three ordered T, AV and J blocks")
        return torch.cat([layer(x) for layer, x in zip(self.blocks, blocks)], dim=-1)


class A006B(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.arm, self.deploy, self.graph_width = ARM, native.deploy, 384
        self.relation_builder = deepcopy(native.relation_builder)
        self._source_schema = native.get_extra_state()
        self.export_mechanism = False
        self.encoders = deepcopy(native.encoders)
        self.interaction = deepcopy(native.interaction)
        if not self.deploy:
            self.auxiliary_heads = deepcopy(native.auxiliary_heads)
        self.classifier = nn.Sequential(
            BlockLinear(native.classifier[0], diagonal=False), nn.ReLU(),
            BlockLinear(native.classifier[2], diagonal=True), nn.ReLU(),
            deepcopy(native.classifier[4]), deepcopy(native.classifier[5]))
        self.graph_core = deepcopy(native.graph_core)
        self.train(native.training)

    def get_extra_state(self):
        scope = "deploy" if self.deploy else "train"
        return {**deepcopy(self._source_schema), "schema": f"merc_a006_b_{scope}_v1",
                "arm": ARM, "branches": list(BRANCHES), "track_calls": 3, "initial_residual": 0.1,
                "readout": [[1920, n, n] for n in WIDTHS], "final": [300, 6],
                "track_parameters": "shared", "message_states": "independent",
                "projections": [[160, 320], [0, 160], [0, 384]]}

    def set_extra_state(self, state):
        if json.dumps(state, sort_keys=True, allow_nan=False) != json.dumps(self.get_extra_state(), sort_keys=True):
            raise ValueError(f"{ARM} checkpoint model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if not strict or assign:
            raise ValueError("only strict copying into existing parameters is supported")
        self.set_extra_state(state_dict.get("_extra_state"))
        if state_dict.keys() != self.state_dict().keys():
            raise ValueError(f"{ARM} checkpoint keys do not match this scope")
        for name, parameter in self.named_parameters():
            value = state_dict[name]
            if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                    or value.shape != parameter.shape or not torch.isfinite(value).all()):
                raise ValueError(f"invalid {ARM} checkpoint parameter {name}")
        return super().load_state_dict(state_dict, strict=True)

    def deployment(self):
        model = make_model(enabled=True, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths, speaker_ids_int,
                attention_mask, active_modalities=None, availability=None, collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        if {x.device for x in (*features.values(), lengths, speaker_ids_int, mask)} != {mask.device}:
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64 or lengths.shape != mask.shape[:1] or not torch.equal(lengths, mask.sum(1)):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        relations = self.relation_builder.build(speaker_ids_int, mask)
        if (speaker_ids_int[~mask] != -1).any():
            raise ValueError("padded speaker IDs must equal -1")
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

        parts, factors, auxiliary = {}, {}, {}
        for i, name in enumerate(BLOCKS):
            parts[name], factors[name] = self.encoders[name](features[name], availability[..., i])
        interactions = interaction_pairs(factors, availability, additive=False)
        q = self.interaction(torch.cat(tuple(interactions.values()), dim=-1)) / SQRT2
        interactions["q"] = q
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
            auxiliary = {name: value.masked_fill(~mask[..., None], 0) for name, value in auxiliary.items()}
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        if self.export_mechanism and (self.training or torch.is_grad_enabled()):
            raise ValueError("endpoint collection requires evaluation under no_grad")
        joint = torch.cat((*parts.values(), q), dim=-1)
        text = F.pad(parts["T"], (160, 64))
        av = F.pad(torch.cat((parts["A"], parts["V"]), dim=-1), (0, 224))
        branch_states = tuple((x, *self.graph_core(x, adjacency, relations, mask)) for x in (text, av, joint))
        representations = tuple(torch.cat(states, dim=-1) for states in branch_states)
        hidden = self.classifier[1](self.classifier[0](representations))
        hidden = self.classifier[3](self.classifier[2](hidden))
        logits = self.classifier[5](self.classifier[4](hidden)).masked_fill(~mask[..., None], 0)
        if (logits.dtype != torch.float32 or not all(torch.isfinite(v).all() for v in representations)
                or not torch.isfinite(logits).all()):
            raise ValueError("invalid A006-B representation or logits")
        components = self._components(mask, branch_states, hidden, logits) if self.export_mechanism else {}
        return A006BOutput(representations[2], logits, logits.softmax(-1), mask, branch_states[2], parts,
                          adjacency, availability, auxiliary, factors, interactions, components,
                          branch_states, hidden)

    def _components(self, mask, branch_states, hidden, logits):
        final = self.classifier[5]
        blocks = hidden[mask].split(WIDTHS, dim=-1)
        weights = final.weight.split(WIDTHS, dim=1)
        contributions = torch.stack([F.linear(h, w) for h, w in zip(blocks, weights)], dim=1)
        if not torch.allclose(contributions.sum(1) + final.bias, logits[mask], rtol=2e-5, atol=2e-5):
            raise ValueError("branch contributions plus shared bias do not reconstruct the main logits")

        def scatter(value):
            result = value.new_zeros((*mask.shape, *value.shape[1:]))
            result[mask] = value
            return result

        norms = [torch.stack([v.norm(dim=-1) for v in states], dim=-1) for states in branch_states]
        return {"contributions": scatter(contributions),
                "bias": final.bias.expand_as(logits).masked_fill(~mask[..., None], 0),
                "hidden_norms": scatter(torch.stack([h.norm(dim=-1) for h in blocks], dim=-1)),
                "hidden_active": scatter(torch.stack([(h > 0).sum(-1) for h in blocks], dim=-1)),
                "layer_norms": torch.stack(norms, dim=-2)}


def make_model(*, enabled=False, deploy=None, native=None):
    if type(enabled) is not bool or deploy is not None and type(deploy) is not bool:
        raise TypeError("enabled and deploy must be boolean")
    if native is None:
        native = DeepIntegrated003(PRODUCT, deploy=bool(deploy))
    if (type(native) is not DeepIntegrated003 or native.arm != PRODUCT
            or deploy is not None and native.deploy != deploy):
        raise ValueError(f"{ARM} requires native P-Track with matching scope")
    return A006B(native) if enabled else native
