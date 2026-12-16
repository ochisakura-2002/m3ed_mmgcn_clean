"""A006-A uses a native product frontend and the original four-depth TrackCore."""

from contextlib import contextmanager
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
from models.multidag_cl.graph_core_variants.track import TrackCore

ARM = "A006-A"
PARAMETERS = (2848386, 2847222)

ABS_SEED = 10000601


@torch.no_grad()
def expanded_readouts(native):
    """Embed five input blocks and both speaker columns without consuming training RNG."""
    device = next(native.parameters()).device
    with torch.device("meta"):
        core = TrackCore(448, initial_residual=0.1)
        first = nn.Linear(5 * 448, 300)
    core.to_empty(device=device)
    first.to_empty(device=device)
    first.weight.zero_().view(300, 5, 448)[:, :, :384].copy_(native.classifier[0].weight.view(300, 5, 384))
    first.bias.copy_(native.classifier[0].bias)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(ABS_SEED)
        for old, new in zip(native.graph_core.readouts, core.readouts):
            blocks = new.weight.zero_().view(448, 2, 448)
            blocks[:384, :, :384].copy_(old.weight.view(384, 2, 384))
            extra = nn.Linear(128, 64, bias=False)
            blocks[384:, :, 384:].copy_(extra.weight.view(64, 2, 64))
    return core, first


class A006A(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.arm, self.deploy, self.graph_width = ARM, native.deploy, 448
        self.relation_builder = deepcopy(native.relation_builder)
        self._source_schema = native.get_extra_state()
        self.export_mechanism = False
        self._contractions = None
        core, first = expanded_readouts(native)
        self.encoders = deepcopy(native.encoders)
        self.interaction = deepcopy(native.interaction)
        if not self.deploy:
            self.auxiliary_heads = deepcopy(native.auxiliary_heads)
        self.classifier = nn.Sequential(first, *[deepcopy(layer) for layer in list(native.classifier)[1:]])
        self.graph_core = core
        self.train(native.training)

    def get_extra_state(self):
        scope = "deploy" if self.deploy else "train"
        return {**deepcopy(self._source_schema), "schema": f"merc_a006_a_{scope}_v1",
                "arm": ARM, "graph_width": 448, "blocks": [*BLOCKS, "q", "abs(q)"],
                "readout": [2240, 300, 300, 6], "track_calls": 1, "initial_residual": 0.1,
                "sources": ["same", "other"], "abs_seed": ABS_SEED}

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
        x = torch.cat((*parts.values(), q, q.abs()), dim=-1)
        messages, handles = [], []
        try:
            if self.export_mechanism:
                for layer in self.graph_core.readouts:
                    handles.append(layer.register_forward_pre_hook(lambda module, args: messages.append(args[0])))
            states = (x, *self.graph_core(x, adjacency, relations, mask))
        finally:
            for handle in handles:
                handle.remove()

        representation = torch.cat(states, dim=-1)
        a = self.classifier[0](representation)
        hidden = self.classifier[1](a)
        hidden = self.classifier[3](self.classifier[2](hidden))
        logits = self.classifier[5](self.classifier[4](hidden)).masked_fill(~mask[..., None], 0)
        if (logits.dtype != torch.float32 or not torch.isfinite(representation).all()
                or not torch.isfinite(logits).all()):
            raise ValueError("invalid A006-A representation or logits")
        components = self._components(mask, states, messages, a, q) if self.export_mechanism else {}
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, parts,
                               adjacency, availability, auxiliary, factors, interactions, components)

    @torch.no_grad()
    def _contract(self):
        blocks = self.classifier[0].weight.view(300, 5, 448)
        return tuple((blocks[:, depth] @ readout.weight.view(448, 2, 448)[:, :, 384:].reshape(448, 128))
                     .view(300, 2, 64)
                     for depth, readout in enumerate(self.graph_core.readouts, 1))

    @contextmanager
    def endpoint_cache(self):
        """Reuse four W R subblocks across Dev and Fit for a single frozen endpoint."""
        if self._contractions is not None:
            raise RuntimeError("nested A006-A endpoint")
        self._contractions = self._contract()
        try:
            yield
        finally:
            self._contractions = None

    def _components(self, mask, states, messages, a, q):
        # Split the diagonal and the two strict prefixes of the *observed* R inputs.
        # Only valid rows are scored. Padded rows have no interpretation or cost.
        contractions = self._contractions or self._contract()
        x = states[0][mask]
        absolute = x[:, 384:]
        current = F.linear(absolute, self.classifier[0].weight[:, 384:448])
        past = torch.zeros_like(current)
        signed_l1, absolute_l1 = [], []
        position = mask.nonzero()[:, 1] + 1
        alpha = torch.ones_like(position, dtype=q.dtype)
        for message, weights in zip(messages, contractions):
            alpha = alpha / position + self.graph_core.initial_residual
            diagonal = alpha[:, None] * x[:, 320:]
            observed = message[mask].view(-1, 2, 448)[:, :, 320:]
            same = (observed[:, 0] - diagonal).masked_fill((position == 1)[:, None], 0)
            strict = torch.stack((same, observed[:, 1]), dim=1)
            signed_l1.append(strict[..., :64].abs().sum(-1))
            absolute_l1.append(strict[..., 64:].abs().sum(-1))
            current += F.linear(diagonal[:, 64:], weights[:, 0])
            past += F.linear(strict[..., 64:].reshape(-1, 128), weights.reshape(300, 128))

        def score(value):
            second, final = self.classifier[2], self.classifier[5]
            h = F.relu(F.linear(F.relu(value), second.weight, second.bias))
            return F.linear(h, final.weight, final.bias)

        def scatter(value):
            result = value.new_zeros((*mask.shape, *value.shape[1:]))
            result[mask] = value
            return result

        valid_a = a[mask]
        return {"q": q, "a": scatter(valid_a), "abs_current": scatter(current), "abs_history": scatter(past),
                "abs_history_l1": scatter(torch.stack(absolute_l1, dim=1)),
                "signed_history_l1": scatter(torch.stack(signed_l1, dim=1)),
                "layer_norms": torch.stack([v.norm(dim=-1) for v in states[1:]], dim=-1),
                "logits_without_abs": scatter(score(valid_a - (current + past))),
                "logits_without_abs_history": scatter(score(valid_a - past))}


def make_model(*, enabled=False, deploy=None, native=None):
    if type(enabled) is not bool or deploy is not None and type(deploy) is not bool:
        raise TypeError("enabled and deploy must be boolean")
    if native is None:
        native = DeepIntegrated003(PRODUCT, deploy=bool(deploy))
    if (type(native) is not DeepIntegrated003 or native.arm != PRODUCT
            or deploy is not None and native.deploy != deploy):
        raise ValueError(f"{ARM} requires native P-Track with matching scope")
    return A006A(native) if enabled else native
