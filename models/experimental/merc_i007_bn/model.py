"""B-N's independent TrackCore streams and ordered, strictly older pair statistics."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder


CHANNELS = (("A", 1582, 112, 128), ("V", 342, 80, 96), ("T", 1024, 160, 192))
AUX_KEYS = ("auxiliary_heads.T.weight", "auxiliary_heads.T.bias",
            "auxiliary_heads.AV.weight", "auxiliary_heads.AV.bias")


class Encoder(nn.Module):
    def __init__(self, inputs, width, bottleneck):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.norm_input = nn.LayerNorm(width)
        self.expand = nn.Linear(width, bottleneck)
        self.reduce = nn.Linear(bottleneck, width)
        self.norm_output = nn.LayerNorm(width)
        self.factor = nn.Linear(width, 32, bias=False)

    def forward(self, raw, visible):
        projected = self.norm_input(self.input(raw))
        encoded = self.norm_output(projected + self.reduce(F.gelu(self.expand(projected))))
        encoded = encoded.masked_fill(~visible[..., None], 0)
        return encoded, self.factor(encoded).tanh()


def _shift(values):
    return torch.cat((torch.zeros_like(values[:, :1]), values[:, :-1]), dim=1)


def _exclusive_sum(values):
    if values.is_cuda and values.is_floating_point() and torch.are_deterministic_algorithms_enabled():
        # CUDA's floating cumsum is unavailable in deterministic mode. This
        # out-of-place scan also preserves gradients into every earlier edge.
        offset = 1
        while offset < values.size(1):
            values = torch.cat((values[:, :offset], values[:, offset:] + values[:, :-offset]), dim=1)
            offset *= 2
        return _shift(values)
    return _shift(values.cumsum(dim=1))


def directed_edges(factors, availability, first, mask):
    """Return edges and strictly older counts in [batch,time,same/other,TA/TV] order."""
    positions = torch.arange(1, mask.size(1) + 1, device=mask.device)[None, :, None]
    slots = torch.stack((first, mask & ~first), dim=-1)
    prior_positions = _shift((positions * slots).cummax(dim=1).values)
    nearest = torch.where(first[..., None], prior_positions, prior_positions.flip(-1)) * mask[..., None]
    exists = nearest > 0
    distance = (positions - nearest) * exists
    index = (nearest - 1).clamp_min(0)
    batch = torch.arange(mask.size(0), device=mask.device)[:, None, None]
    paired = availability[..., :2] & availability[..., 2:]
    valid = exists[..., None] & paired[:, :, None] & paired[batch, index]
    audio_visual = torch.stack((factors["A"], factors["V"]), dim=-2)
    text = factors["T"].unsqueeze(-2)
    antisymmetric = text[batch, index] * audio_visual[:, :, None] - audio_visual[batch, index] * text[:, :, None]
    denominator = 2 * distance.clamp_min(1).to(antisymmetric.dtype).sqrt()
    edge = (antisymmetric / denominator[..., None, None]).masked_fill(~valid[..., None], 0)

    older_count = torch.zeros_like(valid, dtype=torch.int64)
    older_sum = torch.zeros_like(edge)
    for receiver in slots.unbind(-1):
        active = receiver[..., None, None]
        older_count = older_count + _exclusive_sum(valid & active) * active
        older_sum = older_sum + _exclusive_sum(edge * active[..., None]) * active[..., None]
    deviation = (edge - older_sum / (older_count[..., None] + 2)).masked_fill(~valid[..., None], 0)
    return {"exists": exists, "nearest_position": nearest - 1, "distance": distance,
            "valid_edges": valid, "prior_n": older_count, "e": edge, "d": deviation}


class Model(nn.Module):
    arm = "B-N"

    def __init__(self, deploy=False):
        super().__init__()
        if type(deploy) is not bool or torch.get_default_dtype() != torch.float32:
            raise ValueError("B-N requires boolean deploy and default FP32")
        self.deploy = deploy
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.encoders = nn.ModuleDict({m: Encoder(i, w, b) for m, i, w, b in CHANNELS})
            self.tracks = nn.ModuleDict({m: TrackCore(w, initial_residual=0.1) for m, _, w, _ in CHANNELS})
            self.fc1 = nn.Linear(2080, 384)
            self.fc2 = nn.Linear(384, 192)
            self.out = nn.Linear(192, 6)
            self.dropout = nn.Dropout(0.4)
            if not deploy:
                self.auxiliary_heads = nn.ModuleDict({"T": nn.Linear(32, 6), "AV": nn.Linear(64, 6)})
            generator = torch.Generator(device="cpu").manual_seed(1000702)
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    radius = 1 / sqrt(layer.in_features)
                    nn.init.uniform_(layer.weight, -radius, radius, generator=generator)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    @staticmethod
    def _identity(deploy):
        return {"schema": "i007_bn_deploy_v1" if deploy else "i007_bn_train_v1",
                "arm": "B-N", "recipe": "N", "init": 1000702, "dtype": "float32",
                "graph_widths": [112, 80, 160], "dropout": 0.4, "test": "HOLD"}

    def get_extra_state(self):
        return self._identity(self.deploy)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("B-N model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.set_extra_state(state_dict.get("_extra_state"))
        expected = self.state_dict()
        if strict is not True or assign is not False or set(state_dict) != set(expected):
            raise ValueError("B-N requires strict in-place loading")
        for name, reference in expected.items():
            if name != "_extra_state":
                value = state_dict[name]
                if (not isinstance(value, torch.Tensor) or value.dtype != reference.dtype
                        or value.shape != reference.shape or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid B-N tensor {name}")
        return super().load_state_dict(state_dict, strict=True)

    def deploy_state_dict(self):
        state = self.state_dict()
        if not self.deploy:
            for name in AUX_KEYS:
                del state[name]
            state["_extra_state"] = self._identity(True)
        return state

    def deployment(self):
        target = Model(deploy=True).to(self.out.weight.device)
        target.load_state_dict(self.deploy_state_dict())
        return target.eval()

    @staticmethod
    def gradient_group(name):
        root, member, *tail = name.split(".")
        if root == "tracks":
            return f"track.{member}.{tail[1]}"
        if root in ("encoders", "auxiliary_heads"):
            return f"{root}.{member}"
        return root

    def _classify(self, representation):
        hidden = F.gelu(self.fc2(F.gelu(self.fc1(representation))))
        return self.out(self.dropout(hidden))

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        if collect_mechanism and (self.training or torch.is_grad_enabled()):
            raise ValueError("B-N mechanism capture requires eval without gradients")
        raw = {"A": audio_features, "V": visual_features, "T": text_features}
        if {value.device for value in (*raw.values(), lengths, speaker_ids_int)} != {mask.device}:
            raise ValueError("B-N inputs must share a device")
        if lengths.dtype != torch.int64 or not torch.equal(lengths, mask.sum(-1)):
            raise ValueError("B-N lengths must match the prefix mask")
        relations = SpeakerRelationBuilder.build(speaker_ids_int, mask)
        if (speaker_ids_int[~mask] != -1).any():
            raise ValueError("B-N speaker padding must be -1")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        if (availability.dtype != torch.bool or availability.shape != (*mask.shape, 3)
                or availability.device != mask.device):
            raise ValueError("B-N availability must be bool [B,L,3] in A,V,T order")
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("Invalid B-N modality selector")
        availability = availability & mask[..., None]
        if active_modalities is not None:
            availability = availability & mask.new_tensor([m in active_modalities for m in "AVT"])

        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        first = relations.same_speaker[:, 0, :] & mask
        encoded, factors, tracks, captured = {}, {}, {}, {}
        for index, (name, width, _, _) in enumerate(CHANNELS):
            value, visible = raw[name], availability[..., index]
            if value.dtype != torch.float32 or value.shape != (*mask.shape, width):
                raise TypeError(f"B-N {name} input must be float32 [B,L,{width}]")
            if not torch.isfinite(value).all() or torch.count_nonzero(value[~mask]):
                raise ValueError(f"B-N {name} input must be finite with zero padding")
            encoded[name], factors[name] = self.encoders[name](value.masked_fill(~visible[..., None], 0), visible)
            messages, hooks = [], []

            def capture(_layer, args):
                messages.append(args[0])

            try:
                if collect_mechanism:
                    for readout in self.tracks[name].readouts:
                        hooks.append(readout.register_forward_pre_hook(capture))
                tracks[name] = (encoded[name], *self.tracks[name](encoded[name], adjacency, relations, mask))
            finally:
                for hook in hooks:
                    hook.remove()
            if collect_mechanism:
                captured[name] = messages

        pairs = {"T" + name: factors["T"] * factors[name] for name in ("A", "V")}
        q = torch.cat(tuple(pairs.values()), dim=-1)
        edges = directed_edges(factors, availability, first, mask)
        history = [layer for modality in tracks.values() for layer in modality]
        representation = torch.cat((*history, q, edges["e"].flatten(2), edges["d"].flatten(2)), dim=-1)
        active = mask[..., None]
        logits = self._classify(representation) * active
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            av = torch.cat((factors["A"], factors["V"]), dim=-1)
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]) * active,
                         "AV": self.auxiliary_heads["AV"](av) * active}
        states = tuple(torch.cat(layer, dim=-1) for layer in zip(*tracks.values()))
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states,
                               encoded, adjacency, availability, auxiliary, factors,
                               {**pairs, "q": q, **edges}, captured)

    @torch.no_grad()
    def views(self, output):
        if self.training or set(output.readout_components) != set("AVT"):
            raise ValueError("B-N views require captured eval readouts")
        edges = output.interactions
        keys = ("exists", "nearest_position", "distance", "valid_edges", "prior_n")
        views = {key: edges[key] for key in keys}
        views.update(z11=output.logits_ta, e_norm=edges["e"].norm(dim=-1), d_norm=edges["d"].norm(dim=-1))
        has_same, has_other = edges["exists"].unbind(-1)
        positions = torch.arange(1, output.mask.size(1) + 1, dtype=output.h_ta.dtype,
                                 device=output.mask.device)[None, :, None]
        terms = {}
        for name in self.tracks:
            payload = output.encoded_modalities[name]
            coefficient = 1.0
            terms[name] = []
            for capture in output.readout_components[name]:
                coefficient = coefficient / positions + 0.1
                own = coefficient * payload
                same, other = capture.chunk(2, dim=-1)
                terms[name].append((own, (same - own) * has_same[..., None], other * has_other[..., None]))
        active = output.mask[..., None]
        for same, other in ((0, 0), (0, 1), (1, 0), (1, 1)):
            states = []
            for name, core in self.tracks.items():
                states.append(output.encoded_modalities[name])
                for readout, (own, past_same, past_other) in zip(core.readouts, terms[name]):
                    slots = torch.cat((own + same * past_same, other * past_other), dim=-1)
                    states.append(readout(slots))
            gate = output.mask.new_tensor([same, other])[:, None, None]
            tail = ((edges["e"] * gate).flatten(2), (edges["d"] * gate).flatten(2))
            representation = torch.cat((*states, edges["q"], *tail), dim=-1)
            logits = self._classify(representation) * active
            if same and other:
                torch.testing.assert_close(logits, output.logits_ta, atol=1e-5, rtol=1e-5)
                if not torch.equal(logits.argmax(-1), output.logits_ta.argmax(-1)):
                    raise ValueError("B-N readout reconstruction changed decisions")
            else:
                unchanged = (~has_same | bool(same)) & (~has_other | bool(other))
                views[f"z{same}{other}"] = torch.where(unchanged[..., None], output.logits_ta, logits)
                edge_only = torch.cat((output.h_ta[..., :-256], *tail), dim=-1)
                edge_logits = self._classify(edge_only) * active
                removed_edge = (edges["valid_edges"] & ~gate[..., 0]).any(dim=(-1, -2))
                views[f"edge{same}{other}"] = torch.where(removed_edge[..., None], edge_logits, output.logits_ta)
        return views
