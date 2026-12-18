"""P-R's local classifier and bounded, strictly past TrackCore residual."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder


CHANNELS = (("T", 1024, 192, 112), ("A", 1582, 128, 80), ("V", 342, 96, 64))
AUX_KEYS = ("auxiliary_heads.T.weight", "auxiliary_heads.T.bias",
            "auxiliary_heads.AV.weight", "auxiliary_heads.AV.bias")


class Encoder(nn.Module):
    def __init__(self, inputs, width, payload):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.norm_input = nn.LayerNorm(width)
        self.value = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.norm_output = nn.LayerNorm(width)
        self.factor = nn.Linear(width, 64, bias=False)
        self.memory = nn.Linear(width, payload, bias=False)

    def forward(self, raw, visible):
        projected = self.norm_input(self.input(raw))
        gated = F.gelu(self.value(projected)) * self.gate(projected).sigmoid()
        encoded = self.norm_output(projected + self.out(gated)).masked_fill(~visible[..., None], 0)
        return encoded, self.factor(encoded), self.memory(encoded)


def diagonal_coefficients(payload):
    positions = torch.arange(1, payload.size(1) + 1, dtype=payload.dtype, device=payload.device)[None, :, None]
    coefficient = 1.0
    for _ in range(4):
        coefficient = coefficient / positions + 0.1
        yield coefficient


class Model(nn.Module):
    arm = "P-R"

    def __init__(self, deploy=False):
        super().__init__()
        if type(deploy) is not bool or torch.get_default_dtype() != torch.float32:
            raise ValueError("P-R requires boolean deploy and default FP32")
        self.deploy = deploy
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(10071100)
            self.encoders = nn.ModuleDict({m: Encoder(i, w, d) for m, i, w, d in CHANNELS})
            self.joint_memory = nn.Linear(192, 64, bias=False)
            self.graph_core = TrackCore(320, initial_residual=0.1)
            self.local1 = nn.Linear(608, 384)
            self.local2 = nn.Linear(384, 300)
            self.base = nn.Linear(300, 6)
            self.query = nn.Linear(300, 192)
            self.history = nn.Linear(1280, 192, bias=False)
            self.delta = nn.Linear(192, 6, bias=False)
            self.dropout = nn.Dropout(0.4)
            if not deploy:
                self.auxiliary_heads = nn.ModuleDict({"T": nn.Linear(64, 6), "AV": nn.Linear(128, 6)})

    @staticmethod
    def _identity(deploy):
        return {"schema": "i007_pr_deploy_v1" if deploy else "i007_pr_train_v1",
                "arm": "P-R", "recipe": "R", "init": 10071100, "dtype": "float32",
                "graph_width": 320, "dropout": 0.4, "test": "HOLD"}

    def get_extra_state(self):
        return self._identity(self.deploy)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("P-R model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.set_extra_state(state_dict.get("_extra_state"))
        expected = self.state_dict()
        if strict is not True or assign is not False or set(state_dict) != set(expected):
            raise ValueError("P-R requires strict in-place loading")
        for name, reference in expected.items():
            if name != "_extra_state":
                value = state_dict[name]
                if (not isinstance(value, torch.Tensor) or value.dtype != reference.dtype
                        or value.shape != reference.shape or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid P-R tensor {name}")
        return super().load_state_dict(state_dict, strict=True)

    def deploy_state_dict(self):
        state = self.state_dict()
        if not self.deploy:
            for name in AUX_KEYS:
                del state[name]
            state["_extra_state"] = self._identity(True)
        return state

    def deployment(self):
        target = Model(deploy=True).to(self.base.weight.device)
        target.load_state_dict(self.deploy_state_dict())
        return target.eval()

    @staticmethod
    def gradient_group(name):
        root, member, *tail = name.split(".")
        if root == "graph_core":
            return f"track.{tail[0]}"
        if root == "encoders":
            family = "history_input" if tail[0] == "memory" else "front_end"
            return f"{family}.{member}"
        if root == "auxiliary_heads":
            return f"auxiliary.{member}"
        return root

    def _strict_states(self, payload, adjacency, relations, mask, collect):
        captured, hooks = [], []

        def capture(_layer, args):
            captured.append(args[0])

        try:
            if collect:
                for readout in self.graph_core.readouts:
                    hooks.append(readout.register_forward_pre_hook(capture))
            full = self.graph_core(payload, adjacency, relations, mask)
        finally:
            for hook in hooks:
                hook.remove()

        first = torch.arange(payload.size(1), device=payload.device) == 0
        valid_history = mask[..., None] & ~first[None, :, None]
        has_same = (adjacency & relations.same_speaker).any(-1, keepdim=True)
        has_other = (adjacency & relations.different_speaker).any(-1, keepdim=True)
        strict, components = [], {}
        if collect:
            components.update(has_same=has_same, has_other=has_other)
        for depth, (readout, full_state, coefficient) in enumerate(
                zip(self.graph_core.readouts, full, diagonal_coefficients(payload)), 1):
            self_term = coefficient * F.linear(payload, readout.weight[:, :320])
            strict.append((full_state - self_term).masked_fill(~valid_history, 0))
            if collect:
                same, other = captured[depth - 1].chunk(2, dim=-1)
                components[f"same{depth}"] = (same - coefficient * payload).masked_fill(~has_same, 0)
                components[f"other{depth}"] = other.masked_fill(~has_other, 0)
        return tuple(strict), components

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        if collect_mechanism and (self.training or torch.is_grad_enabled()):
            raise ValueError("P-R mechanism capture requires eval without gradients")
        raw = {"T": text_features, "A": audio_features, "V": visual_features}
        if {value.device for value in (*raw.values(), lengths, speaker_ids_int)} != {mask.device}:
            raise ValueError("P-R inputs must share a device")
        if lengths.dtype != torch.int64 or not torch.equal(lengths, mask.sum(-1)):
            raise ValueError("P-R lengths must match the prefix mask")
        relations = SpeakerRelationBuilder.build(speaker_ids_int, mask)
        if (speaker_ids_int[~mask] != -1).any():
            raise ValueError("P-R speaker padding must be -1")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        if (availability.dtype != torch.bool or availability.shape != (*mask.shape, 3)
                or availability.device != mask.device):
            raise ValueError("P-R availability must be bool [B,L,3] in A,V,T order")
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("Invalid P-R modality selector")
        availability = availability & mask[..., None]
        if active_modalities is not None:
            availability = availability & mask.new_tensor([m in active_modalities for m in "AVT"])

        encoded, factors, memory = {}, {}, {}
        for name, width, _, _ in CHANNELS:
            value = raw[name]
            if value.dtype != torch.float32 or value.shape != (*mask.shape, width):
                raise TypeError(f"P-R {name} input must be float32 [B,L,{width}]")
            if not torch.isfinite(value).all() or torch.count_nonzero(value[~mask]):
                raise ValueError(f"P-R {name} input must be finite with zero padding")
            visible = availability[..., "AVT".index(name)]
            encoded[name], factors[name], memory[name] = self.encoders[name](
                value.masked_fill(~visible[..., None], 0), visible)

        pairs = {a + b: factors[a] * factors[b] for a, b in ("TA", "TV", "AV")}
        pair_features = torch.cat(tuple(pairs.values()), dim=-1)
        local_input = torch.cat((*encoded.values(), pair_features), dim=-1)
        payload = torch.cat((*memory.values(), self.joint_memory(pair_features) / sqrt(3)), dim=-1)
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        strict, components = self._strict_states(payload, adjacency, relations, mask, collect_mechanism)
        history = torch.cat(strict, dim=-1)
        active = mask[..., None]
        hidden = F.gelu(self.local2(F.gelu(self.local1(local_input)))) * active
        query = (1 + 0.5 * self.query(hidden).tanh()) * active
        context = self.history(history)
        delta = 1.5 * self.delta(query * context).tanh()
        main_local = self.base(self.dropout(hidden)) * active
        if self.training and not self.deploy:
            components["z_L"] = self.base(hidden) * active
        else:
            components["z_L"] = main_local
        components["delta"] = delta
        if collect_mechanism:
            components.update(query=query, context=context)

        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            av = torch.cat((factors["A"], factors["V"]), dim=-1)
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]) * active,
                         "AV": self.auxiliary_heads["AV"](av) * active}
        logits = (main_local + delta) * active
        return CandidateOutput(torch.cat((hidden, history), dim=-1), logits, logits.softmax(-1), mask,
                               (payload, *strict), encoded, adjacency, availability, auxiliary, factors,
                               pairs, components)

    @torch.no_grad()
    def views(self, output):
        components = output.readout_components
        if self.training or "same1" not in components:
            raise ValueError("P-R views require captured eval readouts")
        local, delta, query, context = (components[key] for key in ("z_L", "delta", "query", "context"))
        top2 = local.topk(2, dim=-1).values
        views = {"z00": local, "z11": output.logits_ta, "z_L": local, "delta": delta,
                 "q_mean": query.mean(-1), "q_std": query.std(-1, unbiased=False),
                 "c_norm": context.norm(dim=-1), "local_top2_gap": top2[..., 0] - top2[..., 1],
                 "max_abs_delta": delta.abs().amax(-1), "saturated_count": (delta.abs() > 1.425).sum(-1)}
        for same, other in ((0, 1), (1, 0), (1, 1)):
            states = []
            for depth, readout in enumerate(self.graph_core.readouts, 1):
                inputs = torch.cat((same * components[f"same{depth}"], other * components[f"other{depth}"]), -1)
                states.append(readout(inputs))
            correction = 1.5 * self.delta(query * self.history(torch.cat(states, dim=-1))).tanh()
            logits = local + correction
            if same and other:
                torch.testing.assert_close(logits, output.logits_ta, atol=1e-5, rtol=1e-5)
                if not torch.equal(logits.argmax(-1), output.logits_ta.argmax(-1)):
                    raise ValueError("P-R strict readout reconstruction changed decisions")
            else:
                unchanged = (~components["has_same"] | bool(same)) & (~components["has_other"] | bool(other))
                views[f"z{same}{other}"] = torch.where(unchanged, output.logits_ta, logits)
        return views
