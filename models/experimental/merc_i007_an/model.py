"""A-N's normalized raw routes and step-bound TrackCore residual."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_merc_i007.recipe import recipe


CHANNELS = (("A", 1582, 112, 128), ("V", 342, 80, 96), ("T", 1024, 160, 192))


class Encoder(nn.Module):
    def __init__(self, inputs, width, bottleneck):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.norm_input = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 2 * bottleneck)
        self.reduce = nn.Linear(bottleneck, width)
        self.norm_output = nn.LayerNorm(width)
        self.factor = nn.Linear(width, 64, bias=False)

    def forward(self, raw, visible):
        projected = self.norm_input(self.input(raw))
        value, gate = self.expand(projected).chunk(2, dim=-1)
        encoded = self.norm_output(projected + self.reduce(F.gelu(value) * gate.sigmoid()))
        encoded = encoded.masked_fill(~visible[..., None], 0)
        return encoded, self.factor(encoded)


class Model(nn.Module):
    arm = "A-N"

    def __init__(self, deploy=False):
        super().__init__()
        if type(deploy) is not bool or torch.get_default_dtype() != torch.float32:
            raise ValueError("A-N requires boolean deploy and default FP32")
        self.deploy = deploy
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.encoders = nn.ModuleDict({m: Encoder(i, w, b) for m, i, w, b in CHANNELS})
            self.interaction = nn.Linear(128, 64, bias=False)
            self.graph_core = TrackCore(416, initial_residual=0.1)
            self.raw_text = nn.Linear(1024, 6, bias=False)
            self.raw_av = nn.Linear(1924, 6, bias=False)
            self.local_text = nn.Linear(160, 6)
            self.local_av = nn.Linear(192, 6)
            self.fc1 = nn.Linear(2080, 320)
            self.fc2 = nn.Linear(320, 192)
            self.out = nn.Linear(192, 6)
            self.dropout = nn.Dropout(0.4)
            self.register_buffer("recipe_step", torch.zeros((), dtype=torch.int64))
            generator = torch.Generator(device="cpu").manual_seed(1000701)
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    radius = 1 / sqrt(layer.in_features)
                    nn.init.uniform_(layer.weight, -radius, radius, generator=generator)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    @staticmethod
    def _identity(deploy):
        return {"schema": "i007_an_deploy_v1" if deploy else "i007_an_train_v1",
                "arm": "A-N", "recipe": "N", "init": 1000701, "dtype": "float32",
                "graph_width": 416, "dropout": 0.4, "test": "HOLD"}

    def get_extra_state(self):
        return self._identity(self.deploy)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("A-N model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.set_extra_state(state_dict.get("_extra_state"))
        expected = self.state_dict()
        if strict is not True or assign is not False or set(state_dict) != set(expected):
            raise ValueError("A-N requires strict in-place loading")
        for name, reference in expected.items():
            if name != "_extra_state":
                value = state_dict[name]
                if (not isinstance(value, torch.Tensor) or value.dtype != reference.dtype
                        or value.shape != reference.shape or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid A-N tensor {name}")
        if not 0 <= state_dict["recipe_step"].item() <= 210:
            raise ValueError("Invalid A-N checkpoint step")
        return super().load_state_dict(state_dict, strict=True)

    def deploy_state_dict(self):
        state = self.state_dict()
        state["_extra_state"] = self._identity(True)
        return state

    def deployment(self):
        target = Model(deploy=True).to(self.out.weight.device)
        target.load_state_dict(self.deploy_state_dict())
        return target.eval()

    def set_recipe_step(self, step):
        if self.deploy:
            raise ValueError("A-N deployment uses the step stored in its checkpoint")
        if type(step) is not int or not 0 <= step <= 210:
            raise ValueError("A-N recipe step must be an integer in [0,210]")
        self.recipe_step.fill_(step)

    @staticmethod
    def gradient_group(name):
        root, member, *tail = name.split(".")
        if root == "graph_core":
            return f"track.{tail[0]}"
        if root == "encoders":
            return f"front_end.{member}"
        return root

    def _residual(self, representation):
        hidden = F.gelu(self.fc2(F.gelu(self.fc1(representation))))
        return self.out(self.dropout(hidden))

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        if collect_mechanism and (self.training or torch.is_grad_enabled()):
            raise ValueError("A-N mechanism capture requires eval without gradients")
        raw = {"A": audio_features, "V": visual_features, "T": text_features}
        if {value.device for value in (*raw.values(), lengths, speaker_ids_int)} != {mask.device}:
            raise ValueError("A-N inputs must share a device")
        if lengths.dtype != torch.int64 or not torch.equal(lengths, mask.sum(-1)):
            raise ValueError("A-N lengths must match the prefix mask")
        relations = SpeakerRelationBuilder.build(speaker_ids_int, mask)
        if (speaker_ids_int[~mask] != -1).any():
            raise ValueError("A-N speaker padding must be -1")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        if (availability.dtype != torch.bool or availability.shape != (*mask.shape, 3)
                or availability.device != mask.device):
            raise ValueError("A-N availability must be bool [B,L,3] in A,V,T order")
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("Invalid A-N modality selector")
        availability = availability & mask[..., None]
        if active_modalities is not None:
            availability = availability & mask.new_tensor([m in active_modalities for m in "AVT"])

        encoded, factors, direct = {}, {}, {}
        for index, (name, width, _, _) in enumerate(CHANNELS):
            value, visible = raw[name], availability[..., index]
            if value.dtype != torch.float32 or value.shape != (*mask.shape, width):
                raise TypeError(f"A-N {name} input must be float32 [B,L,{width}]")
            if not torch.isfinite(value).all() or torch.count_nonzero(value[~mask]):
                raise ValueError(f"A-N {name} input must be finite with zero padding")
            value = value.masked_fill(~visible[..., None], 0)
            encoded[name], factors[name] = self.encoders[name](value, visible)
            direct[name] = F.layer_norm(value, (width,))

        visible_audio_visual = availability[..., :2].any(-1, keepdim=True)
        t_raw = self.raw_text(direct["T"])
        av_raw = self.raw_av(torch.cat((direct["A"], direct["V"]), dim=-1))
        t_private = self.local_text(encoded["T"]) * availability[..., 2:]
        av_private = self.local_av(torch.cat((encoded["A"], encoded["V"]), dim=-1)) * visible_audio_visual
        u = (t_raw + t_private) / sqrt(2)
        v = (av_raw + av_private) / sqrt(2)
        local = (u + v) / sqrt(2)

        pairs = {"T" + name: factors["T"] * factors[name] for name in ("A", "V")}
        q = self.interaction(torch.cat(tuple(pairs.values()), dim=-1)) / sqrt(2)
        payload = torch.cat((*encoded.values(), q), dim=-1)
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        captured, hooks = [], []

        def capture(_layer, args):
            captured.append(args[0])

        try:
            if collect_mechanism:
                for readout in self.graph_core.readouts:
                    hooks.append(readout.register_forward_pre_hook(capture))
            states = (payload, *self.graph_core(payload, adjacency, relations, mask))
        finally:
            for hook in hooks:
                hook.remove()

        representation = torch.cat(states, dim=-1)
        active = mask[..., None]
        residual = self._residual(representation) * active
        step = int(self.recipe_step.item())
        if not 0 <= step <= 210:
            raise ValueError("Invalid A-N model step")
        gamma = recipe(self.arm, max(1, step), 1)["gamma"]
        logits = (local + gamma * residual) * active
        components = {}
        if collect_mechanism:
            components = {"T_raw": t_raw, "AV_raw": av_raw, "T_private": t_private, "AV_private": av_private,
                          "z_L": local, "r11": residual, "gamma": gamma, "recipe_step": step,
                          "track_inputs": captured,
                          "has_same": (adjacency & relations.same_speaker).any(-1, keepdim=True),
                          "has_other": (adjacency & relations.different_speaker).any(-1, keepdim=True)}
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, encoded,
                               adjacency, availability, {"T": u, "AV": v}, factors,
                               {**pairs, "q": q}, components)

    @torch.no_grad()
    def views(self, output):
        data = output.readout_components
        if self.training or "track_inputs" not in data:
            raise ValueError("A-N views require captured eval readouts")
        payload = output.layer_states[0]
        positions = torch.arange(1, payload.size(1) + 1, device=payload.device, dtype=payload.dtype)[None, :, None]
        coefficient = 1.0
        terms = []
        for capture in data["track_inputs"]:
            coefficient = coefficient / positions + 0.1
            own = coefficient * payload
            same, other = capture.chunk(2, -1)
            terms.append((own, (same - own) * data["has_same"], other * data["has_other"]))
        local, gamma = data["z_L"], data["gamma"]
        active = output.mask[..., None]
        keys = ("T_raw", "AV_raw", "T_private", "AV_private", "z_L", "r11")
        views = {key: data[key] for key in keys}
        views.update(z11=output.logits_ta,
                     recipe_step=torch.full_like(output.mask, data["recipe_step"], dtype=torch.int64),
                     gamma=torch.full_like(output.mask, gamma, dtype=torch.float64))
        for same, other in ((0, 0), (0, 1), (1, 0), (1, 1)):
            states = [payload]
            for readout, (own, past_same, past_other) in zip(self.graph_core.readouts, terms):
                states.append(readout(torch.cat((own + same * past_same, other * past_other), dim=-1)))
            residual = self._residual(torch.cat(states, dim=-1)) * active
            logits = local + gamma * residual
            if same and other:
                torch.testing.assert_close(logits, output.logits_ta, atol=1e-5, rtol=1e-5)
                if not torch.equal(logits.argmax(-1), output.logits_ta.argmax(-1)):
                    raise ValueError("A-N readout reconstruction changed decisions")
            else:
                unchanged = (~data["has_same"] | bool(same)) & (~data["has_other"] | bool(other))
                views[f"z{same}{other}"] = torch.where(unchanged, output.logits_ta, logits)
            if not same and not other:
                views["r00"] = torch.where(unchanged, data["r11"], residual)
        return views
