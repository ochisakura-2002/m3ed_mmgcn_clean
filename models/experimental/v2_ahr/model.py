"""AHR v1. The frozen P-Track owns the complete shared parameter tree."""
from collections.abc import Mapping
import json

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.experimental.multidag_cl_design007_ecml import coefficients
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRODUCT, SQRT2, CandidateOutput, DeepIntegrated003, interaction_pairs,
)
from scripts.runtime.multidag_cl_chain04.checks import new_model
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack, streams

MODES = ("AHR", "SKIP", "LOCAL")
WIDTH = 384


def make_model(mode="OFF", *, seed=100, deploy=False):
    if mode not in ("OFF", *MODES) or type(deploy) is not bool:
        raise ValueError("invalid AHR factory options")
    base = new_model(seed, deploy=deploy)
    return base if mode == "OFF" else AHRModel(base, mode, seed)


def current_view(x, readouts, coeff):
    """Use the actual diagonal at t, never a new length-one conversation."""
    return torch.cat([x] + [
        F.linear(x * coeff[..., i:i + 1], layer.weight[:, :WIDTH])
        for i, layer in enumerate(readouts)
    ], dim=-1)


def hidden(classifier, z):
    return classifier[3](classifier[2](classifier[1](classifier[0](z))))


def paired_readout(classifier, anchor, x, full, current, mode, *, observe=False):
    a = hidden(classifier, full)
    b = hidden(classifier, current)
    if mode == "AHR":
        delta = a - b
    elif mode in ("SKIP", "LOCAL"):
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError("nonfinite control activation")
        delta = (a if mode == "SKIP" else a * 0) - b * 0
    else:
        raise ValueError("unregistered readout")
    residual = classifier[5](classifier[4](delta.contiguous()))
    direct = anchor(x)
    logits = residual + direct
    if not observe:
        return logits
    return logits, {"U": full, "C": current, "BU": a, "BC": b, "difference": delta,
                    "anchor_logits": direct + classifier[5].bias, "logits": logits}


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


class AHRModel(nn.Module):
    def __init__(self, base, mode, seed):
        super().__init__()
        streams(seed)
        if (mode not in MODES or type(base) is not (DeepIntegrated003 if seed == 100 else SeededTrack)
                or base.arm != PRODUCT or getattr(base, "seed", 100) != seed):
            raise ValueError("native P-Track identity required")
        self.base = base
        self.mode, self.seed, self.deploy = mode, seed, base.deploy
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(self.anchor_seed)
            self.anchor = nn.Linear(WIDTH, 6, bias=False, dtype=torch.float32)
        self.anchor.to(base.classifier[0].weight.device)

    @property
    def anchor_seed(self):
        return self.seed * 100000 + 311

    @property
    def classifier(self):
        # Expose the original hook site without registering a second module.
        return self.base.classifier

    def get_extra_state(self):
        return {"schema": "ahr_deploy_v1" if self.deploy else "ahr_train_v1",
                "seed": self.seed, "arm": self.mode, "anchor_shape": [6, WIDTH],
                "anchor_bias": False, "anchor_seed": self.anchor_seed,
                "loss": "L0", "reference_gradient": True, "folded": False,
                "dropout_site": "after_difference_once", "base": self.base.get_extra_state()}

    def set_extra_state(self, state):
        if not _same(state, self.get_extra_state()):
            raise ValueError("AHR metadata mismatch")

    def validate_state(self, state):
        expected = self.state_dict()
        if not isinstance(state, Mapping) or state.keys() != expected.keys():
            raise ValueError("AHR state keys differ")
        for key, ref in expected.items():
            value = state[key]
            if not isinstance(ref, torch.Tensor):
                if not _same(value, ref):
                    raise ValueError(f"wrong schema at {key}")
            elif (not isinstance(value, torch.Tensor) or value.shape != ref.shape or value.dtype != ref.dtype
                  or value.layout != torch.strided or not torch.isfinite(value).all()):
                raise ValueError(f"invalid tensor at {key}")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict is not True or assign is not False:
            raise ValueError("strict in-place loading only")
        self.validate_state(state_dict)
        return super().load_state_dict(state_dict, strict=True)

    def deployment(self):
        target = make_model(self.mode, seed=self.seed, deploy=True).to(self.anchor.weight.device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("base.auxiliary_heads.")}
        state.update({"_extra_state": target.get_extra_state(),
                      "base._extra_state": target.base.get_extra_state()})
        target.load_state_dict(state)
        return target.eval()

    def readout(self, x, full, coeff, *, observe=False):
        current = current_view(x, self.base.graph_core.readouts, coeff)
        return paired_readout(self.classifier, self.anchor, x, full, current, self.mode, observe=observe)

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        base = self.base
        boundary = PTrack(base)
        if self.deploy or not self.training:
            boundary._eval()
        if (self.anchor.weight.dtype != torch.float32 or torch.is_autocast_enabled(self.anchor.weight.device.type)
                or self.anchor.training != self.training or base.training != self.training):
            raise ValueError("AHR requires consistent mode and FP32")
        inputs = dict(text_features=text_features, audio_features=audio_features, visual_features=visual_features,
                      lengths=lengths, speaker_ids_int=speaker_ids_int, attention_mask=attention_mask,
                      active_modalities=active_modalities, availability=availability)
        valid, _, _, visible = boundary._batch(inputs, collect_mechanism)
        values = boundary._features(inputs, valid)
        parts, factors, auxiliary = {}, {}, {}
        for i, m in enumerate(BLOCKS):
            if not torch.isfinite(values[i]).all() or torch.count_nonzero(values[i][~valid]):
                raise ValueError("finite features with exact zero padding required")
            parts[m], factors[m] = base.encoders[m](values[i], visible[..., i])
        pairs = interaction_pairs(factors, visible, additive=False)
        pairs["q"] = base.interaction(torch.cat((pairs["TA"], pairs["TV"]), -1)) / SQRT2
        x = torch.cat((*parts.values(), pairs["q"]), -1)
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": base.auxiliary_heads["T"](factors["T"]),
                         "AV": base.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), -1))}
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = base.relation_builder.build(speaker_ids_int, attention_mask)
        states = (x, *base.graph_core(x, adjacency, relations, attention_mask))
        full = torch.cat(states, -1)
        coeff = torch.cat(tuple(coefficients(valid, x.dtype)), -1)
        result = self.readout(x, full, coeff, observe=collect_mechanism)
        logits, details = result if collect_mechanism else (result, {})
        if not torch.isfinite(logits).all() or not torch.isfinite(full).all():
            raise ValueError("nonfinite AHR result")
        logits = logits * valid[..., None]
        return CandidateOutput(full, logits, logits.softmax(-1), valid, states, parts, adjacency,
                               visible, auxiliary, factors, pairs, details)
