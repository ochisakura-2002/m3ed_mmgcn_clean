"""Candidate-only E1 propagation and training supervision."""

from dataclasses import dataclass, fields
from math import sqrt
from typing import Optional

import torch
from torch import nn
from torch.func import functional_call

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.fusion.base import MODALITIES as BLOCK_ORDER, WIDTH
from models.multidag_cl.fusion.model import FusionTAV, FusionTAVOutput
from models.multidag_cl.fusion.registry import DIRECT
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import MODALITIES


CHANGE_ARMS = ("A0", "A")
AUXILIARY_ARMS = ("B0", "B")


@dataclass(frozen=True)
class AuxiliaryOutput:
    text_logits: torch.Tensor
    extra_logits: torch.Tensor


@dataclass(frozen=True)
class E1Output(FusionTAVOutput):
    auxiliary: Optional[AuxiliaryOutput]
    mechanism: dict[str, torch.Tensor]


class _PrivateLinear(nn.Linear):
    """Linear's default distribution driven solely by the candidate generator."""

    def __init__(self, in_features, out_features, *, generator, bias=False, zero_weight=False):
        self._initialization_generator = generator
        self._zero_weight = zero_weight
        super().__init__(in_features, out_features, bias=bias, device="cpu", dtype=torch.float32)

    def reset_parameters(self):
        if self._zero_weight:
            nn.init.zeros_(self.weight)
        else:
            nn.init.kaiming_uniform_(self.weight, a=sqrt(5), generator=self._initialization_generator)
        if self.bias is not None:
            bound = 1 / sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound, generator=self._initialization_generator)


def _speaker_ema(projected, first_speaker, available, *, relative, collect_mechanism):
    """Scan [B,T,2,24] using independent [B,speaker,modality,24] references."""
    batch, steps, modalities, width = projected.shape
    reference = projected.new_zeros((batch, 2, modalities, width))
    seen = available.new_zeros((batch, 2, modalities))
    changes, reference_history, seen_history = [], [], []
    for step in range(steps):
        first = first_speaker[:, step, None]
        current = projected[:, step]
        previous = torch.where(first[..., None], reference[:, 0], reference[:, 1])
        observed_before = torch.where(first, seen[:, 0], seen[:, 1])
        usable = available[:, step] & observed_before
        change = current - previous if relative else current
        changes.append(change.masked_fill(~usable[..., None], 0.0))
        if collect_mechanism:
            reference_history.append(previous.detach().norm(dim=-1))
            seen_history.append(observed_before)

        updated = torch.where(observed_before[..., None], 0.75 * previous + 0.25 * current, current)
        speaker_slots = torch.stack((first, ~first), dim=1)
        write = speaker_slots & available[:, step, None, :]
        reference = torch.where(write[..., None], updated[:, None], reference)
        seen = seen | write
    diagnostics = None
    if collect_mechanism:
        diagnostics = torch.stack(reference_history, dim=1), torch.stack(seen_history, dim=1)
    return torch.stack(changes, dim=1), diagnostics


def _change_track_readouts(changes, operator, mask, first_speaker, initial_residual):
    """Read persistent origin tracks at depths two and four using F0's operator."""
    affiliation = torch.stack((first_speaker, mask & ~first_speaker), dim=1)
    initial = changes[:, None] * affiliation[..., None]
    messages = initial
    readouts = []
    for depth in range(1, 5):
        messages = torch.einsum("bij,bkjh->bkih", operator, messages) + initial_residual * initial
        if depth in (2, 4):
            first, second = messages.unbind(1)
            same = torch.where(first_speaker[..., None], first, second) * mask[..., None]
            other = torch.where(first_speaker[..., None], second, first) * mask[..., None]
            readouts.extend((same, other))
    return tuple(readouts)


class E1FusionTAV(FusionTAV):
    """Four trainable experimental arms, using F0 tensor and input contracts."""

    def __init__(self, raw_f0, arm, *, seed):
        if arm not in (*CHANGE_ARMS, *AUXILIARY_ARMS):
            raise ValueError(f"unknown E1 arm: {arm}")
        super().__init__(raw_f0)
        if self.audit_config["fusion"]["type"] != DIRECT or self.audit_config["active_modalities"] != "TAV":
            raise ValueError("E1 requires the F0 direct TAV model")
        self.arm = arm
        self.e1_seed = seed
        generator = torch.Generator(device="cpu").manual_seed(seed)
        if arm in CHANGE_ARMS:
            layout = (("audio_projection", 100, 24), ("visual_projection", 100, 24),
                      ("change_readout", 240, 32), ("main_condition", 300, 32), ("change_output", 32, 6))
        else:
            layout = (("text_output", 1500, 6), ("av_readout", 600, 32), ("text_condition", 6, 32),
                      ("extra_output", 32, 6))
        self.e1 = nn.ModuleDict({
            name: _PrivateLinear(inputs, outputs, generator=generator, bias=name == "text_output",
                                 zero_weight=name in ("change_output", "extra_output"))
            for name, inputs, outputs in layout
        })

    def get_extra_state(self):
        state = super().get_extra_state()
        state.update(schema="ct_multidag_e1_model_v1", arm=self.arm, candidate_seed=self.e1_seed)
        return state

    def f0_deployment_state(self):
        """Return exact F0 schema for an auxiliary arm's trained main path."""
        if self.arm not in AUXILIARY_ARMS:
            raise ValueError("A/A0 deployment requires their change pathway")
        state = self.state_dict()
        for name in tuple(state):
            if name.startswith("e1."):
                del state[name]
        for name in tuple(state._metadata):
            if name == "e1" or name.startswith("e1."):
                del state._metadata[name]
        state["_extra_state"] = super().get_extra_state()
        return state

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                history_attenuation=None, collect_mechanism=False):
        if history_attenuation is not None:
            raise ValueError("E1 uses the unmodified F0 causal propagation operator")
        inputs = dict(text_features=text_features, audio_features=audio_features, visual_features=visual_features,
                      lengths=lengths, speaker_ids_int=speaker_ids_int, attention_mask=attention_mask,
                      active_modalities=active_modalities, availability=availability)
        if self.arm in CHANGE_ARMS:
            return self._forward_change(**inputs, collect_mechanism=collect_mechanism)

        main = super().forward(**inputs)
        auxiliary, mechanism = None, {}
        if self.training or collect_mechanism:
            relations = self.relation_builder.build(speaker_ids_int, attention_mask)
            auxiliary, mechanism = self._auxiliary_views(main, relations, attention_mask, collect_mechanism)
        return E1Output(**{field.name: getattr(main, field.name) for field in fields(FusionTAVOutput)},
                        auxiliary=auxiliary, mechanism=mechanism)

    def _forward_change(self, *, text_features, audio_features, visual_features, lengths,
                        speaker_ids_int, attention_mask, active_modalities, availability, collect_mechanism):
        active = self.audit_config["active_modalities"] if active_modalities is None else active_modalities
        if active not in MODALITIES:
            raise ValueError("invalid encoded modality mask")
        if self.training and (active != self.audit_config["active_modalities"] or availability is not None):
            raise ValueError("inference mask override is Dev-only")
        mask = self._validate_common_inputs(text_features, audio_features, visual_features,
                                            attention_mask, lengths, speaker_ids_int, None)
        encoded = self.paper_encoder(text_features=text_features, audio_features=audio_features,
                                     visual_features=visual_features, lengths=lengths, attention_mask=attention_mask)
        available = torch.tensor([modality in active for modality in BLOCK_ORDER], device=mask.device)
        if availability is not None:
            if availability.shape != (*mask.shape, len(BLOCK_ORDER)) or availability.dtype != torch.bool:
                raise TypeError("availability must be bool [B,T,3] in A,V,T order")
            if availability.device != mask.device:
                raise ValueError("availability and attention_mask must share a device")
            available = available & availability
        available = available.expand(*mask.shape, -1)
        h0 = self.fusion(text=encoded.text, audio=encoded.audio, visual=encoded.visual,
                         attention_mask=attention_mask, availability=available)
        parts = dict(zip(BLOCK_ORDER, h0.split(WIDTH, dim=-1)))
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        operators = []

        def capture_operator(operator, _h0, _adjacency, _relations):
            operators.append(operator)
            return operator

        states = (h0, *self.graph_core(h0, adjacency, relations, attention_mask,
                                       history_attenuation=capture_operator))
        representation = torch.cat(states, dim=-1)
        hidden = representation
        for layer in self.classifier[:-1]:
            hidden = layer(hidden)
        main_logits = self.classifier[-1](hidden)

        visible = mask[..., None] & available[..., :2]
        first_speaker = relations.same_speaker[:, 0, :] & mask
        projected = torch.stack((self.e1["audio_projection"](parts["A"]),
                                 self.e1["visual_projection"](parts["V"])), dim=-2)
        changes, history = _speaker_ema(projected, first_speaker, visible, relative=self.arm == "A",
                                        collect_mechanism=collect_mechanism)
        flat_changes = changes.flatten(-2)
        readouts = _change_track_readouts(flat_changes, operators[0], mask, first_speaker,
                                          self.graph_core.initial_residual)
        change_context = self.e1["change_readout"](torch.cat((flat_changes, *readouts), dim=-1))
        condition = self.e1["main_condition"](hidden)
        residual = self.e1["change_output"](change_context * (1 + torch.tanh(condition)))
        logits = (main_logits + residual) * mask[..., None]
        mechanism = (self._change_diagnostics(mask, visible, projected, changes, history, readouts,
                                               residual, main_logits) if collect_mechanism else {})
        return E1Output(representation, logits, torch.softmax(logits, dim=-1), mask, states, parts,
                        adjacency, {}, None, mechanism)

    @staticmethod
    @torch.no_grad()
    def _change_diagnostics(mask, visible, projected, changes, history, readouts, residual, main_logits):
        reference_norm, seen = history
        mechanism = {}
        for index, modality in enumerate(("audio", "visual")):
            available = visible[..., index]
            prior = seen[..., index] & mask
            mechanism.update({
                f"{modality}_available": available,
                f"{modality}_reference_seen": prior,
                f"{modality}_first_observation": available & ~prior,
                f"{modality}_missing": mask & ~available,
                f"{modality}_reference_norm": reference_norm[..., index] * mask,
                f"{modality}_change_norm": changes[..., index, :].norm(dim=-1),
                f"{modality}_projected_norm": projected[..., index, :].norm(dim=-1),
            })
        names = ("depth2_same_norm", "depth2_other_norm", "depth4_same_norm", "depth4_other_norm")
        mechanism.update({name: track.norm(dim=-1) for name, track in zip(names, readouts)})
        residual_norm = residual.norm(dim=-1) * mask
        mechanism["residual_norm"] = residual_norm
        mechanism["residual_to_main_logits"] = residual_norm / main_logits.norm(dim=-1).clamp_min(1e-8)
        return mechanism

    def _auxiliary_views(self, main, relations, attention_mask, collect_mechanism):
        parts = main.encoded_modalities
        silence = torch.zeros_like(parts["T"])
        text_only = torch.cat((silence, silence, parts["T"]), dim=-1)
        av_only = torch.cat((parts["A"], parts["V"], silence), dim=-1)
        detached_readouts = {name: value.detach() for name, value in self.graph_core.named_parameters()}
        text_states = functional_call(self.graph_core, detached_readouts,
                                      (text_only, main.adjacency, relations, attention_mask), strict=True)
        av_states = functional_call(self.graph_core, detached_readouts,
                                    (av_only, main.adjacency, relations, attention_mask), strict=True)
        text_logits = self.e1["text_output"](torch.cat((text_only, *text_states), dim=-1))
        offset = text_logits.detach()
        if self.arm == "B0":
            posterior = torch.full_like(offset, 1 / offset.shape[-1])
        else:
            posterior = torch.softmax(offset, dim=-1)
        av_features = self.e1["av_readout"](torch.cat((av_only, av_states[-1]), dim=-1))
        condition = self.e1["text_condition"](posterior)
        bounded = 2 * torch.tanh(self.e1["extra_output"](av_features * (1 + torch.tanh(condition))))
        centered = bounded - bounded.mean(dim=-1, keepdim=True)
        extra_logits = centered if self.arm == "B0" else offset + centered
        mechanism = self._auxiliary_diagnostics(main.mask, offset, bounded, centered) if collect_mechanism else {}
        return AuxiliaryOutput(text_logits, extra_logits), mechanism

    @staticmethod
    @torch.no_grad()
    def _auxiliary_diagnostics(mask, offset, bounded, centered):
        text_probabilities = offset.softmax(dim=-1).topk(2, dim=-1).values
        return {"text_confidence": text_probabilities[..., 0] * mask,
                "text_margin": (text_probabilities[..., 0] - text_probabilities[..., 1]) * mask,
                "extra_residual_norm": centered.norm(dim=-1) * mask,
                "extra_saturation_fraction": (bounded.abs() >= 1.9).float().mean(dim=-1) * mask}
