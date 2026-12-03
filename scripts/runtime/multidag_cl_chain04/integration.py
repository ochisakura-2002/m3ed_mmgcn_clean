"""Dense training and causal deployment of the frozen DESIGN_003 P-Track."""

from dataclasses import dataclass
from sys import getsizeof
from typing import Optional

import torch
from models.experimental.multidag_cl_design006_pair_moment import strict_scan
from models.experimental.multidag_cl_design007_ecml import (
    DeploymentOutput, TrackDeployment, availability_mask, coefficients, readout, slots,
)
from models.multidag_cl.graph_core_variants.common import row_operator, valid_prefix

from models.multidag_cl.deep_integrated_003.model import BLOCKS, PRODUCT, RAW, DeepIntegrated003


MAX_ID = (1 << 63) - 1
WIDTH = 384
FEATURES = ("audio_features", "visual_features", "text_features")


@dataclass(frozen=True)
class Evidence:
    h0: torch.Tensor
    track_states: torch.Tensor
    strict_history: torch.Tensor
    current_coeff: torch.Tensor
    speaker_slot: torch.Tensor
    valid: torch.Tensor
    availability: torch.Tensor
    history_speaker_seen: torch.Tensor
    history_block_available: torch.Tensor
    speaker_ids_int: torch.Tensor
    lengths: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class StreamState:
    sums: torch.Tensor
    count: int = 0
    speakers: tuple = ()
    support: Optional[torch.Tensor] = None

    def storage_bytes(self):
        return {
            "sums": self.sums.numel() * self.sums.element_size(),
            "support": 0 if self.support is None else self.support.numel() * self.support.element_size(),
            "count_and_ids_python": getsizeof(self.count) + getsizeof(self.speakers)
            + sum(getsizeof(i) for i in self.speakers),
        }


def block_support(visible):
    joint = visible[..., 2] & visible[..., :2].any(-1)
    return torch.cat((visible, joint[..., None]), -1)


def _is_id(value):
    return type(value) is int and 0 <= value <= MAX_ID


def _tensor(value, shape, dtype, device, name):
    if (not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype
            or value.device != device or value.layout != torch.strided):
        raise ValueError(f"invalid {name} shape, dtype, device or layout")


def _options(availability, active_modalities, valid, observe):
    if type(observe) is not bool or (active_modalities is not None and type(active_modalities) is not str):
        raise TypeError("invalid observation flag or modality selector type")
    if availability is not None:
        _tensor(availability, (*valid.shape, 3), torch.bool, valid.device, "availability")
    return availability_mask(valid, availability, active_modalities)


def _batch_evidence(h0, mixed, history, c, valid, visible, assigned, ids, lengths):
    def prior_any(values):
        prefix = values.to(torch.int64)[:, :-1].cumsum(1)
        return torch.cat((torch.zeros_like(values[:, :1]), prefix > 0), dim=1)

    support = assigned[..., None] & block_support(visible)[..., None, :]
    speaker_slot = assigned[..., 1].long().masked_fill(~valid, -1)
    return Evidence(h0, mixed, history, c, speaker_slot, valid, visible,
                    prior_any(assigned) & valid[..., None],
                    prior_any(support) & valid[..., None, None], ids, lengths)


class PTrack:
    """Stateless interface around the original training or deployed module."""

    def __init__(self, model):
        if not isinstance(model, DeepIntegrated003) or model.arm != PRODUCT:
            raise ValueError("expected the original P-Track model")
        self.model = model

    @property
    def weight(self):
        return self.model.classifier[0].weight

    def _eval(self):
        if any(module.training for module in self.model.modules()):
            raise ValueError("deployment requires eval mode")
        if self.weight.dtype != torch.float32:
            raise ValueError("deployment requires FP32 model weights")
        if torch.is_autocast_enabled(self.weight.device.type):
            raise ValueError("deployment requires FP32 without autocast")

    def _features(self, inputs, valid):
        values = tuple(inputs[key] for key in FEATURES)
        for name, value in zip(BLOCKS, values):
            _tensor(value, (*valid.shape, RAW[name]), torch.float32, self.weight.device, name)
        return values

    def _batch(self, inputs, observe):
        mask = inputs["attention_mask"]
        if not isinstance(mask, torch.Tensor) or mask.device != self.weight.device or mask.layout != torch.strided:
            raise ValueError("attention_mask must be a tensor on the model device")
        valid = valid_prefix(mask)
        lengths, ids = inputs["lengths"], inputs["speaker_ids_int"]
        _tensor(lengths, valid.shape[:1], torch.int64, valid.device, "lengths")
        _tensor(ids, valid.shape, torch.int64, valid.device, "speaker IDs")
        if not torch.equal(lengths, valid.sum(1)) or (valid & (ids < 0)).any():
            raise ValueError("invalid lengths or negative valid speaker IDs")
        first, assigned = slots(valid, ids)
        visible = _options(inputs.get("availability"), inputs.get("active_modalities"), valid, observe)
        return valid, first, assigned, visible

    def dense(self, *, observe=False, **inputs):
        """The original forward and autograd. With observe, return output and Evidence."""
        if self.model.training:
            if self.model.deploy:
                raise ValueError("deployment requires eval mode")
            return self._dense(inputs, observe)
        self._eval()
        with torch.inference_mode():
            return self._dense(inputs, observe)

    def _dense(self, inputs, observe):
        valid, _, assigned, visible = self._batch(inputs, observe)
        self._features(inputs, valid)
        output = self.model(**inputs)
        if not observe:
            return output
        h0 = output.layer_states[0]
        initial = h0[..., None, :] * assigned[..., None]
        op = row_operator(output.adjacency, valid, self_terms=True)
        tracks = self._dense_tracks(initial, op)
        c = torch.cat(tuple(coefficients(valid, h0.dtype)), -1)
        views = _batch_evidence(h0, tracks, strict_scan(initial, valid), c, valid, visible, assigned,
                                inputs["speaker_ids_int"], inputs["lengths"])
        return output, views

    def _dense_tracks(self, initial, operator):
        # Explicit observation of the TrackCore recurrence before relation projection.
        sources = initial.transpose(1, 2).contiguous()
        mixed = sources
        stages = []
        for _ in self.model.graph_core.readouts:
            mixed = (torch.einsum("bij,bkjh->bkih", operator, mixed)
                     + self.model.graph_core.initial_residual * sources)
            stages.append(mixed.transpose(1, 2))
        return torch.stack(stages, dim=3)

    def _scan_h0(self, h0, valid, first, assigned, *, observe=False):
        initial = h0[..., None, :] * assigned[..., None]
        history = strict_scan(initial, valid)
        states, tracks, coeffs = [h0], [], []
        for i, (layer, c) in enumerate(zip(self.model.graph_core.readouts, coefficients(valid, h0.dtype))):
            mixed = history[..., i, :] + c[..., None] * initial
            states.append(readout(layer, mixed, first) * valid[..., None])
            if observe:
                tracks.append(mixed)
                coeffs.append(c)
        logits = self.model.classifier(torch.cat(states, -1)) * valid[..., None]
        output = DeploymentOutput(logits, logits.softmax(-1), valid)
        if observe:
            return output, torch.stack(tracks, 3), history, torch.cat(coeffs, -1)
        return output

    @torch.inference_mode()
    def scan(self, *, text_features, audio_features, visual_features, lengths,
             speaker_ids_int, attention_mask, active_modalities=None, availability=None, observe=False):
        self._eval()
        inputs = dict(text_features=text_features, audio_features=audio_features, visual_features=visual_features,
                      lengths=lengths, speaker_ids_int=speaker_ids_int, attention_mask=attention_mask,
                      availability=availability, active_modalities=active_modalities)
        valid, first, assigned, visible = self._batch(inputs, observe)
        h0 = TrackDeployment._current(self.model, self._features(inputs, valid), valid, visible)
        result = self._scan_h0(h0, valid, first, assigned, observe=observe)
        if not observe:
            return result
        output, tracks, history, c = result
        return output, _batch_evidence(h0, tracks, history, c, valid, visible, assigned,
                                       speaker_ids_int, lengths)

    @torch.inference_mode()
    def initial_state(self, *, track_support=False):
        self._eval()
        if type(track_support) is not bool:
            raise TypeError("track_support must be bool")
        support = self.weight.new_zeros(2, 4, dtype=torch.bool) if track_support else None
        return StreamState(self.weight.new_zeros(4, 2, WIDTH), support=support)

    def _state(self, state, speaker_id, observe):
        if type(state) is not StreamState or not _is_id(speaker_id):
            raise ValueError("invalid stream state or speaker ID")
        n, speakers, sums, support = state.count, state.speakers, state.sums, state.support
        if (not _is_id(n) or n == MAX_ID or type(speakers) is not tuple or len(speakers) > 2
                or any(not _is_id(s) for s in speakers) or len(set(speakers)) != len(speakers)
                or n < len(speakers) or bool(n) != bool(speakers)):
            raise ValueError("invalid persisted count or speaker slots")
        _tensor(sums, (4, 2, WIDTH), torch.float32, self.weight.device, "state sums")
        if (sums.requires_grad or not torch.isfinite(sums).all()
                or (len(speakers) < 2 and torch.count_nonzero(sums[:, len(speakers):]))):
            raise ValueError("nonfinite, differentiable or unbound state sums")
        if support is not None:
            _tensor(support, (2, 4), torch.bool, sums.device, "state support")
            if support[len(speakers):].any():
                raise ValueError("nonzero support for an unbound speaker")
        if observe and support is None:
            raise ValueError("Step observation requires initial_state(track_support=True)")
        if speaker_id in speakers:
            return speakers, speakers.index(speaker_id)
        if len(speakers) == 2:
            raise ValueError("P-Track supports at most two speakers")
        return (*speakers, speaker_id), len(speakers)

    def _step_h0(self, state, x, slot, *, observe=False):
        first = x.new_tensor(slot == 0, dtype=torch.bool)
        initial = torch.stack((x * first, x * ~first))
        strict, c, d = torch.zeros_like(initial), 1., 1. / (state.count + 1)
        cached, states = [initial], [x]
        tracks, histories, coeffs = [], [], []
        for i, layer in enumerate(self.model.graph_core.readouts):
            strict = d * (state.sums[i] + strict)
            c = d * c + self.model.graph_core.initial_residual
            mixed = strict + c * initial
            states.append(readout(layer, mixed, first))
            if i < 3:
                cached.append(mixed)
            if observe:
                tracks.append(mixed)
                histories.append(strict)
                coeffs.append(c)
        logits = self.model.classifier(torch.cat(states))
        sums = state.sums + torch.stack(cached)
        return (logits, sums, torch.stack(tracks, 1), torch.stack(histories, 1), x.new_tensor(coeffs)
                ) if observe else (logits, sums)

    @torch.inference_mode()
    def step(self, state, *, speaker_id, text_features, audio_features, visual_features,
             availability=None, active_modalities=None, observe=False):
        self._eval()
        speakers, slot = self._state(state, speaker_id, observe)
        valid = self.weight.new_ones((), dtype=torch.bool)
        visible = _options(availability, active_modalities, valid, observe)
        inputs = dict(text_features=text_features, audio_features=audio_features, visual_features=visual_features)
        x = TrackDeployment._current(self.model, self._features(inputs, valid), valid, visible)
        logits, sums, *observations = self._step_h0(state, x, slot, observe=observe)
        if not torch.isfinite(sums).all() or not torch.isfinite(logits).all():
            raise ValueError("step overflowed FP32")
        support = state.support
        if support is not None:
            support = support.clone()
            support[slot] |= block_support(visible)
        next_state = StreamState(sums, state.count + 1, speakers, support)
        if not observe:
            return logits, next_state
        mixed, history, c = observations
        seen = self.weight.new_tensor([i < len(state.speakers) for i in range(2)], dtype=torch.bool)
        views = Evidence(x, mixed, history, c, valid.new_tensor(slot, dtype=torch.int64), valid, visible,
                         seen, state.support.clone(), valid.new_tensor(speaker_id, dtype=torch.int64))
        return logits, next_state, views
