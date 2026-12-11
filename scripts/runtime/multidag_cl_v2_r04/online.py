"""R04 Dense, Scan and Step with the CHAIN04 recurrence and native input checks."""

from dataclasses import dataclass
from typing import Optional

import torch

from models.experimental.multidag_cl_design007_ecml import DeploymentOutput, TrackDeployment, coefficients, readout
from models.experimental.v2_r04.model import PRIVATE_WIDTH, Condition, R04, exclusive_prefix
from scripts.runtime.multidag_cl_chain04.integration import (
    Evidence, PTrack, StreamState, _batch_evidence, _options, _tensor, block_support,
)


@dataclass(frozen=True)
class R04Evidence(Evidence):
    condition: Optional[Condition] = None
    cache: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class R04State:
    track: StreamState
    counts: torch.Tensor

    def storage_bytes(self):
        return {**self.track.storage_bytes(), "modality_counts": self.counts.numel() * self.counts.element_size()}


def cache_prefix(initial, tracks, valid):
    written = torch.cat((initial.unsqueeze(-2), tracks[..., :3, :]), dim=-2)
    return exclusive_prefix(written).transpose(2, 3) * valid[..., None, None, None]


def build_interface(model):
    return R04Online(model) if isinstance(model, R04) else PTrack(model)


class R04Online(PTrack):
    def __init__(self, model):
        if not isinstance(model, R04):
            raise TypeError("R04 online requires an R04 module")
        super().__init__(model)

    def _dense(self, inputs, observe):
        result = super()._dense(inputs, observe)
        if not observe:
            return result
        output, view = result
        assigned = view.speaker_slot[..., None] == view.speaker_slot.new_tensor((0, 1))
        initial = view.h0[..., None, :] * assigned[..., None]
        return output, R04Evidence(**vars(view), condition=output.condition,
                                  cache=cache_prefix(initial, view.track_states, view.valid))

    @torch.inference_mode()
    def scan(self, *, text_features, audio_features, visual_features, lengths,
             speaker_ids_int, attention_mask, active_modalities=None, availability=None, observe=False):
        self._eval()
        inputs = dict(text_features=text_features, audio_features=audio_features, visual_features=visual_features,
                      lengths=lengths, speaker_ids_int=speaker_ids_int, attention_mask=attention_mask,
                      availability=availability, active_modalities=active_modalities)
        valid, first, assigned, visible = self._batch(inputs, observe)
        h0 = TrackDeployment._current(self.model, self._features(inputs, valid), valid, visible)
        return self._scan_encoded(h0, valid, first, assigned, visible, speaker_ids_int, lengths, observe=observe)

    def _scan_encoded(self, h0, valid, first, assigned, visible, speaker_ids_int, lengths, *, observe):
        initial = h0[..., None, :] * assigned[..., None]
        c0 = exclusive_prefix(initial)
        position = torch.arange(1, valid.size(1) + 1, dtype=h0.dtype, device=h0.device)
        scale = (valid / position)[..., None, None]
        strict, mixed = torch.zeros_like(initial), initial
        states, tracks, histories, caches, coeffs = [h0], [], [], [], []
        for i, (layer, c) in enumerate(zip(self.model.graph_core.readouts, coefficients(valid, h0.dtype))):
            # The CHAIN04 strict_scan recurrence with its unscaled C0 exposed
            # to the classifier and the other native caches to observation.
            prefix = exclusive_prefix(mixed) if i else c0
            strict = scale * (prefix + strict)
            mixed = strict + c[..., None] * initial
            states.append(readout(layer, mixed, first) * valid[..., None])
            if observe:
                tracks.append(mixed)
                histories.append(strict)
                caches.append(prefix)
                coeffs.append(c)
        mask = valid[..., None, None]
        counts = exclusive_prefix((assigned[..., None] & visible[..., None, :]).to(torch.int64))
        terms = self.model.condition(h0, visible, first, c0[..., :PRIVATE_WIDTH] * mask, counts * mask)
        logits, _ = self.model.classify(torch.cat(states, -1), terms)
        logits = logits * valid[..., None]
        output = DeploymentOutput(logits, logits.softmax(-1), valid)
        if not observe:
            return output
        view = _batch_evidence(h0, torch.stack(tracks, 3), torch.stack(histories, 3), torch.cat(coeffs, -1),
                               valid, visible, assigned, speaker_ids_int, lengths)
        cache = torch.stack(caches, 2) * valid[..., None, None, None]
        return output, R04Evidence(**vars(view), condition=terms, cache=cache)

    @torch.inference_mode()
    def initial_state(self, *, track_support=False):
        base = super().initial_state(track_support=track_support)
        return R04State(base, self.weight.new_zeros(2, 3, dtype=torch.int64))

    @torch.inference_mode()
    def step(self, state, *, speaker_id, text_features, audio_features, visual_features,
             availability=None, active_modalities=None, observe=False):
        self._eval()
        if type(state) is not R04State:
            raise ValueError("invalid R04 stream state")
        base, counts = state.track, state.counts
        speakers, slot = self._state(base, speaker_id, observe)
        _tensor(counts, (2, 3), torch.int64, self.weight.device, "state modality counts")
        invalid = (counts < 0).any() | (counts > base.count).any() | (counts[0] > base.count - counts[1]).any()
        if invalid | counts[len(base.speakers):].any():
            raise ValueError("invalid R04 state modality counts")
        valid = self.weight.new_ones((), dtype=torch.bool)
        visible = _options(availability, active_modalities, valid, observe)
        inputs = dict(text_features=text_features, audio_features=audio_features, visual_features=visual_features)
        h0 = TrackDeployment._current(self.model, self._features(inputs, valid), valid, visible)
        return self._step_encoded(state, h0, valid, visible, speakers, slot, observe=observe)

    def _step_encoded(self, state, h0, valid, visible, speakers, slot, *, observe):
        base, counts = state.track, state.counts
        first = valid.new_tensor(slot == 0)
        initial = torch.stack((h0 * first, h0 * ~first))
        strict, coefficient, scale = torch.zeros_like(initial), 1., 1. / (base.count + 1)
        written, states = [initial], [h0]
        tracks, histories, coeffs = [], [], []
        for i, layer in enumerate(self.model.graph_core.readouts):
            strict = scale * (base.sums[i] + strict)
            coefficient = scale * coefficient + self.model.graph_core.initial_residual
            mixed = strict + coefficient * initial
            states.append(readout(layer, mixed, first))
            if i < 3:
                written.append(mixed)
            if observe:
                tracks.append(mixed)
                histories.append(strict)
                coeffs.append(coefficient)

        terms = self.model.condition(h0, visible, first, base.sums[0, :, :PRIVATE_WIDTH], counts)
        logits, _ = self.model.classify(torch.cat(states), terms)
        sums = base.sums + torch.stack(written)
        if not torch.isfinite(sums).all() or not torch.isfinite(logits).all():
            raise ValueError("R04 step overflowed FP32")
        updated_counts = counts.clone()
        updated_counts[slot] += visible
        support = base.support
        if support is not None:
            support = support.clone()
            support[slot] |= block_support(visible)
        updated = R04State(StreamState(sums, base.count + 1, speakers, support), updated_counts)
        if not observe:
            return logits, updated
        seen = valid.new_tensor([i < len(base.speakers) for i in range(2)])
        view = R04Evidence(h0, torch.stack(tracks, 1), torch.stack(histories, 1), h0.new_tensor(coeffs),
                           valid.new_tensor(slot, dtype=torch.int64), valid, visible, seen, base.support.clone(),
                           valid.new_tensor(speakers[slot], dtype=torch.int64), condition=terms, cache=base.sums)
        return logits, updated, view
