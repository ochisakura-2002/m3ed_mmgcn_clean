"""R05 dense reference, direct batch Scan and stateful Step."""

from dataclasses import dataclass
from sys import getsizeof

import torch

from models.experimental.v2_r05.model import R05
from scripts.runtime.multidag_cl_chain04.integration import PTrack, StreamState, _options


@dataclass(frozen=True)
class State:
    track: StreamState
    past_available: bool = False

    def storage_bytes(self):
        return {**self.track.storage_bytes(), "past_available_python": getsizeof(self.past_available)}


class Online(PTrack):
    def __init__(self, model):
        if not isinstance(model, R05):
            raise TypeError("R05 Online expects an R05 model")
        super().__init__(model)

    def _batch_predict(self, inputs, *, dense, observe):
        self._eval()
        *prepared, _ = self.model.prepare(**inputs)
        output, tracks = self.model.encoded(*prepared, dense=dense, observe=observe)
        return (output, prepared[0], tracks) if observe else output

    @torch.inference_mode()
    def dense(self, *, observe=False, **inputs):
        return self._batch_predict(inputs, dense=True, observe=observe)

    @torch.inference_mode()
    def scan(self, *, observe=False, **inputs):
        return self._batch_predict(inputs, dense=False, observe=observe)

    def initial_state(self):
        return State(super().initial_state())

    def step_encoded(self, state, h0, visible, speakers, slot, *, observe=False):
        base = state.track
        valid = visible.new_ones(())
        same = valid.new_tensor(slot == 0)
        current = torch.stack((h0 * same, h0 * ~same))
        scale, coeff = 1. / (base.count + 1), 1.
        strict = torch.zeros_like(current)
        histories, written = [], [current]
        for depth, total in enumerate(base.sums.unbind(0)):
            strict = (total + strict) * scale
            histories.append(strict)
            if depth < 3:
                coeff = coeff * scale + .1
                written.append(strict + coeff * current)
        tracks = torch.stack(histories, -2)
        output = self.model.predict(h0, tracks, same, state.past_available, valid, visible)
        sums = base.sums + torch.stack(written)
        if not torch.isfinite(sums).all() or not torch.isfinite(output.logits_ta).all():
            raise ValueError("R05 Step overflowed FP32")
        updated = State(StreamState(sums, base.count + 1, speakers), state.past_available or bool(visible.any()))
        return (output, updated, tracks) if observe else (output, updated)

    @torch.inference_mode()
    def step(self, state, *, speaker_id, availability=None, active_modalities=None, observe=False, **features):
        self._eval()
        if (type(state) is not State or type(state.track) is not StreamState or type(state.past_available) is not bool
                or (state.track.count == 0 and state.past_available)):
            raise ValueError("invalid R05 stream state")
        speakers, slot = self._state(state.track, speaker_id, False)
        valid = self.weight.new_ones((), dtype=torch.bool)
        visible = _options(availability, active_modalities, valid, observe)
        values = self._features(features, valid)
        if not all(torch.isfinite(x).all() for x in values):
            raise ValueError("nonfinite R05 Step feature")
        h0, _ = self.model.encode(values, visible)
        return self.step_encoded(state, h0, visible, speakers, slot, observe=observe)


def build_interface(model):
    return Online(model) if isinstance(model, R05) else PTrack(model)
