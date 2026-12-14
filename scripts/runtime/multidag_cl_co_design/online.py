"""Recipe-bound streaming adapter. Real Best online certification is a later task."""

from dataclasses import replace

import torch

from models.experimental.co_design.model import CoDesign, correction, current_view, pair_gate
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_v2_r03.objective import deterministic_classifier


class Online(PTrack):
    def __init__(self, model):
        if not model.deploy:
            raise ValueError("streaming requires the recipe-bound deployment")
        super().__init__(model)
        self.native = PTrack(model._native_deployment if isinstance(model, CoDesign) else model)

    @torch.inference_mode()
    def step(self, state, *, observe=False, **inputs):
        mode = getattr(self.model, "readout_mode", "native")
        if mode == "native" or state.count == 0:
            return self.native.step(state, observe=observe, **inputs)
        self._eval()
        # Native observe=True also expects support tracking. Carry a temporary
        # zero observation cache if this session opted out of that diagnostic.
        if state.support is None:
            if observe:
                raise ValueError("observed Step requires a session with support tracking")
            observed_state = replace(state, support=state.sums.new_zeros((2, 4), dtype=torch.bool))
        else:
            observed_state = state
        v, new_state, evidence = self.native.step(observed_state, observe=True, **inputs)
        inverse = evidence.h0.new_tensor(1. / new_state.count)
        c = current_view(self.model.graph_core, evidence.h0, inverse)
        u = deterministic_classifier(self.model.classifier, c)
        z = u + correction(v - u, pair_gate(u), mode)
        if not torch.isfinite(z).all():
            raise ValueError("co-design step overflowed FP32")
        if state.support is None:
            new_state = replace(new_state, support=None)
        return (z, new_state, evidence) if observe else (z, new_state)
