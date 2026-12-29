"""Fixed post-update exponential averaging for MELD R34 evaluation only."""
from copy import deepcopy

import torch


def _check_decay(decay):
    if type(decay) is not float or decay not in (.90, .95, .98, .99, .995):
        raise ValueError("invalid R34 EMA decay")


def validate(state, decay, expected_steps, live_weights):
    """Check the shadow in a committed slot before either replay or resume."""
    _check_decay(decay)
    if (not isinstance(state, dict) or set(state) != {"decay", "steps", "model"}
            or type(state["decay"]) is not float or state["decay"] != decay
            or type(expected_steps) is not int or expected_steps <= 0
            or type(state["steps"]) is not int or state["steps"] != expected_steps):
        raise ValueError("R34 EMA decay or update count mismatch")
    values = state["model"]
    if not isinstance(values, dict) or not values or values.keys() != live_weights.keys():
        raise ValueError("R34 EMA state keys changed")
    for name, ref in live_weights.items():
        tensor = values[name]
        if (not torch.is_tensor(tensor) or tensor.shape != ref.shape or tensor.dtype != ref.dtype
                or tensor.layout != torch.strided or not torch.isfinite(tensor).all()):
            raise ValueError(f"invalid R34 EMA tensor: {name}")


class EMA:
    """An independent, gradient-free evaluation copy with the live model's buffers."""

    def __init__(self, model, decay):
        _check_decay(decay)
        self.decay = decay
        self.steps = 0
        self.model = deepcopy(model).requires_grad_(False).eval()

    @torch.no_grad()
    def update(self, live_model):
        # Copy the first post-optimizer value so the random initialization
        # never enters the average. Later updates stay entirely on device.
        params = dict(live_model.named_parameters())
        for name, target in self.model.named_parameters():
            if self.steps:
                target.lerp_(params[name], 1.0 - self.decay)
            else:
                target.copy_(params[name])
        buffers = dict(live_model.named_buffers())
        for name, target in self.model.named_buffers():
            target.copy_(buffers[name])
        self.steps += 1

    def state_dict(self):
        return dict(decay=self.decay, steps=self.steps,
                    model={k: v.clone() for k, v in self.model.state_dict().items()})

    def load_state_dict(self, state, expected_steps):
        validate(state, self.decay, expected_steps, self.model.state_dict())
        self.model.load_state_dict(state["model"], strict=True)
        self.steps = expected_steps
