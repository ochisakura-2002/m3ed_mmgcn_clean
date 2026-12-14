"""Recipe-bound readouts over the original P-Track representation."""

from copy import deepcopy
from functools import partial

import torch
from torch import nn

from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003

A, TAU, LAMBDA = 0.25, 1.0, 0.10
MODES = {
    "OFF": ("native", "off"), "AB": ("pair", "balanced"),
    "A": ("pair", "off"), "B": ("native", "balanced"),
    "S+B": ("scalar", "balanced"), "A+U": ("pair", "uniform"),
}


def pair_gate(current):
    d = ((current.max(dim=-1, keepdim=True).values - current) / TAU).square()
    return A + (1 - A) / (1 + d[..., :, None] + d[..., None, :])


def edge_values(gate):
    i, j = torch.triu_indices(6, 6, offset=1, device=gate.device)
    return gate[..., i, j]


def correction(delta, gate, mode):
    if mode == "pair":
        return (gate * (delta[..., :, None] - delta[..., None, :])).sum(-1) / 6
    centered = delta - delta.mean(dim=-1, keepdim=True)
    if mode == "scalar":
        return edge_values(gate).mean(dim=-1, keepdim=True) * centered
    if mode != "native":
        raise ValueError("unknown co-design projector")
    return centered


def current_view(core, x, inverse_position):
    coefficient = torch.ones_like(inverse_position)
    states = [x]
    zero = torch.zeros_like(x)
    for readout in core.readouts:
        coefficient = coefficient * inverse_position + core.initial_residual
        states.append(readout(torch.cat((coefficient * x, zero), dim=-1)))
    return torch.cat(states, dim=-1)


def dense_current(core, full):
    inverse_position = torch.arange(1, full.size(1) + 1, device=full.device, dtype=full.dtype).reciprocal()
    return current_view(core, full[..., :core.hidden_dim], inverse_position[:, None])


def hidden(classifier, view):
    for i in range(4):
        view = classifier[i](view)
    return view


class PairClassifier(nn.Sequential):
    def __init__(self, native, core, mode):
        super().__init__(*native.children())
        # GraphCore remains registered exactly once, on the original parameter path.
        self.current = partial(dense_current, core)
        self.mode = mode
        self.train(native.training)

    def forward(self, full):
        if full.ndim != 3:
            raise ValueError("use the recipe-bound adapter for co-design streaming")
        c, v = hidden(self, self.current(full)), hidden(self, full)
        u0 = self[5](c)
        if self.training:
            shared = self[4](torch.ones_like(v))
            u, v = self[5](shared * c), self[5](shared * v)
        else:
            u, v = u0, self[5](v)
        z = u + correction(v - u, pair_gate(u0), self.mode)
        # In a canonical valid prefix, only position zero has no strict history.
        return torch.cat((v[:, :1], z[:, 1:]), dim=1)


class CoDesign(DeepIntegrated003):
    """Bind the original modules to a named candidate without rebuilding its optimizer."""

    def __init__(self, native, recipe):
        if type(native) is not DeepIntegrated003 or native.arm != PRODUCT or recipe["arm"] == "OFF":
            raise ValueError("co-design requires the original P-Track and an active recipe")
        nn.Module.__init__(self)
        self.arm, self.deploy, self.w100_fixture = native.arm, native.deploy, native.w100_fixture
        self.graph_width, self.relation_builder = native.graph_width, native.relation_builder
        self.recipe = deepcopy(recipe)
        self.readout_mode, self.risk_mode = MODES[self.recipe["arm"]]
        for name, module in native.named_children():
            self.add_module(name, module)
        if self.readout_mode != "native":
            self.classifier = PairClassifier(native.classifier, self.graph_core, self.readout_mode)
        self.train(native.training)
        # The recipe-bound stream adapter can use the native head with the same
        # parameter objects. Keep the temporary model view outside registration.
        if self.deploy:
            object.__setattr__(self, "_native_deployment", native)

    def get_extra_state(self):
        return {**super().get_extra_state(), "co_design_recipe": deepcopy(self.recipe)}

    def deployment(self):
        return CoDesign(super().deployment(), self.recipe).eval()


def load_deployment(state, *, recipe, device="cpu"):
    """The caller must supply the expected recipe, including the exact arm and source."""
    native = DeepIntegrated003(PRODUCT, deploy=True).to(device).eval()
    model = native if recipe["arm"] == "OFF" else CoDesign(native, recipe)
    model.load_state_dict(state, strict=True)
    return model.eval()
