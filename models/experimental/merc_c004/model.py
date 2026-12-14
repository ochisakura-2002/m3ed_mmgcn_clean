"""C004-Y11 over the original P-Track modules and forward contract."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import PRODUCT, CandidateOutput, DeepIntegrated003

ARM = "C004-Y11"
PRIVATE_WEIGHT = 0.1
_readout_capture = ContextVar("c004_readout_capture", default=None)


def strict_history(full, core):
    width = core.hidden_dim
    current, *states = full.split(width, dim=-1)
    inverse_position = torch.arange(1, full.size(1) + 1, device=full.device, dtype=full.dtype).reciprocal()
    alpha = torch.ones_like(inverse_position)
    strict = []
    for state, readout in zip(states, core.readouts):
        alpha = alpha * inverse_position + core.initial_residual
        diagonal = alpha[:, None] * F.linear(current, readout.weight[:, :width])
        remainder = state - diagonal
        strict.append(torch.cat((torch.zeros_like(remainder[:, :1]), remainder[:, 1:]), dim=1))
    return torch.cat(strict, dim=-1)


def four_corners(classifier, c, d, direct):
    bias = classifier[0].bias
    first = tuple(classifier[1](v + bias) for v in (direct, c, d, torch.zeros_like(c)))
    full, current, history, zero = (classifier[3](classifier[2](v)) for v in first)
    return first, (full, current, history, zero), (full - current) - (history - zero)


@dataclass(frozen=True)
class C004Output(CandidateOutput):
    private_logits: Optional[torch.Tensor]
    mechanism: dict[str, torch.Tensor]


class JointReadout(nn.Sequential):
    def __init__(self, native, core, deploy):
        super().__init__(*native.children())
        # TrackCore keeps its single registration on the native model.
        self.history_view = partial(strict_history, core=core)
        self.deploy = deploy
        self.train(native.training)

    def forward(self, full):
        p, q, _ = full.split((320, 64, 1536), dim=-1)
        history = self.history_view(full)
        wp, wq, wh = self[0].weight.split((320, 64, 1536), dim=1)
        a, b, d = F.linear(p, wp), F.linear(q, wq), F.linear(history, wh)
        c = a + b
        direct = c + d
        first, second, joint = four_corners(self, c, d, direct)
        hidden = direct + joint
        multiplier = self[4](torch.ones_like(hidden))
        logits = self[5](multiplier * hidden)
        sink = _readout_capture.get()
        if sink is not None:
            private = self[5](multiplier * a) if not self.deploy and (self.training or sink["collect"]) else None
            sink.update(private_logits=private, history=history, mechanism={})
            if sink["collect"]:
                project = partial(F.linear, weight=self[5].weight)
                product, history_term, joint_term = (project(multiplier * v) for v in (b, d, joint))
                z0 = private if private is not None else self[5](multiplier * a)
                zc = z0 + product
                zl = zc + history_term
                # Counts of positive units before and after W2 at each ordered corner.
                activity = torch.stack([(v > 0).sum(-1) for v in (*first, *second)], dim=-1)
                crossings = torch.stack([((layer[0] > 0) != (v > 0)).sum(-1)
                                         for layer in (first, second) for v in layer[1:]], dim=-1)
                sink["mechanism"] = {
                    "z0": z0, "zC": zc, "zL": zl, "zStar": logits, "history_term": history_term,
                    "joint_term": joint_term, "product_term": product,
                    "joint_norm": joint.norm(dim=-1), "corner_activity": activity, "corner_crossings": crossings,
                }
        return logits


class C004(DeepIntegrated003):
    """Reuse all V1 parameters and modules, changing only the readout."""

    def __init__(self, native):
        if type(native) is not DeepIntegrated003 or native.arm != PRODUCT:
            raise ValueError("C004 requires the native P-Track module tree")
        nn.Module.__init__(self)
        self.arm, self.deploy, self.w100_fixture = native.arm, native.deploy, native.w100_fixture
        self.graph_width, self.relation_builder = native.graph_width, native.relation_builder
        self.export_mechanism = False
        for name, module in native.named_children():
            self.add_module(name, module)
        self.classifier = JointReadout(native.classifier, self.graph_core, self.deploy)
        self.train(native.training)

    def get_extra_state(self):
        return {**super().get_extra_state(), "candidate": ARM, "coordinate_version": 1,
                "J": 1, "P": 1, "private_ce": PRIVATE_WEIGHT if not self.deploy else None}

    def deployment(self):
        return C004(super().deployment()).eval()

    def _track_components(self, *args):
        # Endpoint evidence comes from the readout of the graph already computed by V1.
        return {}

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None, collect_mechanism=False):
        if attention_mask.dtype != torch.bool:
            raise TypeError("C004 expects the canonical bool attention mask")
        if (speaker_ids_int.shape == attention_mask.shape and speaker_ids_int.device == attention_mask.device
                and (speaker_ids_int[~attention_mask] != -1).any()):
            raise ValueError("padded speaker IDs must equal -1")
        sink = {"collect": collect_mechanism or self.export_mechanism}
        token = _readout_capture.set(sink)
        try:
            native = super().forward(text_features=text_features, audio_features=audio_features,
                                     visual_features=visual_features, lengths=lengths, speaker_ids_int=speaker_ids_int,
                                     attention_mask=attention_mask, active_modalities=active_modalities,
                                     availability=availability, collect_mechanism=collect_mechanism)
        finally:
            _readout_capture.reset(token)
        active = native.mask[..., None]
        private = sink["private_logits"]
        mechanism = {k: v.masked_fill(~(active if v.ndim == 3 else native.mask), 0)
                     for k, v in sink["mechanism"].items()}
        history = sink["history"].masked_fill(~active, 0)
        return C004Output(**vars(replace(native, readout_components={"H": history})),
                          private_logits=None if private is None else private.masked_fill(~active, 0),
                          mechanism=mechanism)


def make_model(*, enabled=False, deploy=False, native=None):
    if native is None:
        native = DeepIntegrated003(PRODUCT, deploy=deploy)
    return C004(native) if enabled else native
