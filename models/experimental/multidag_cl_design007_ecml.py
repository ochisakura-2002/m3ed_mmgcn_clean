"""A1 evidence decomposition and P-Track deployment."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from models.experimental.multidag_cl_design006_pair_moment import strict_scan
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, FACTOR, PRODUCT, RAW, SQRT2, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.ta_v0 import LABEL_VOCAB


ARM = "A1"
PARAMETERS = (2326402, 2325238)
WEIGHT = .2
WIDTH = 384
ATOL, RTOL = 1e-6, 1e-5


def coefficients(valid, dtype):
    position = torch.arange(1, valid.size(1) + 1, dtype=dtype, device=valid.device)
    diagonal = valid / position
    residual = .1 * valid.to(dtype)
    current = valid.to(dtype)
    for _ in range(4):
        current = diagonal * current + residual
        yield current[..., None]


def slots(valid, speakers):
    first = valid & (speakers == speakers[:, :1])
    other = valid & ~first
    second_index = other.to(torch.int64).argmax(1, keepdim=True)
    if torch.any(other & (speakers != speakers.gather(1, second_index))):
        raise ValueError("P-Track supports at most two speakers")
    return first, torch.stack((first, other), dim=-1)


def readout(layer, tracks, first):
    slot0, slot1 = tracks.unbind(-2)
    same = torch.where(first[..., None], slot0, slot1)
    other = torch.where(first[..., None], slot1, slot0)
    return layer(torch.cat((same, other), dim=-1))


def evidence(model, output, speakers, target):
    x = output.layer_states[0]
    blocks = model.classifier[0].weight.split(WIDTH, dim=1)
    layers = model.graph_core.readouts
    if target == "h":
        first, assigned = slots(output.mask, speakers)
        history = strict_scan(x.unsqueeze(-2) * assigned[..., None], output.mask)
        return sum(F.linear(readout(layer, history[..., i, :], first), w)
                   for i, (layer, w) in enumerate(zip(layers, blocks[1:])))
    columns = {"p": slice(None, -FACTOR), "q": slice(-FACTOR, None)}[target]
    here = x[..., columns]
    result = F.linear(here, blocks[0][:, columns])
    for c, layer, w in zip(coefficients(output.mask, x.dtype), layers, blocks[1:]):
        same = layer.weight[:, :WIDTH]
        result = result + F.linear(F.linear(c * here, same[:, columns]), w)
    return result


def support(output, target):
    visible = output.availability
    if target == "q":
        return output.mask & visible[..., 2] & visible[..., :2].any(-1)
    if target == "h":
        prefix = F.pad(visible.any(-1)[:, :-1].to(torch.int64).cumsum(1), (1, 0))
        return output.mask & (prefix > 0)
    raise ValueError("invalid A1 target")


def fixed_tail(model, a):
    middle, final = model.classifier[2], model.classifier[5]
    hidden = F.linear(a.relu(), middle.weight.detach(), middle.bias.detach()).relu()
    return F.linear(hidden, final.weight.detach(), final.bias.detach())


@dataclass(frozen=True)
class Condition:
    loss: torch.Tensor
    supported: torch.Tensor
    reference: torch.Tensor
    full: torch.Tensor
    reference_inversions: torch.Tensor
    common_inversions: torch.Tensor
    by_utterance: torch.Tensor

    def counts(self):
        names = ("supported", "reference_utterances", "reference_pairs", "common_utterances", "common_pairs",
                 "loss_nonzero")
        counts = torch.stack((self.supported.sum(), self.reference_inversions.any(1).sum(),
                              self.reference_inversions.sum(), self.common_inversions.any(1).sum(),
                              self.common_inversions.sum(), (self.loss.detach() > 0).long()))
        return {**dict(zip(names, counts.cpu().tolist())), "effective_denominator": max(1, len(self.reference))}


def conditional(model, output, speakers, labels, a, target, *, term=None):
    selected = support(output, target)
    g = evidence(model, output, speakers, target) if term is None else term
    # Gather first. Neither the reference nor the deterministic full branch uses
    # train-mode modules or connects the main affine and tail to this objective.
    active_a, active_g = a.detach()[selected], g[selected]
    with torch.no_grad():
        reference = fixed_tail(model, active_a - active_g.detach()).double()
    full = fixed_tail(model, active_a + (active_g - active_g.detach())).double()
    if not torch.isfinite(reference).all() or not torch.isfinite(full).all():
        raise ValueError("nonfinite A1 condition logits")
    y = labels[selected].unsqueeze(1)
    negatives = torch.arange(len(LABEL_VOCAB), device=y.device) != y
    reference_neg = reference[negatives].reshape(-1, len(LABEL_VOCAB) - 1)
    full_neg = full[negatives].reshape_as(reference_neg)
    deficit = (reference_neg - reference.gather(1, y)).relu()
    gap = full_neg - full.gather(1, y)
    weight = reference_neg.softmax(-1) * (deficit / (1 + deficit))
    by_utterance = (weight * gap.relu()).sum(1)
    return Condition(by_utterance.sum() / max(1, len(y)), selected, reference, full,
                     deficit > 0, (deficit > 0) & (gap > 0), by_utterance)


@dataclass(frozen=True)
class StreamState:
    sums: torch.Tensor  # [four depths, two speaker slots, 384]
    count: int = 0
    speakers: tuple = ()


@dataclass(frozen=True)
class DeploymentOutput:
    logits_ta: torch.Tensor
    prob_ta: torch.Tensor
    mask: torch.Tensor


def availability_mask(valid, availability, active_modalities):
    shape = (*valid.shape, 3)
    if availability is None:
        availability = valid[..., None].expand(shape)
    if (availability.shape != shape or availability.dtype != torch.bool
            or availability.device != valid.device):
        raise ValueError("expected bool availability on the input device")
    if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
        raise ValueError("invalid modality selector")
    if active_modalities is not None:
        availability = availability & valid.new_tensor([m in active_modalities for m in BLOCKS])
    return availability & valid[..., None]


class TrackDeployment(DeepIntegrated003):
    """Original P deployment state schema, with scan as the batch entry point."""

    labels = LABEL_VOCAB

    def __init__(self):
        super().__init__(PRODUCT, deploy=True)
        self.eval()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if not strict:
            raise ValueError("P-Track deployment requires strict load")
        expected = self.state_dict()
        if (expected.keys() != state_dict.keys()
                or any(not isinstance(state_dict[k], torch.Tensor) or state_dict[k].dtype != v.dtype
                       or state_dict[k].shape != v.shape for k, v in expected.items()
                       if isinstance(v, torch.Tensor))):
            raise ValueError("P-Track deployment state keys, shapes or dtypes differ")
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def _current(self, features, valid, visible):
        private, factors = {}, {}
        device = self.classifier[0].weight.device
        for i, (name, value) in enumerate(zip(BLOCKS, features)):
            if value.dtype != torch.float32 or value.shape != (*valid.shape, RAW[name]) or value.device != device:
                raise ValueError(f"invalid {name} feature shape, dtype or device")
            if not torch.isfinite(value).all() or (valid.ndim and torch.count_nonzero(value[~valid])):
                raise ValueError(f"{name} features must be finite with exact zero padding")
            private[name], factors[name] = self.encoders[name](value, visible[..., i])
        pairs = interaction_pairs(factors, visible, additive=False)
        q = self.interaction(torch.cat(tuple(pairs.values()), -1)) / SQRT2
        return torch.cat((*private.values(), q), -1)

    @torch.inference_mode()
    def scan(self, *, text_features, audio_features, visual_features, lengths, speaker_ids_int,
             attention_mask, active_modalities=None, availability=None):
        if self.training:
            raise ValueError("deployment requires eval mode")
        valid = valid_prefix(attention_mask)
        if (lengths.device != valid.device or lengths.dtype != torch.int64
                or lengths.shape != valid.shape[:1] or not torch.equal(lengths, valid.sum(1))):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        if (speaker_ids_int.device != valid.device or speaker_ids_int.dtype != torch.int64
                or speaker_ids_int.shape != valid.shape):
            raise ValueError("speaker IDs must be int64 [B,L] on the input device")
        if valid.device != self.classifier[0].weight.device:
            raise ValueError("deployment mask must share the model device")
        visible = availability_mask(valid, availability, active_modalities)
        x = self._current((audio_features, visual_features, text_features), valid, visible)
        first, assigned = slots(valid, speaker_ids_int)
        initial = x.unsqueeze(-2) * assigned[..., None]
        strict = strict_scan(initial, valid)
        states = [x]
        for i, (layer, c) in enumerate(zip(self.graph_core.readouts, coefficients(valid, x.dtype))):
            mixed = strict[..., i, :] + c[..., None] * initial
            states.append(readout(layer, mixed, first) * valid[..., None])
        logits = self.classifier(torch.cat(states, -1)) * valid[..., None]
        return DeploymentOutput(logits, logits.softmax(-1), valid)

    forward = scan

    def initial_state(self):
        return StreamState(self.classifier[0].weight.new_zeros(4, 2, WIDTH))

    @torch.inference_mode()
    def step(self, state, *, speaker_id, text_features, audio_features, visual_features,
             availability=None, active_modalities=None):
        weight = self.classifier[0].weight
        if (self.training or not isinstance(state, StreamState)
                or state.sums.shape != (4, 2, WIDTH) or state.sums.device != weight.device
                or state.sums.dtype != torch.float32 or type(state.count) is not int
                or state.count < len(state.speakers) or len(set(state.speakers)) != len(state.speakers)
                or len(state.speakers) > 2 or bool(state.count) != bool(state.speakers)
                or type(speaker_id) is not int or not -(1 << 63) <= speaker_id < (1 << 63)):
            raise ValueError("invalid P-Track stream state, speaker or model mode")
        speakers = state.speakers
        if speaker_id not in speakers:
            if len(speakers) == 2:
                raise ValueError("P-Track supports at most two speakers")
            speakers = (*speakers, speaker_id)
        valid = torch.ones((), dtype=torch.bool, device=weight.device)
        visible = availability_mask(valid, availability, active_modalities)
        x = self._current((audio_features, visual_features, text_features), valid, visible)
        first = valid.new_tensor(speaker_id == speakers[0])
        initial = torch.stack((x * first, x * ~first))
        strict, c, d = torch.zeros_like(initial), 1., 1. / (state.count + 1)
        stored, states = [initial], [x]
        for i, layer in enumerate(self.graph_core.readouts):
            strict = d * (state.sums[i] + strict)
            c = d * c + .1
            mixed = strict + c * initial
            states.append(readout(layer, mixed, first))
            if i < 3:
                stored.append(mixed)
        logits = self.classifier(torch.cat(states))
        return logits, StreamState(state.sums + torch.stack(stored), state.count + 1, speakers)
