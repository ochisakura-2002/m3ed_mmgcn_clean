"""PM-TRE: shared-support pair moments on strictly historical speaker slots."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, FACTOR, PRIVATE, PRODUCT, RAW, SEEDS, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.ta_v0 import LABEL_VOCAB


ARM = "PM"
SEED = SEEDS["shared"]
PRIVATE_SEED = SEED * 100000 + 601
DEPTH, ALPHA = 4, .1
PAIRS = ("TA", "TV")
TYPES = (*BLOCKS, *PAIRS)
PAYLOAD_WIDTHS = (*(PRIVATE[m] + 1 for m in BLOCKS), 193, 193)
PAYLOAD, CURRENT, GRID, JOINT = 709, 453, 128, 1477
PARAMETERS = (2128130, 2126966)
SHARED = ("encoders.", "auxiliary_heads.")


def strict_scan(initial, valid):
    """[B,L,2,D] -> [B,L,2,depth,D], with no current term in the result."""
    position = torch.arange(1, valid.size(1) + 1, device=valid.device, dtype=initial.dtype)
    diagonal = (valid / position)[..., None, None]
    residual = (ALPHA * valid.to(initial.dtype))[..., None, None]
    strict, mixed, coefficient = torch.zeros_like(initial), initial, valid[..., None, None]
    stack = []
    for depth in range(DEPTH):
        prefix = F.pad(mixed[:, :-1].cumsum(1), (0, 0, 0, 0, 1, 0))
        strict = diagonal * (prefix + strict)
        stack.append(strict)
        if depth < DEPTH - 1:
            coefficient = diagonal * coefficient + residual
            mixed = strict + coefficient * initial
    return torch.stack(stack, dim=3)


@dataclass(frozen=True)
class Output:
    h_ta: torch.Tensor
    logits_ta: torch.Tensor
    prob_ta: torch.Tensor
    mask: torch.Tensor
    availability: torch.Tensor
    auxiliary: dict
    factors: dict
    interactions: dict
    history: dict


@dataclass(frozen=True)
class StreamState:
    sums: torch.Tensor  # [source, depth of M (0..3), payload]
    count: int = 0
    speakers: tuple = ()


class PairMoment(nn.Module):
    def __init__(self, *, deploy=False, reference=None):
        super().__init__()
        self.deploy = deploy
        if reference is None:
            reference = DeepIntegrated003(PRODUCT)
        if type(reference) is not DeepIntegrated003 or reference.arm != PRODUCT or reference.deploy:
            raise ValueError("PM initialization requires the seed100 P construction")
        self.encoders = deepcopy(reference.encoders).cpu()
        if not deploy:
            self.auxiliary_heads = deepcopy(reference.auxiliary_heads).cpu()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(PRIVATE_SEED)

            def linear(inputs, outputs):
                return nn.Linear(inputs, outputs, device="cpu", dtype=torch.float32)

            self.stems = nn.ModuleDict({m: linear(2 * PRIVATE[m] + 2, width)
                                       for m, width in zip(BLOCKS, (64, 48, 96))})
            self.stems.update({pair: linear(4 * FACTOR + 2, 64) for pair in PAIRS})
            self.mixer = linear(336, GRID)
            self.classifier = nn.Sequential(linear(JOINT, 768), nn.ReLU(), linear(768, 512),
                                            nn.ReLU(), nn.Dropout(.4), linear(512, 6))

    def get_extra_state(self):
        return {"schema": "design006_pm_deploy_v1" if self.deploy else "design006_pm_train_v1",
                "arm": ARM, "seed": SEED, "private_seed": PRIVATE_SEED, "dtype": "float32",
                "types": list(TYPES), "payload_widths": list(PAYLOAD_WIDTHS),
                "current": CURRENT, "relations": ["same", "other"], "depth": DEPTH, "alpha": ALPHA,
                "grid": GRID, "classifier": [JOINT, 768, 512, 6], "dropout": .4,
                "labels": list(LABEL_VOCAB), "auxiliary_weights": {} if self.deploy else {"T": .1, "AV": .1}}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("PM checkpoint model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if not strict:
            raise ValueError("PM requires strict checkpoint loading")
        self.set_extra_state(state_dict.get("_extra_state"))
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def deployment(self):
        model = PairMoment(deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state)
        return model.eval()

    def _current(self, features, visible):
        encoded, factors = {}, {}
        for index, name in enumerate(BLOCKS):
            ok = visible[..., index]
            encoded[name], factor = self.encoders[name](features[name], ok)
            factors[name] = factor.masked_fill(~ok[..., None], 0.)
        products = interaction_pairs(factors, visible, additive=False)
        available = dict(zip(BLOCKS, visible.unbind(-1)))
        available.update({k: available[k[0]] & available[k[1]] for k in PAIRS})
        bits = {k: available[k][..., None].to(encoded["A"].dtype) for k in TYPES}
        private = [torch.cat((encoded[m], bits[m]), dim=-1) for m in BLOCKS]
        pair = [torch.cat((*(factors[m].masked_fill(~available[k][..., None], 0.) for m in k),
                           products[k], bits[k]), dim=-1) for k in PAIRS]
        current = torch.cat((*(encoded[m] for m in BLOCKS), *(products[k] for k in PAIRS),
                             *(bits[name] for name in TYPES)), dim=-1)
        return current, torch.cat(private + pair, dim=-1), encoded, factors, products, available

    def _read_grid(self, moments, encoded, factors, available, *, diagnose=False):
        """Use the same vectorized stems for batch and one-step reads."""
        components, supported, stats = [], [], {}
        for name, block in zip(TYPES, moments.split(PAYLOAD_WIDTHS, dim=-1)):
            mass = block[..., -1:]
            has = mass > 0
            mean = block[..., :-1] / torch.where(has, mass, 1.)
            here = available[name][..., None, None, None]
            if name in BLOCKS:
                delta = (encoded[name][..., None, None, :] - mean).masked_fill(~here, 0.)
                values = (mean, delta)
            else:
                u, w, product = mean.split(FACTOR, dim=-1)
                covariance = product - u * w
                delta = ((factors[name[0]][..., None, None, :] - u)
                         * (factors[name[1]][..., None, None, :] - w) - covariance)
                delta = delta.masked_fill(~(here & has), 0.)
                values = (u, w, covariance, delta)
            if diagnose:
                stats[name] = {"mass": mass, "mean": mean if name in BLOCKS else mean[..., :2 * FACTOR],
                               "current_delta": delta}
                if name in PAIRS:
                    stats[name]["covariance"] = covariance
            stem = self.stems[name](torch.cat((*values, mass.log1p(), here.expand_as(has)), dim=-1))
            components.append(F.gelu(stem).masked_fill(~has, 0.))
            supported.append(has)
        any_history = torch.stack(supported).any(0)
        cells = F.gelu(self.mixer(torch.cat(components, dim=-1))).masked_fill(~any_history, 0.)
        if diagnose:
            stats["cells"] = cells
            stats["supported"] = any_history
        return cells, stats

    def _classify(self, current, cells):
        joint = torch.cat((current, cells.flatten(-3)), dim=-1)
        return joint, self.classifier(joint)

    @staticmethod
    def _validate_features(features, mask):
        for name, values in features.items():
            if values.dtype != torch.float32 or values.shape != (*mask.shape, RAW[name]):
                raise TypeError(f"{name} features must be float32 {tuple(mask.shape)} + ({RAW[name]},)")
            if values.device != mask.device:
                raise ValueError("all model inputs must share one device")
        if not torch.stack([torch.where(mask[..., None], torch.isfinite(x), x == 0.).all()
                            for x in features.values()]).all():
            raise ValueError("features must be finite with exact zero padding")

    @staticmethod
    def _select(mask, availability, active):
        if active not in (None, "TAV", "A", "V", "T", "AV", "TA", "TV"):
            raise ValueError("invalid modality selector")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        if (availability.dtype != torch.bool or availability.shape != (*mask.shape, 3)
                or availability.device != mask.device):
            raise ValueError("availability must be bool [...,3] on the input device")
        selected = availability & mask[..., None]
        if active not in (None, "TAV"):
            selected = selected & mask.new_tensor([m in active for m in BLOCKS])
        return selected

    def forward(self, *, text_features, audio_features, visual_features, lengths, speaker_ids_int,
                attention_mask, active_modalities=None, availability=None, collect_mechanism=False):
        valid = valid_prefix(attention_mask)
        if lengths.device != valid.device or speaker_ids_int.device != valid.device:
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64 or lengths.shape != valid.shape[:1] or not torch.equal(lengths, valid.sum(1)):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        if speaker_ids_int.dtype != torch.int64 or speaker_ids_int.shape != valid.shape:
            raise ValueError("speaker IDs must be int64 [B,L]")
        first = speaker_ids_int == speaker_ids_int[:, :1]
        other = valid & ~first
        second = speaker_ids_int.gather(1, other.to(torch.int64).argmax(1, keepdim=True))
        invalid_speakers = (valid & (speaker_ids_int < 0)) | (other & (speaker_ids_int != second))
        if invalid_speakers.any():
            raise ValueError("valid speaker IDs must be nonnegative with at most two per dialogue")
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        self._validate_features(features, valid)
        visible = self._select(valid, availability, active_modalities)
        current, payload, encoded, factors, products, available = self._current(features, visible)
        sources = torch.stack((valid & first, other), dim=-1)
        slots = strict_scan(payload.unsqueeze(-2) * sources[..., None], valid)
        order = torch.stack((~first, first), dim=-1).long()[..., None, None]
        moments = slots.gather(2, order.expand_as(slots))
        cells, stats = self._read_grid(moments, encoded, factors, available, diagnose=collect_mechanism)
        representation, logits = self._classify(current, cells)
        logits = logits.masked_fill(~valid[..., None], 0.)
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        return Output(representation, logits, logits.softmax(-1), valid, visible, auxiliary, factors, products, stats)

    def initial_state(self):
        return StreamState(next(self.parameters()).new_zeros((2, DEPTH, PAYLOAD)))

    @torch.inference_mode()
    def step(self, state, *, text_features, audio_features, visual_features, speaker_id,
             active_modalities=None, availability=None):
        """Consume one valid utterance and return logits and the next caller-owned state."""
        if self.training:
            raise ValueError("streaming requires eval mode")
        if type(speaker_id) is not int or speaker_id < 0 or speaker_id > torch.iinfo(torch.int64).max:
            raise ValueError("stream speaker ID must be a nonnegative int64")
        device = next(self.parameters()).device
        if (not isinstance(state, StreamState) or type(state.count) is not int or state.count < 0
                or state.sums.shape != (2, DEPTH, PAYLOAD) or state.sums.device != device
                or state.sums.dtype != torch.float32 or type(state.speakers) is not tuple
                or not int(state.count > 0) <= len(state.speakers) <= min(2, state.count)
                or len(set(state.speakers)) != len(state.speakers)
                or any(type(x) is not int or not 0 <= x <= torch.iinfo(torch.int64).max for x in state.speakers)):
            raise ValueError("invalid PM stream state")
        speakers = state.speakers
        if speaker_id not in speakers:
            if len(speakers) == 2:
                raise ValueError("stream supports at most two speakers")
            speakers = (*speakers, speaker_id)
        source = speakers.index(speaker_id)
        valid = torch.ones((), dtype=torch.bool, device=device)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        self._validate_features(features, valid)
        visible = self._select(valid, availability, active_modalities)
        current, payload, encoded, factors, _, available = self._current(features, visible)
        current_slots = torch.stack((payload, torch.zeros_like(payload)))
        if source:
            current_slots = current_slots.flip(0)
        strict, coefficient = torch.zeros_like(current_slots), 1.
        diagonal = 1. / (state.count + 1)
        next_rows, moments = [current_slots], []
        for depth in range(DEPTH):
            strict = diagonal * (state.sums[:, depth] + strict)
            moments.append(strict)
            if depth < DEPTH - 1:
                coefficient = diagonal * coefficient + ALPHA
                next_rows.append(strict + coefficient * current_slots)
        grid = torch.stack(moments, dim=1)
        if source:
            grid = grid.flip(0)
        cells, _ = self._read_grid(grid, encoded, factors, available)
        _, logits = self._classify(current, cells)
        return logits, StreamState(state.sums + torch.stack(next_rows, dim=1), state.count + 1, speakers)
