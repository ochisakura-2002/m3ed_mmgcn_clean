"""P-Track with a depth-two, current-conditioned strict history read."""

from dataclasses import dataclass

import torch
from torch import nn

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, FACTOR, PRODUCT, RAW, SEEDS, SQRT2, CandidateOutput, DeepIntegrated003, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix


DIRECTIONS = ("TA", "TV", "AT", "VT")
ARM = "CIE"
PRIVATE_SEED = SEEDS["shared"] * 100000 + 501


def exclusive_scan(values, dim):
    first = torch.zeros_like(values.narrow(dim, 0, 1))
    return torch.cat((first, values.narrow(dim, 0, values.size(dim) - 1).cumsum(dim)), dim=dim)


def strict_history(initial, mask):
    """Return S2 for masked [B,2,L,...] values on strict-all Track."""
    width = (1,) * (initial.ndim - 3)
    valid = mask[:, None, :].reshape(mask.size(0), 1, mask.size(1), *width)
    positions = torch.arange(1, mask.size(1) + 1, device=mask.device, dtype=initial.dtype)
    diagonal = (positions.reciprocal() * mask).reshape_as(valid)
    s1 = diagonal * exclusive_scan(initial, dim=2)
    m1 = s1 + (diagonal + .1 * valid) * initial
    return diagonal * (exclusive_scan(m1, dim=2) + s1)


def relations_order(slots, first):
    select = first.reshape(*first.shape, *((1,) * (slots.ndim - 3)))
    slot0, slot1 = slots.unbind(dim=1)
    return torch.stack((torch.where(select, slot0, slot1), torch.where(select, slot1, slot0)), dim=2)


class HistoryEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.ModuleDict({m: nn.Linear(FACTOR, 4) for m in BLOCKS})
        self.queries = nn.ModuleDict({pair: nn.Linear(FACTOR, 4) for pair in DIRECTIONS})
        self.combine = nn.Linear(4 * FACTOR, FACTOR, bias=False)

    @staticmethod
    def kernel_features(projection, factor):
        return torch.cat((torch.ones_like(factor[..., :1]), projection(factor).sigmoid()), dim=-1)

    def forward(self, factors, availability, mask, first, *, diagnose=False):
        values = torch.stack(tuple(factors[m] for m in BLOCKS), dim=2)
        values = torch.cat((values, torch.ones_like(values[..., :1])), dim=-1)
        keys = torch.stack(tuple(self.kernel_features(self.keys[m], factors[m]) for m in BLOCKS), dim=2)
        payload = (keys.unsqueeze(-1) * values.unsqueeze(-2)).masked_fill(
            ~availability[..., None, None], 0.)
        affiliation = torch.stack((first, mask & ~first), dim=1)
        slots = payload.flatten(start_dim=2)[:, None] * affiliation[..., None]
        moments = relations_order(strict_history(slots, mask), first).unflatten(-1, (3, 5, 65))
        products, diagnostics = [], {}
        if diagnose:
            counts = relations_order(exclusive_scan(affiliation[..., None] & availability[:, None], dim=2), first)
        for direction in DIRECTIONS:
            current, source = direction
            source_index = BLOCKS.index(source)
            f = self.kernel_features(self.queries[direction], factors[current])
            moment = moments[:, :, :, source_index]
            read = torch.einsum("bli,blriv->blrv", f, moment)
            numerator, mass = read[..., :-1], read[..., -1:]
            present = mass > 0
            mean = numerator / torch.where(present, mass, 1.)
            current_ok = availability[..., BLOCKS.index(current), None, None]
            product = (factors[current].unsqueeze(2) * mean).masked_fill(~(present & current_ok), 0.)
            products.append(product)
            if diagnose:
                with torch.no_grad():
                    base, base_mass = moment[..., 0, :-1], moment[..., 0, -1:]
                    base_mean = base / torch.where(base_mass > 0, base_mass, 1.)
                    multiplier = mass / torch.where(base_mass > 0, base_mass, 1.)
                    for idx, relation in enumerate(("same", "other")):
                        count = counts[:, :, idx, source_index]
                        available = current_ok[..., 0, 0]
                        multi = (count >= 2) & available
                        key = f"{relation}_{direction}"
                        diagnostics[key] = {
                            "zero": int(((count == 0) & available).sum()),
                            "one": int(((count == 1) & available).sum()),
                            "multi": int(multi.sum()),
                            "kernel_multiplier": multiplier[:, :, idx, 0][multi],
                            "mean_delta_rms": (mean[:, :, idx] - base_mean[:, :, idx]).square().mean(-1).sqrt()[multi],
                        }
        evidence = self.combine(torch.cat(products, dim=-1)).flatten(start_dim=2) / 2
        return evidence, diagnostics


@dataclass(frozen=True)
class CIEOutput(CandidateOutput):
    history_evidence: torch.Tensor
    history_diagnostics: dict


class CIEModel(DeepIntegrated003):
    def __init__(self, *, deploy=False):
        super().__init__(PRODUCT, deploy=deploy)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(PRIVATE_SEED)
            self.cie = HistoryEvidence().float()
            self.history_to_classifier = nn.Linear(128, 300, bias=False).float()
            nn.init.zeros_(self.history_to_classifier.weight)

    def get_extra_state(self):
        return {**super().get_extra_state(), "arm": ARM,
                "schema": "design005_cie_deploy_v1" if self.deploy else "design005_cie_train_v1",
                "history": {"depth": 2, "alpha": .1, "slots": 5, "directions": list(DIRECTIONS),
                            "relations": ["same", "other"], "width": 128}}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("DESIGN_005 CIE checkpoint model identity mismatch")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if not strict:
            raise ValueError("DESIGN_005 CIE requires strict checkpoint loading")
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def deployment(self):
        model = CIEModel(deploy=True).to(next(self.parameters()).device)
        state = {key: value for key, value in self.state_dict().items()
                 if not key.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        features = dict(zip(BLOCKS, (audio_features, visual_features, text_features)))
        if {x.device for x in (*features.values(), lengths, speaker_ids_int, mask)} != {mask.device}:
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64 or lengths.shape != mask.shape[:1] or not torch.equal(lengths, mask.sum(1)):
            raise ValueError("lengths must be int64 [B] and match the valid mask")
        if speaker_ids_int.dtype != torch.int64 or speaker_ids_int.shape != mask.shape:
            raise ValueError("speaker IDs must be int64 [B,L]")
        for name, values in features.items():
            if values.dtype != torch.float32 or values.shape != (*mask.shape, RAW[name]):
                raise TypeError(f"{name} features must be float32 [B,L,{RAW[name]}]")
            if not torch.isfinite(values).all() or torch.count_nonzero(values[~mask]):
                raise ValueError(f"{name} features must be finite with exact zero padding")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        elif (availability.shape != (*mask.shape, 3) or availability.dtype != torch.bool
              or availability.device != mask.device):
            raise ValueError("expected bool availability [B,L,3] on the input device")
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("invalid modality selector")
        availability = availability & mask[..., None]
        if active_modalities is not None:
            availability = availability & mask.new_tensor([m in active_modalities for m in BLOCKS])

        encoded, factors = {}, {}
        for i, name in enumerate(BLOCKS):
            encoded[name], factors[name] = self.encoders[name](features[name], availability[..., i])
        interactions = interaction_pairs(factors, availability, additive=False)
        q = self.interaction(torch.cat(tuple(interactions.values()), dim=-1)) / SQRT2
        interactions["q"] = q
        h0 = torch.cat((*encoded.values(), q), dim=-1)
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        states = (h0, *self.graph_core(h0, adjacency, relations, attention_mask))
        representation = torch.cat(states, dim=-1)

        first = relations.same_speaker[:, 0, :] & mask
        evidence, diagnostics = self.cie(factors, availability, mask, first, diagnose=collect_mechanism)
        original = self.classifier[0](representation)
        increment = self.history_to_classifier(evidence)
        logits = original + increment
        for index in range(1, len(self.classifier)):
            logits = self.classifier[index](logits)
        logits = logits * mask[..., None]
        components = {"H": representation, "b": evidence, "original_first": original, "history_first": increment}
        return CIEOutput(representation, logits, logits.softmax(-1), mask, states, encoded, adjacency,
                         availability, auxiliary, factors, interactions, components, evidence, diagnostics)


def build_model(*, enabled, deploy=False):
    if type(enabled) is not bool:
        raise TypeError("CIE enabled must be a boolean")
    return CIEModel(deploy=deploy) if enabled else DeepIntegrated003(PRODUCT, deploy=deploy)
