"""I007 C-N, with strict TrackCore and a shared speaker-slot GRU."""

from math import log, sqrt

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import CandidateOutput
from models.multidag_cl.graph_core_variants.common import row_operator, valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder


CHANNELS = (("A", 1582, 96), ("V", 342, 64), ("T", 1024, 128))
AUXILIARY = ("auxiliary_heads.T.weight", "auxiliary_heads.T.bias",
             "auxiliary_heads.AV.weight", "auxiliary_heads.AV.bias")


def sphere(vector):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    floor = torch.full_like(norm, 1e-6)
    return vector / torch.where(norm >= floor, norm, floor)


def strict_tracks(core, x, adjacency, relations, mask, *, capture=False):
    mask = core.validate(x, adjacency, relations, mask)
    first = relations.same_speaker[:, 0] & mask
    same_group = first[:, :, None] == first[:, None, :]
    if not torch.equal(same_group & mask[:, :, None] & mask[:, None, :], relations.same_speaker):
        raise ValueError("C-N supports at most two speaker slots")
    slots = torch.stack((first, mask & ~first), dim=1)
    initial = x[:, None] * slots[..., None]
    operator = row_operator(adjacency, mask, self_terms=True)
    diagonal = operator.diagonal(dim1=-2, dim2=-1)[..., None]
    present_same = (adjacency & relations.same_speaker).any(-1)[..., None]
    present_other = (adjacency & relations.different_speaker).any(-1)[..., None]
    messages, coefficient = initial, 1.0
    history = []
    sources = []
    for readout in core.readouts:
        messages = torch.einsum("bij,bkjh->bkih", operator, messages) + core.initial_residual * initial
        coefficient = coefficient * diagonal + core.initial_residual
        slot0, slot1 = messages.unbind(1)
        same = (torch.where(first[..., None], slot0, slot1) - coefficient * x).masked_fill(~present_same, 0)
        other = torch.where(first[..., None], slot1, slot0).masked_fill(~present_other, 0)
        history.append(readout(torch.cat((same, other), dim=-1)))
        if capture:
            sources.append((same, other))
    return tuple(history), tuple(sources), slots


def prior_gru(gru, x, slots):
    """Apply one GRU to each nonempty slot and gather its strictly preceding output."""
    batch, time, width = x.shape
    slot_mask = slots.reshape(2 * batch, time)
    lengths = slot_mask.sum(dim=-1)
    active = (lengths > 0).nonzero(as_tuple=True)[0]
    order = torch.where(slot_mask, torch.arange(time, device=x.device), time).argsort(dim=-1)
    slot_inputs = x[:, None].expand(batch, 2, time, width).reshape(2 * batch, time, width)
    ordered = slot_inputs.gather(1, order[..., None].expand(-1, -1, width))
    packed = pack_padded_sequence(
        ordered.index_select(0, active), lengths.index_select(0, active).cpu(),
        batch_first=True, enforce_sorted=False,
    )
    output, _ = gru(packed)
    padded, _ = pad_packed_sequence(output, batch_first=True, total_length=time)
    states = x.new_zeros(2 * batch, time, gru.hidden_size).index_copy(0, active, padded)
    prior_index = slot_mask.cumsum(dim=-1) - 2
    previous = states.gather(1, prior_index.clamp_min(0)[..., None].expand_as(states))
    previous = previous.masked_fill(~(slot_mask & (prior_index >= 0))[..., None], 0)
    return previous.reshape(batch, 2, time, gru.hidden_size).sum(dim=1)


class Encoder(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.norm = nn.LayerNorm(width)
        self.factor = nn.Linear(width, 48, bias=False)

    def forward(self, value, visible):
        missing = ~visible[..., None]
        encoded = self.norm(self.input(value.masked_fill(missing, 0))).masked_fill(missing, 0)
        return encoded, self.factor(encoded).tanh()


class Model(nn.Module):
    def __init__(self, deploy=False):
        super().__init__()
        if type(deploy) is not bool or torch.get_default_dtype() != torch.float32:
            raise ValueError("C-N requires a bool deploy flag and FP32 construction")
        self.deploy = deploy
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.encoders = nn.ModuleDict({key: Encoder(i, w) for key, i, w in CHANNELS})
            self.interaction = nn.Linear(96, 48, bias=False)
            self.graph_core = TrackCore(336, initial_residual=.1)
            self.gru = nn.GRU(336, 96, batch_first=True)
            self.local = nn.Sequential(nn.Linear(336, 256), nn.GELU(), nn.Linear(256, 128))
            self.context = nn.Sequential(nn.Linear(1440, 256, bias=False), nn.GELU(),
                                         nn.Linear(256, 128, bias=False))
            self.dropout = nn.Dropout(.2)
            if not deploy:
                self.auxiliary_heads = nn.ModuleDict({"T": nn.Linear(48, 6), "AV": nn.Linear(96, 6)})
            self.local_prototypes = nn.Parameter(torch.empty(6, 2, 128))
            self.past_prototypes = nn.Parameter(torch.empty(6, 2, 128))
            generator = torch.Generator(device="cpu").manual_seed(1000703)
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    span = 1 / sqrt(layer.in_features)
                    nn.init.uniform_(layer.weight, -span, span, generator=generator)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                elif isinstance(layer, nn.GRU):
                    span = 1 / sqrt(96)
                    nn.init.uniform_(layer.weight_ih_l0, -span, span, generator=generator)
                    nn.init.uniform_(layer.weight_hh_l0, -span, span, generator=generator)
                    nn.init.zeros_(layer.bias_ih_l0)
                    nn.init.zeros_(layer.bias_hh_l0)
            nn.init.normal_(self.local_prototypes, std=1 / sqrt(128), generator=generator)
            nn.init.normal_(self.past_prototypes, std=1 / sqrt(128), generator=generator)

    def get_extra_state(self):
        return {
            "schema": "merc_i007_cn_deploy_v1" if self.deploy else "merc_i007_cn_train_v1",
            "arm": "C-N", "recipe": "N", "graph_width": 336, "gru": [336, 96, 2],
            "prototypes": [6, 2, 128], "dropout": .2, "initialization": 1000703, "test": "HOLD",
        }

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("C-N model identity differs")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.set_extra_state(state_dict.get("_extra_state"))
        current = self.state_dict()
        if not strict or assign or set(current) != set(state_dict):
            raise ValueError("C-N state requires strict in-place loading")
        for name, reference in current.items():
            if name != "_extra_state":
                tensor = state_dict[name]
                if (not isinstance(tensor, torch.Tensor) or tensor.dtype != reference.dtype
                        or tensor.shape != reference.shape or not torch.isfinite(tensor).all()):
                    raise ValueError(f"Invalid C-N tensor {name}")
        return super().load_state_dict(state_dict, strict=True)

    def deployment(self):
        target = Model(deploy=True).to(self.local_prototypes.device)
        state = {key: value for key, value in self.state_dict().items() if key not in AUXILIARY}
        state["_extra_state"] = target.get_extra_state()
        target.load_state_dict(state, strict=True)
        return target.eval()

    def deploy_state_dict(self):
        return self.deployment().state_dict()

    @staticmethod
    def gradient_group(name):
        parts = name.split(".")
        if parts[0] in ("encoders", "auxiliary_heads"):
            return ".".join(parts[:2])
        if parts[0] == "graph_core":
            return ".".join(parts[:3])
        return parts[0]

    def _scores(self, local, context):
        a = 7 * torch.einsum("blh,kjh->blkj", sphere(local), sphere(self.local_prototypes))
        b = 3 * torch.einsum("blh,kjh->blkj", sphere(context), sphere(self.past_prototypes))
        return a, b

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None,
                availability=None, collect_mechanism=False):
        if collect_mechanism and (self.training or torch.is_grad_enabled()):
            raise ValueError("C-N mechanism capture requires eval and no gradients")
        mask = valid_prefix(attention_mask)
        features = {"A": audio_features, "V": visual_features, "T": text_features}
        if any(x.device != mask.device for x in (*features.values(), lengths, speaker_ids_int)):
            raise ValueError("C-N inputs must share a device")
        if lengths.dtype != torch.int64 or not torch.equal(lengths, mask.sum(-1)):
            raise ValueError("C-N lengths must equal the valid prefix sizes")
        if (speaker_ids_int.dtype != torch.int64 or speaker_ids_int.shape != mask.shape
                or torch.any(speaker_ids_int[~mask] != -1) or torch.any(speaker_ids_int[mask] < 0)):
            raise ValueError("C-N speaker IDs differ from the input contract")
        if availability is None:
            availability = mask[..., None].expand(*mask.shape, 3)
        if (availability.dtype != torch.bool or availability.shape != (*mask.shape, 3)
                or availability.device != mask.device):
            raise ValueError("C-N availability must be bool [B,L,3] in A,V,T order")
        if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
            raise ValueError("Invalid active modalities")
        seen = availability & mask[..., None]
        if active_modalities is not None:
            seen = seen & mask.new_tensor([key in active_modalities for key in "AVT"])
        parts, factors = {}, {}
        for index, (key, width, _) in enumerate(CHANNELS):
            value = features[key]
            if (value.dtype != torch.float32 or value.shape != (*mask.shape, width)
                    or not torch.isfinite(value).all() or torch.count_nonzero(value[~mask])):
                raise ValueError(f"Invalid C-N {key} features")
            parts[key], factors[key] = self.encoders[key](value, seen[..., index])
        pairs = {f"T{key}": factors["T"] * factors[key] for key in ("A", "V")}
        q = self.interaction(torch.cat(tuple(pairs.values()), dim=-1)) / sqrt(2)
        x = torch.cat((*parts.values(), q), dim=-1)
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        relations = SpeakerRelationBuilder.build(speaker_ids_int, mask)
        history, sources, slots = strict_tracks(self.graph_core, x, adjacency, relations, mask,
                                                capture=collect_mechanism)
        past = prior_gru(self.gru, x, slots)
        local = self.local(x).masked_fill(~mask[..., None], 0)
        context = self.context(torch.cat((*history, past), dim=-1))
        context = context.masked_fill(~adjacency.any(-1)[..., None], 0)
        representation = torch.cat((local, context), dim=-1)
        a, b = self._scores(*self.dropout(representation).chunk(2, dim=-1))
        logits = (torch.logsumexp(a + b, dim=-1) - log(2)).masked_fill(~mask[..., None], 0)
        auxiliaries = {}
        if not self.deploy and (self.training or collect_mechanism):
            av = torch.cat((factors["A"], factors["V"]), dim=-1)
            auxiliaries = {"T": self.auxiliary_heads["T"](factors["T"]) * mask[..., None],
                           "AV": self.auxiliary_heads["AV"](av) * mask[..., None]}
        details = {}
        if collect_mechanism:
            details = {"local": local, "context": context, "past": past, "a": a, "b": b}
            for depth, (same, other) in enumerate(sources, 1):
                details[f"S{depth}"], details[f"O{depth}"] = same, other
        return CandidateOutput(representation, logits, logits.softmax(-1), mask,
                               (x, *history), parts, adjacency, seen, auxiliaries, factors, pairs, details)

    @torch.no_grad()
    def views(self, output):
        values = output.readout_components
        if self.training or "S1" not in values:
            raise ValueError("C-N requires evaluation with captured TrackCore sources")
        local, context, past, a, b = (values[k] for k in ("local", "context", "past", "a", "b"))
        local_logits = a.logsumexp(dim=-1) - log(2)
        result = {"z00": local_logits, "z11": output.logits_ta, "memory00": local_logits,
                  "memory11": output.logits_ta, "a": a, "b": b, "rho": (a + b).softmax(-1),
                  "local_norm": local.norm(dim=-1), "context_norm": context.norm(dim=-1),
                  "z_ind": local_logits + b.logsumexp(dim=-1) - log(2)}

        def replay(stages, gru):
            vector = self.context(torch.cat((*stages, gru), dim=-1))
            _, context_score = self._scores(local, vector)
            return (a + context_score).logsumexp(dim=-1) - log(2)

        for same, other in ((0, 1), (1, 0), (1, 1)):
            stages = [readout(torch.cat((same * values[f"S{depth}"], other * values[f"O{depth}"]), -1))
                      for depth, readout in enumerate(self.graph_core.readouts, 1)]
            logits = replay(stages, same * past)
            if same and other:
                torch.testing.assert_close(logits[output.mask], output.logits_ta[output.mask], atol=1e-5, rtol=1e-5)
                if not torch.equal(logits[output.mask].argmax(-1), output.logits_ta[output.mask].argmax(-1)):
                    raise ValueError("C-N reconstruction changed a decision")
            else:
                result[f"z{same}{other}"] = logits
        states = output.layer_states[1:]
        result["memory10"] = replay(states, torch.zeros_like(past))
        result["memory01"] = replay(tuple(torch.zeros_like(x) for x in states), past)
        return result

    @torch.no_grad()
    def prototype_evidence(self):
        result = {}
        for name, vectors in (("local", self.local_prototypes), ("past", self.past_prototypes)):
            norm = vectors.norm(dim=-1)
            valid = torch.all(norm > 0, dim=-1)
            direction = F.normalize(vectors, dim=-1, eps=torch.finfo(vectors.dtype).tiny)
            degrees = torch.rad2deg((direction[:, 0] * direction[:, 1]).sum(-1).clamp(-1, 1).acos())
            result[name] = {"norms": norm.cpu().tolist(),
                            "angles_degrees": [float(angle) if ok else None for angle, ok in zip(degrees, valid)]}
        return result
