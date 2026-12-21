"""Current-utterance context fusion on the frozen square-root history graph.

Only the original local nodes are propagated. The corrected interaction enters
the receiver's readouts, never another receiver's history or the prototype loss.
"""

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, FACTOR, RAW, SQRT2, CandidateOutput, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS, WIDTH, _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility


CONTROLS = {"speaker": "speaker", "prototype": "mass"}
STRUCTURES = ("local", "single", "full", "stable")
MODES = (*CONTROLS, *STRUCTURES)


def _cosines(values):
    unit = F.normalize(values, dim=-1)
    return torch.bmm(unit, unit.transpose(1, 2))


def _evidence(product, text, other, visible, relations, text_similarity):
    """[B,T,194] with current product, two directed contrasts and two presence bits."""
    if text_similarity is None:
        # Matched-parameter local ablation. No query or retrieved value is used.
        return F.pad(product, (0, 2 * FACTOR + 2))
    score = (text_similarity + _cosines(other)) * 0.5
    eligible = (visible[:, :, None] & visible[:, None, :]).tril(diagonal=-1)
    sources = torch.cat((text, other), dim=-1)
    differences, present = [], []
    for relation in (relations.same_speaker, relations.different_speaker):
        allowed = eligible & relation
        # An all-masked row must have finite derivatives and exactly zero mass.
        scores = score.masked_fill(~allowed, torch.finfo(score.dtype).min)
        weights = scores.softmax(-1).masked_fill(~allowed, 0.0)
        past_text, past_other = torch.bmm(weights, sources).chunk(2, dim=-1)
        differences.append(past_text * other - text * past_other)
        present.append(allowed.any(-1, keepdim=True).to(product.dtype))
    return torch.cat((product, *differences, *present), dim=-1)


def _gate(inputs, width, outputs):
    gate = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, outputs))
    nn.init.zeros_(gate[-1].weight)
    nn.init.zeros_(gate[-1].bias)
    return gate


class ContextFusion(nn.Module):
    """One residual gate shared by TA and TV, and an optional per-sentence mixture."""

    def __init__(self, seed, mode):
        super().__init__()
        if mode not in STRUCTURES:
            raise ValueError("unknown context fusion mode")
        self.retrieve = mode != "local"
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            rng = torch.random.default_generator
            rng.manual_seed(seed * 100000 + 1101)
            self.gate = _gate(3 * FACTOR + 2, 32, 3 * FACTOR)
            self.expert = None
            if mode != "single":
                rng.manual_seed(seed * 100000 + 1102)
                self.expert = _gate(600, 16, 1)
        self.float()

    def forward(self, products, factors, visible, relations):
        text = factors["T"]
        similarity = _cosines(text) if self.retrieve else None
        corrected = {}
        for i, m in enumerate(("A", "V")):
            pair = "T" + m
            available = visible[..., 2] & visible[..., i]
            x = _evidence(products[pair], text, factors[m], available, relations, similarity)
            p, own, other = x[..., :-2].chunk(3, dim=-1)
            g0, gs, go = (0.5 * self.gate(x).tanh()).chunk(3, dim=-1)
            value = p + g0 * p + gs * own + go * other
            corrected[pair] = value.masked_fill(~available[..., None], 0.0)
        return corrected

    def classify(self, classifier, h0, representation, mask, *, local_logits):
        # Both experts use exactly the original two hidden layers and class map.
        trunk = classifier[:4]
        hidden = trunk(representation)
        valid = mask[..., None]
        details = {"current": h0}
        if self.expert is not None:
            local = trunk(F.pad(h0, (0, representation.size(-1) - h0.size(-1))))
            weight = self.expert(torch.cat((local, hidden), dim=-1)).sigmoid()
            hidden = weight * local + (1.0 - weight) * hidden
            if local_logits:
                details["local_logits"] = classifier[5](local) * valid
        details["hidden"] = hidden * valid
        logits = classifier[5](classifier[4](details["hidden"])) * valid
        return logits, details


def _encode(model, features, dims, visible, mask):
    parts, factors = {}, {}
    for index, m in enumerate(BLOCKS):
        x = features[m]
        if x.dtype != torch.float32 or x.shape != (*mask.shape, dims[m]):
            raise TypeError(f"{m} features must be float32 [B,T,{dims[m]}]")
        if not torch.isfinite(x).all() or torch.count_nonzero(x[~mask]):
            raise ValueError(f"{m} features must be finite with exact zero padding")
        parts[m], factors[m] = model.encoders[m](x, visible[..., index])
    products = interaction_pairs(factors, visible, additive=False)
    q = model.interaction(torch.cat((products["TA"], products["TV"]), dim=-1)) / SQRT2
    h0 = torch.cat((*parts.values(), q), dim=-1)
    return h0, parts, factors, products


def _corrections(graph, delta_q, mask):
    """Project only own-track interaction columns of the bias-free readouts.

    For a full strict prefix plus self, diag(K)[t] = 1/(t+1). Since K is
    triangular, the contribution of the receiver obeys d_l = diag(K)d_{l-1}+r.
    Strict-mass reallocation excludes that contribution at every depth.
    """
    valid = mask[..., None].to(delta_q.dtype)
    diagonal = valid / torch.arange(1, mask.size(1) + 1, device=mask.device)[None, :, None]
    d = valid
    for readout in graph.readouts:
        if readout.bias is not None:
            raise ValueError("context correction requires bias-free track readouts")
        d = diagonal * d + graph.initial_residual * valid
        yield F.linear(d * delta_q, readout.weight[:, WIDTH - FACTOR:WIDTH])


def _readout(model, h0, layers, factors, products, visible, relations, mask, *, components=None):
    updated = model.context(products, factors, visible, relations)
    q = model.interaction(torch.cat((updated["TA"], updated["TV"]), dim=-1)) / SQRT2
    updated["q"] = q
    current = torch.cat((h0[..., :-FACTOR], q), dim=-1)
    states = [current]
    corrections = _corrections(model.graph_core, q - h0[..., -FACTOR:], mask)
    for depth, (layer, delta) in enumerate(zip(layers, corrections), 1):
        states.append(layer + delta)
        if components is not None:
            key = f"track_q_depth_{depth}"
            components[key] = components[key] + delta.detach()
    return tuple(states), updated


class _Candidate(source.Candidate):
    def __init__(self, seed, mode, deploy=False):
        super().__init__(seed, "mass", deploy=deploy)
        self.mode = mode
        self.context = ContextFusion(seed, mode)

    def get_extra_state(self):
        return {**super().get_extra_state(), "context_fusion_schema": "receiver_only_v1"}

    def deployment(self):
        deployed = _Candidate(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        mask = valid_prefix(attention_mask)
        features = {"A": audio_features, "V": visual_features, "T": text_features}
        if any(v.device != mask.device for v in (*features.values(), lengths, speaker_ids_int)):
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64:
            raise ValueError("lengths must be int64 [B]")
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, mask)
        visible = _visibility(mask, availability, active_modalities)
        h0, parts, factors, products = _encode(self, features, RAW, visible, mask)
        layers = self.graph_core(h0, adjacency, relations, mask)
        components = self._track_components(h0, adjacency, relations, mask) if collect_mechanism else None
        states, interactions = _readout(self, h0, layers, factors, products, visible, relations, mask,
                                        components=components)
        representation = torch.cat(states, dim=-1)
        logits, details = self.context.classify(self.classifier, h0, representation, mask, local_logits=True)
        interactions.update(details)
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, parts, adjacency,
                               visible, auxiliary, factors, interactions, components or {})


class _MeldModel(source.MeldModel):
    def __init__(self, mode, seed, *, deploy=False):
        super().__init__("mass", seed=seed)
        self._mode = mode
        self.deploy = deploy
        if deploy:
            del self.auxiliary_heads
        self.context = ContextFusion(seed, mode)

    def deployment(self):
        deployed = _MeldModel(self.mode, self.seed, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    def forward(self, text, audio, visual, speakers, mask, *, return_current=False):
        if mask.dtype != torch.bool or speakers.dtype != torch.int64 or speakers.shape != mask.shape:
            raise TypeError("expected bool mask and int64 speaker IDs of shape [B,T]")
        if any(v.device != mask.device for v in (text, audio, visual, speakers)):
            raise ValueError("all MELD inputs must share a device")
        mask = valid_prefix(mask)
        if torch.any(torch.where(mask, (speakers < 0) | (speakers > 8), speakers != -1)):
            raise ValueError("speaker IDs must be 0..8 on valid utterances and -1 on padding")
        relations = SpeakerRelationBuilder.build(speakers, mask)
        features = {"A": audio, "V": visual, "T": text}
        visible = torch.stack((audio.ne(0).any(-1), visual.ne(0).any(-1), mask), dim=-1) & mask[..., None]
        h0, _, factors, products = _encode(self, features, DIMS, visible, mask)
        layers = self.graph_core(h0, speakers, mask)
        states, _ = _readout(self, h0, layers, factors, products, visible, relations, mask)
        logits, details = self.context.classify(self.classifier, h0, torch.cat(states, dim=-1), mask,
                                                local_logits=return_current)
        result = {"logits": logits}
        if not self.deploy:
            av = torch.cat((factors["A"], factors["V"]), dim=-1)
            result["text_logits"] = self.auxiliary_heads["T"](factors["T"]) * mask[..., None]
            result["av_logits"] = self.auxiliary_heads["AV"](av) * mask[..., None]
        if return_current:
            result.update(details)
        return result


def candidate(seed, mode, deploy=False):
    if mode in CONTROLS:
        return source.Candidate(seed, CONTROLS[mode], deploy=deploy)
    return _Candidate(seed, mode, deploy=deploy)


def meld_model(mode, seed=2026):
    if mode in CONTROLS:
        return source.MeldModel(CONTROLS[mode], seed=seed)
    return _MeldModel(mode, seed)


def _paired(base, trial):
    original = dict(base.named_parameters())
    current = dict(trial.named_parameters())
    appended = [k for k in current if k.startswith("context.")]
    if list(current) != [*original, *appended] or any(
            not torch.equal(t, current[k]) for k, t in original.items()):
        raise ValueError("unpaired context fusion initialization")


def _count(model):
    return sum(p.numel() for p in model.parameters())


def _check_logits(logits, altered, mask, prefix):
    if not torch.isfinite(logits).all() or torch.count_nonzero(logits[~mask]):
        raise ValueError("nonfinite or nonzero padded logits")
    torch.testing.assert_close(logits[:, :prefix], altered[:, :prefix], rtol=0, atol=0)
    torch.testing.assert_close(logits[1:], altered[1:], rtol=0, atol=0)


def _activate_gate(trial):
    # Probe nonzero history dependence even before fitting the zero-initialized gate.
    if hasattr(trial, "context"):
        b = trial.context.gate[-1].bias
        b.copy_(b.new_tensor([0.1, 0.2, -0.3]).repeat_interleave(FACTOR))


@torch.no_grad()
def probe(seed, device):
    """Audit paired backbones, suffix isolation and auxiliary-free inference on synthetic data."""
    device = torch.device(device)
    data = _synthetic_inputs(seed, device)
    changed = {k: v.clone() for k, v in data.items()}
    changed["speaker_ids_int"][0, 3:] = 4
    changed["audio_features"][0, 3:].neg_()
    base = candidate(seed, "prototype").to(device).eval()
    training, deployment = {}, {}
    for mode in MODES:
        model = candidate(seed, mode).to(device).eval()
        _paired(base, model)
        _activate_gate(model)
        out = model(**data)
        _check_logits(out.logits_ta, model(**changed).logits_ta, out.mask, 3)
        deployed = model.deployment()
        torch.testing.assert_close(out.logits_ta, deployed(**data).logits_ta, rtol=0, atol=0)
        if hasattr(deployed, "auxiliary_heads"):
            raise ValueError("unexpected IEMOCAP training heads at deployment")
        training[mode], deployment[mode] = _count(model), _count(deployed)
    iemocap = dict(modes=list(MODES), training_parameters=training, deployment_parameters=deployment)

    inputs = _synthetic(seed, device)
    altered = [t.clone() for t in inputs]
    altered[0][0, 4:].neg_()
    altered[3][0, 4:] = 3
    base = meld_model("prototype", seed).to(device).eval()
    training, deployment = {}, {}
    for mode in MODES:
        model = meld_model(mode, seed).to(device).eval()
        _paired(base, model)
        _activate_gate(model)
        logits = model(*inputs)["logits"]
        _check_logits(logits, model(*altered)["logits"], inputs[-1], 4)
        training[mode], deployment[mode] = _count(model), model.deployment_parameter_count()
        if mode in STRUCTURES:
            deployed = model.deployment()
            torch.testing.assert_close(logits, deployed(*inputs)["logits"], rtol=0, atol=0)
            if hasattr(deployed, "auxiliary_heads") or _count(deployed) != deployment[mode]:
                raise ValueError("unexpected MELD deployment parameters")
    meld = dict(modes=list(MODES), training_parameters=training, deployment_parameters=deployment)
    return dict(seed=seed, status="PASS", synthetic_only=True, iemocap=iemocap, meld=meld)
