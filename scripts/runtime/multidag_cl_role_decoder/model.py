"""Causal role-specific logit corrections on the unscaled square-root history model."""

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import BLOCKS, FACTOR, PRIVATE, RAW, CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_context_fusion import model as fusion
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS, _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility


CONTROLS = fusion.CONTROLS
DECODERS = ("static", "inertia", "relational", "full")
STRUCTURES = ("overlap", *DECODERS)
MODES = (*CONTROLS, *STRUCTURES)
_WIDTHS = (*(PRIVATE[m] for m in BLOCKS), FACTOR)


def _latest(speakers, mask):
    """One strict predecessor per role, ordered as self and other. Empty rows stay zero."""
    past = (mask[:, :, None] & mask[:, None, :]).tril(diagonal=-1)
    same = speakers[:, :, None] == speakers[:, None, :]
    eligible = torch.stack((past & same, past & ~same), dim=2)
    positions = torch.arange(mask.size(1), device=mask.device)
    last = torch.where(eligible, positions, -1).amax(dim=-1, keepdim=True)
    return positions == last  # [B,T,2,T]


class RoleDecoder(nn.Module):
    """Bilinear transition of uncorrected class beliefs, conditioned on local similarity."""

    def __init__(self, mode, classes):
        super().__init__()
        if mode not in DECODERS:
            raise ValueError("unknown role decoder mode")
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(2, 5, classes, classes, dtype=torch.float32, device="cpu"))

    def forward(self, current, clean_logits, speakers, mask):
        batch, time = mask.shape
        selected = _latest(speakers, mask)
        if self.mode == "inertia":
            selected = selected & mask.new_tensor([True, False])[None, None, :, None]
        # Select by matrix multiplication so repeated references to an earlier
        # sentence have a deterministic backward path through the cosine terms.
        lookup = selected.flatten(1, 2).to(current.dtype)
        q = clean_logits.detach().softmax(-1)
        # Center before lookup: the all-zero row must give zero, not -1/K.
        history = torch.bmm(lookup, q - 1.0 / q.size(-1)).reshape(batch, time, 2, -1)
        constant = torch.ones_like(history[..., :1])
        if self.mode == "static":
            features = F.pad(constant, (0, 4))
        else:
            blocks = current.split(_WIDTHS, dim=-1)
            units = torch.cat([F.normalize(x, dim=-1) for x in blocks], dim=-1)
            previous = torch.bmm(lookup, units).reshape(batch, time, 2, -1)
            products = (units.unsqueeze(2) * previous).split(_WIDTHS, dim=-1)
            features = torch.cat([constant, *(x.sum(-1, keepdim=True) for x in products)], dim=-1)
        evidence = features.unsqueeze(-1) * history.unsqueeze(-2)
        return torch.einsum("btrai,raik->btrk", evidence, self.weight)


def _decoder(mode, classifier):
    if mode == "overlap":
        return None
    return RoleDecoder(mode, classifier[5].out_features)


def _predict(model, states, speakers, mask):
    representation = torch.cat(states, dim=-1)
    details = {"current": states[0]}
    if model.decoder is None:
        logits = model.classifier(representation) * mask[..., None]
    else:
        classifier = model.classifier
        hidden = classifier[:4](representation)
        base = classifier[5](classifier[4](hidden)) * mask[..., None]
        with torch.no_grad():
            clean = classifier[5](hidden)
        terms = model.decoder(states[0], clean, speakers, mask)
        correction = (4.0 * terms.sum(dim=2)).tanh()
        logits = (base + correction) * mask[..., None]
        details.update(base_logits=base, correction=correction, role_terms=terms)
    return representation, logits, details


class _Candidate(source.Candidate):
    def __init__(self, seed, mode, deploy=False):
        super().__init__(seed, "mass", deploy=deploy)
        self.mode = mode
        self.decoder = _decoder(mode, self.classifier)

    def get_extra_state(self):
        return {**super().get_extra_state(), "role_decoder_schema": "strict_latest_v1"}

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
        node, parts, factors, products = fusion._encode(self, features, RAW, visible, mask)
        graph_args = adjacency, relations, mask
        states = (node, *self.graph_core(node, *graph_args))
        representation, logits, details = _predict(self, states, speaker_ids_int, mask)
        details.update(products, q=node[..., -FACTOR:])
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        components = self._track_components(node, *graph_args) if collect_mechanism else {}
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, parts, adjacency,
                               visible, auxiliary, factors, details, components)


class _MeldModel(source.MeldModel):
    def __init__(self, mode, seed, *, deploy=False):
        super().__init__("mass", seed=seed)
        self._mode = mode
        self.deploy = deploy
        if deploy:
            del self.auxiliary_heads
        self.decoder = _decoder(mode, self.classifier)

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
        features = {"A": audio, "V": visual, "T": text}
        visible = torch.stack((audio.ne(0).any(-1), visual.ne(0).any(-1), mask), dim=-1) & mask[..., None]
        node, _, factors, _ = fusion._encode(self, features, DIMS, visible, mask)
        states = (node, *self.graph_core(node, speakers, mask))
        _, logits, details = _predict(self, states, speakers, mask)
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
        return fusion.candidate(seed, mode, deploy=deploy)
    return _Candidate(seed, mode, deploy=deploy)


def meld_model(mode, seed=2026):
    if mode in CONTROLS:
        return fusion.meld_model(mode, seed)
    return _MeldModel(mode, seed)


@torch.no_grad()
def _probe_dataset(seed, device, *, meld):
    if meld:
        data = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(seed, device)))
        changed = {k: v.clone() for k, v in data.items()}
        changed["text"][0, 4:].neg_()
        changed["speakers"][0, 4:] = 3
        mask, prefix = data["mask"], 4
    else:
        data = _synthetic_inputs(seed, device)
        changed = {k: v.clone() for k, v in data.items()}
        changed["audio_features"][0, 3:].neg_()
        changed["speaker_ids_int"][0, 3:] = 4
        mask, prefix = data["attention_mask"], 3

    def make(mode):
        model = meld_model(mode, seed) if meld else candidate(seed, mode)
        return model.to(device).eval()

    def logits(model, inputs):
        output = model(**inputs)
        return output["logits"] if meld else output.logits_ta

    base = make("prototype")
    expected = logits(base, data)
    shared = dict(base.named_parameters())
    training, deployment = {}, {}
    for mode in MODES:
        model = make(mode)
        actual = dict(model.named_parameters())
        extras = ["decoder.weight"] if mode in DECODERS else []
        if list(actual) != [*shared, *extras] or any(not torch.equal(v, actual[k]) for k, v in shared.items()):
            raise ValueError("unpaired role decoder backbone")
        if mode in STRUCTURES:
            source._exact(logits(model, data), expected)
        if mode in DECODERS:
            weight = model.decoder.weight
            k = expected.size(-1)
            if weight.shape != (2, 5, k, k) or weight.count_nonzero() or not weight.requires_grad:
                raise ValueError("invalid initial transition weights")
            weight.copy_(0.25 * torch.eye(k, device=device, dtype=weight.dtype))
        actual_logits = logits(model, data)
        if mode in DECODERS and torch.equal(actual_logits, expected):
            raise ValueError("nonzero transitions had no effect")
        fusion._check_logits(actual_logits, logits(model, changed), mask, prefix)
        training[mode] = fusion._count(model)
        if meld and mode in CONTROLS:
            deployment[mode] = model.deployment_parameter_count()
        else:
            deployed = model.deployment()
            source._exact(logits(deployed, data), actual_logits)
            if hasattr(deployed, "auxiliary_heads"):
                raise ValueError("unexpected auxiliary heads at deployment")
            deployment[mode] = fusion._count(deployed)
    return dict(modes=list(MODES), training_parameters=training, deployment_parameters=deployment)


def probe(seed, device):
    """Check pairing, initial equivalence, active causal corrections and deployment."""
    return dict(seed=seed, status="PASS", synthetic_only=True,
                iemocap=_probe_dataset(seed, device, meld=False), meld=_probe_dataset(seed, device, meld=True))
