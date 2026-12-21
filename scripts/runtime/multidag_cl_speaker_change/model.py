"""Speaker-relative multimodal changes in an attributed causal graph."""

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import BLOCKS, FACTOR, RAW, CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_context_fusion import model as fusion
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS, _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility
from scripts.runtime.multidag_cl_role_decoder.model import RoleDecoder, _latest, _predict
from .spec import ARMS, AVERAGES, CHANGES, DECODERS, PLAN

CONTROLS = fusion.CONTROLS
MODES = tuple(ARMS)
STRUCTURES = MODES[2:]


class SpeakerChange(nn.Module):
    """Write signed changes and current-text-conditioned changes to the interaction block."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(FACTOR, 5 * FACTOR, dtype=torch.float32, device="cpu"))

    def forward(self, factors, speakers, visible, mask):
        lookup = _latest(speakers, mask)[:, :, 0].to(factors["T"].dtype)
        # Use the same past utterance for all differences. A missing source at
        # either endpoint must not become a spurious jump from or to zero.
        both = visible & torch.bmm(lookup, visible.to(lookup.dtype)).bool()
        delta = {}
        for index, name in enumerate(BLOCKS):
            x = factors[name]
            delta[name] = (x - torch.bmm(lookup, x)) * both[..., index:index + 1]
        text = factors["T"] * visible[..., 2:]
        features = torch.cat((delta["T"], delta["A"], delta["V"],
                              text * delta["A"], text * delta["V"]), -1)
        return torch.tanh(F.linear(features, self.weight))


class _Averaged:
    """The optimizer always owns the online parameters. Evaluation can read a second state."""

    def _setup(self):
        if self.mode not in STRUCTURES:
            raise ValueError("unexpected speaker change mode")
        k = self.classifier[5].out_features
        self.decoder = RoleDecoder("inertia", k) if self.mode in DECODERS else None
        self.change = SpeakerChange() if self.mode in CHANGES else None
        self.averaging = self.mode in AVERAGES and not self.deploy
        if self.averaging:
            self.register_buffer("average_steps", torch.zeros(1, dtype=torch.long, device="cpu"))
            for i, param in enumerate(self.parameters()):
                self.register_buffer(f"average_{i}", param.detach().clone())

    def _weights(self):
        return {name: getattr(self, f"average_{i}") for i, (name, _) in enumerate(self.named_parameters())}

    @torch.no_grad()
    def update_average(self, index, steps):
        if not self.averaging:
            return
        if self.average_steps.item() != index or steps < 1:
            raise ValueError("averaging schedule changed")
        alpha = 0.5 ** (1 / (steps * PLAN["moving_average"]["half_life_epochs"]))
        for p, target in zip(self.parameters(), self._weights().values()):
            if index == 0:
                target.copy_(p)
            else:
                target.mul_(alpha).add_(p, alpha=1 - alpha)
        self.average_steps.add_(1)

    def forward(self, *args, _online=False, **kwargs):
        if self.averaging and not self.training and not _online and self.average_steps.item():
            # Parameter substitution is scoped to this call. No writes to online
            # tensors, and no history state shared between conversations.
            return torch.func.functional_call(self, self._weights(), args, dict(kwargs, _online=True))
        return self.online(*args, **kwargs)

    def _export(self):
        state = {k: v for k, v in self.state_dict().items()
                 if not k.startswith(("auxiliary_heads.", "average_"))}
        if self.averaging and self.average_steps.item():
            state.update({k: v for k, v in self._weights().items() if not k.startswith("auxiliary_heads.")})
        return state

    def _source(self, node, factors, speakers, visible, mask):
        if self.change is None:
            return node
        shift = self.change(factors, speakers, visible, mask)
        return torch.cat((node[..., :-FACTOR], node[..., -FACTOR:] + shift), -1)


class _Candidate(_Averaged, source.Candidate):
    def __init__(self, seed, mode, deploy=False):
        super().__init__(seed, "mass", deploy=deploy)
        self.mode = mode
        self._setup()

    def get_extra_state(self):
        return {**super().get_extra_state(), "speaker_change_schema": "same_delta_v1"}

    def deployment(self):
        deployed = _Candidate(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = self._export()
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    def online(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False, without_change=False):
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
        if not without_change:
            node = self._source(node, factors, speaker_ids_int, visible, mask)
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


class _MeldModel(_Averaged, source.MeldModel):
    def __init__(self, mode, seed, *, deploy=False):
        super().__init__("mass", seed=seed)
        self._mode = mode
        self.deploy = deploy
        if deploy:
            del self.auxiliary_heads
        self._setup()

    def deployment(self):
        deployed = _MeldModel(self.mode, self.seed, deploy=True).to(next(self.parameters()).device)
        state = self._export()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    def online(self, text, audio, visual, speakers, mask, *, return_current=False, without_change=False):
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
        if not without_change:
            node = self._source(node, factors, speakers, visible, mask)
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
        if mode in CHANGES:
            extras.append("change.weight")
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
        if mode in CHANGES:
            model.change.weight[:, :64].copy_(.1 * torch.eye(64, device=device))
            actual_logits = logits(model, data)
        if mode in AVERAGES:
            model.update_average(0, 2)
            source._exact(logits(model, data), actual_logits)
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
