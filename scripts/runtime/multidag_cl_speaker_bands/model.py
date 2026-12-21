"""Causal speaker history bands and a paired dense/compact probability mixture."""

from copy import deepcopy
from math import log

import torch
from torch import nn

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import FACTOR, RAW, CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_context_fusion import model as fusion
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS, _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility
from scripts.runtime.multidag_cl_role_decoder.model import RoleDecoder, _predict
from scripts.runtime.multidag_cl_speaker_change import model as previous
from .spec import ARMS, CHANGES, COMPACT, DECODERS, DUAL, parameter_counts

CONTROLS = fusion.CONTROLS
MODES = tuple(ARMS)
STRUCTURES = MODES[2:]


def _band_masks(speakers, mask, *, pooled=False):
    """[B,T,4,T] membership in self-selected, self-rest, other-selected, other-rest."""
    past = (mask[:, :, None] & mask[:, None, :]).tril(diagonal=-1)
    same = speakers[:, :, None] == speakers[:, None, :]
    # Form the joint 'other' stream before ranking, including in multiparty dialogue.
    roles = torch.stack((past & same, past & ~same), dim=2)
    ranks = roles.cumsum(-1, dtype=torch.int32)
    size = ranks[..., -1:]
    if pooled:
        # For n >= 2 the zero-based stratum midpoints are n//4 and 3*n//4.
        # For a singleton both coincide with the only source.
        selected = (ranks == size // 4 + 1) | (ranks == (3 * size) // 4 + 1)
    else:
        selected = ranks > size - 2
    return torch.stack((roles & selected, roles & ~selected), dim=3).flatten(2, 3)


class SpeakerBands(nn.Module):
    def __init__(self, *, pooled=False):
        super().__init__()
        self.pooled = pooled

    def forward(self, node, speakers, mask):
        batch, time, width = node.shape
        groups = _band_masks(speakers, mask, pooled=self.pooled)
        weights = groups.flatten(1, 2).to(node.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        means = torch.bmm(weights, node).reshape(batch, time, 4, width)
        return means.unbind(2)


def _mixture(dense, band, mask):
    result = torch.logaddexp(dense.log_softmax(-1), band.log_softmax(-1)) - log(2.)
    return result.masked_fill(~mask[..., None], 0.)


class _Readout:
    def _setup(self):
        if self.mode not in STRUCTURES:
            raise ValueError("unexpected speaker bands mode")
        k = self.classifier[5].out_features
        self.decoder = RoleDecoder("inertia", k) if self.mode in DECODERS else None
        self.change = previous.SpeakerChange() if self.mode in CHANGES else None
        if self.mode in COMPACT:
            self.graph_core = SpeakerBands(pooled=self.mode == "pooled")
        if self.mode in DUAL:
            self.band_core = SpeakerBands()
            self.band_classifier = deepcopy(self.classifier)

    def _read(self, node, speakers, mask, graph_args, branch):
        if branch is not None and (self.mode not in DUAL or branch not in ("dense", "band")):
            raise ValueError("branch must select a dense or band head of a dual model")
        if self.mode in COMPACT:
            states = (node, *self.graph_core(node, speakers, mask))
            return states, *_predict(self, states, speakers, mask)
        if self.mode in DUAL and branch != "dense":
            bands = (node, *self.band_core(node, speakers, mask))
            features = torch.cat(bands, -1)
            if branch == "band":
                logits = self.band_classifier(features) * mask[..., None]
                return bands, features, logits, {"current": node, "band_logits": logits}
            # Replay the same mask for the main classifier. Only its call advances
            # the stream seen by the next batch, on CPU as well as CUDA.
            devices = [node.device.index] if node.is_cuda else []
            with torch.random.fork_rng(devices=devices, enabled=self.training):
                band = self.band_classifier(features) * mask[..., None]
        states = (node, *self.graph_core(node, *graph_args))
        representation, logits, details = _predict(self, states, speakers, mask)
        if self.mode in DUAL:
            details["dense_logits"] = logits
            if branch is None:
                details["band_logits"] = band
                logits = _mixture(logits, band, mask)
        return states, representation, logits, details

    def _export(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}

    def _source(self, node, factors, speakers, visible, mask):
        if self.change is None:
            return node
        shift = self.change(factors, speakers, visible, mask)
        return torch.cat((node[..., :-FACTOR], node[..., -FACTOR:] + shift), -1)


class _Candidate(_Readout, source.Candidate):
    def __init__(self, seed, mode, deploy=False):
        super().__init__(seed, "mass", deploy=deploy)
        self.mode = mode
        self._setup()

    def get_extra_state(self):
        state = {**super().get_extra_state(), "speaker_bands_schema": "strict_role_v1"}
        if self.mode in COMPACT:
            state.update(graph="speaker_bands", depth=1)
        return state

    def deployment(self):
        deployed = _Candidate(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = self._export()
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False, without_change=False, branch=None):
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
        states, representation, logits, details = self._read(node, speaker_ids_int, mask, graph_args, branch)
        details.update(products, q=node[..., -FACTOR:])
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        components = {}
        if collect_mechanism and self.mode not in COMPACT and branch != "band":
            components = self._track_components(node, *graph_args)
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, parts, adjacency,
                               visible, auxiliary, factors, details, components)


class _MeldModel(_Readout, source.MeldModel):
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

    def forward(self, text, audio, visual, speakers, mask, *, return_current=False, without_change=False, branch=None):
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
        _, _, logits, details = self._read(node, speakers, mask, (speakers, mask), branch)
        result = {"logits": logits}
        if not self.deploy:
            av = torch.cat((factors["A"], factors["V"]), dim=-1)
            result["text_logits"] = self.auxiliary_heads["T"](factors["T"]) * mask[..., None]
            result["av_logits"] = self.auxiliary_heads["AV"](av) * mask[..., None]
        if return_current:
            result.update(details)
        return result


def candidate(seed, mode, deploy=False):
    if mode in MODES[:4]:
        return previous.candidate(seed, mode, deploy=deploy)
    return _Candidate(seed, mode, deploy=deploy)


def meld_model(mode, seed=2026):
    if mode in MODES[:4]:
        return previous.meld_model(mode, seed)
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
        expected_params = {k: p for k, p in shared.items()
                           if mode not in COMPACT or not k.startswith("graph_core.")}
        if mode in DUAL:
            for name, p in model.classifier.named_parameters():
                if p.data_ptr() == model.band_classifier.get_parameter(name).data_ptr():
                    raise ValueError("dual heads must own separate weights")
                expected_params["band_classifier." + name] = p
        extras = (["decoder.weight"] if mode in DECODERS else ["change.weight"] if mode in CHANGES else [])
        if list(actual) != [*expected_params, *extras] or any(
                not torch.equal(v, actual[k]) for k, v in expected_params.items()):
            raise ValueError("unpaired speaker bands initialization")
        if extras:
            weight = actual[extras[0]]
            if not weight.requires_grad or weight.count_nonzero():
                raise ValueError("invalid initial correction")
            source._exact(logits(model, data), expected)
            if mode in DECODERS:
                weight.copy_(.25 * torch.eye(expected.size(-1), device=device))
            else:
                weight[:, :FACTOR].copy_(.1 * torch.eye(FACTOR, device=device))
        actual_logits = logits(model, data)
        if mode == "cool":
            source._exact(actual_logits, expected)
        if mode in DUAL:
            dense = logits(model, dict(data, branch="dense"))
            band = logits(model, dict(data, branch="band"))
            source._exact(dense, expected)
            source._exact(band, logits(make("bands"), data))
            torch.testing.assert_close(actual_logits.softmax(-1), (dense.softmax(-1) + band.softmax(-1)) * .5)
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
        if meld and deployment[mode] != model.deployment_parameter_count():
            raise ValueError("incorrect MELD deployment count")
        if (training[mode], deployment[mode]) != parameter_counts(mode, meld):
            raise ValueError("unexpected speaker bands parameter count")
    return dict(modes=list(MODES), training_parameters=training, deployment_parameters=deployment)


def probe(seed, device):
    """Check shared initialization, causal outputs, independent heads and deployment."""
    return dict(seed=seed, status="PASS", synthetic_only=True,
                iemocap=_probe_dataset(seed, device, meld=False), meld=_probe_dataset(seed, device, meld=True))
