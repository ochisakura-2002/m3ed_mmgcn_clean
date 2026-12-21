"""Local modality value gates on the paired square-root history models."""

import torch
from torch import nn
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import BLOCKS, FACTOR, RAW, SQRT2, CandidateOutput
from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_context_fusion import model as fusion
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS, WIDTH, _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility


CONTROLS = fusion.CONTROLS
SUPERVISED = ("utility", "full")
GATED = ("gate", *SUPERVISED)
STRUCTURES = ("margin", *GATED)
MODES = (*CONTROLS, *STRUCTURES)


def _predictors(seed, mode):
    if mode not in STRUCTURES:
        raise ValueError("unknown modality value mode")
    if mode == "margin":
        return None
    networks = nn.ModuleDict()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        for i, m in enumerate(("A", "V")):
            torch.random.default_generator.manual_seed(seed * 100000 + 1201 + i)
            networks[m] = fusion._gate(3 * FACTOR, 32, 1)
    return networks.float()


@torch.no_grad()
def _reference(model, current, parts, products, graph_args):
    """Logits for intact, no current A, no current V, with identical unscaled history."""
    graph, mask = model.graph_core, graph_args[-1]
    layers = graph(current, *graph_args)
    # The interaction map is linear. Remove just the columns for the chosen pair.
    removed = []
    for m, columns in zip(("A", "V"), model.interaction.weight.chunk(2, dim=1)):
        private = [parts[k] if k == m else torch.zeros_like(parts[k]) for k in BLOCKS]
        q = F.linear(products["T" + m], columns) / SQRT2
        removed.append(torch.cat((*private, q), dim=-1))
    delta = torch.stack(removed, dim=-2)  # [B,T,2,384]

    # Only the own track sees the receiver. Strict history allocation leaves
    # its diagonal unchanged, so all receivers can be corrected together.
    valid = mask[..., None, None].to(current.dtype)
    diagonal = valid / torch.arange(1, mask.size(1) + 1, device=mask.device)[None, :, None, None]
    d = valid
    states = []
    for index, layer in enumerate((current, *layers)):
        if index == 0:
            correction = delta
        else:
            readout = graph.readouts[index - 1]
            if readout.bias is not None:
                raise ValueError("modality deletion requires bias-free track readouts")
            d = diagonal * d + graph.initial_residual * valid
            correction = F.linear(d * delta, readout.weight[:, :WIDTH])
        original = layer.unsqueeze(-2)
        states.append(torch.cat((original, original - correction), dim=-2))
    # Bypass only dropout. Do not toggle the model's training state or draw a mask.
    hidden = model.classifier[:4](torch.cat(states, dim=-1))
    return model.classifier[5](hidden) * mask[..., None, None]


def _nodes(model, features, dims, visible, graph_args, *, reference):
    current, parts, factors, products = fusion._encode(model, features, dims, visible, graph_args[-1])
    support = visible[..., 2:] & visible[..., :2]
    details = {"current": current, "support": support}
    if model.value is None:
        node = current
    else:
        supervised = model.mode in SUPERVISED
        if supervised and reference:
            details["reference"] = _reference(model, current, parts, products, graph_args)
        scores = []
        for m in ("A", "V"):
            x = torch.cat((factors["T"], factors[m], products["T" + m]), dim=-1)
            scores.append(model.value[m](x.detach() if supervised else x))
        scores = torch.cat(scores, dim=-1).tanh().masked_fill(~support, 0.0)
        details["scores"] = scores
        gains = 1.0 + 0.5 * (scores.detach() if supervised else scores)
        for i, m in enumerate(("A", "V")):
            gain = gains[..., i:i + 1]
            parts[m] = parts[m] * gain
            products["T" + m] = products["T" + m] * gain
        q = model.interaction(torch.cat((products["TA"], products["TV"]), dim=-1)) / SQRT2
        node = torch.cat((*parts.values(), q), dim=-1)
    details.update(products, q=node[..., -FACTOR:])
    return node, parts, factors, details


class _Candidate(source.Candidate):
    def __init__(self, seed, mode, deploy=False):
        super().__init__(seed, "mass", deploy=deploy)
        self.mode = mode
        self.value = _predictors(seed, mode)

    def get_extra_state(self):
        return {**super().get_extra_state(), "modality_value_schema": "pre_graph_v1"}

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
        graph_args = adjacency, relations, mask
        visible = _visibility(mask, availability, active_modalities)
        diagnostics = not self.deploy and (self.training or collect_mechanism)
        node, parts, factors, details = _nodes(self, features, RAW, visible, graph_args, reference=diagnostics)
        states = (node, *self.graph_core(node, *graph_args))
        representation = torch.cat(states, dim=-1)
        logits = self.classifier(representation) * mask[..., None]
        auxiliary = {}
        if diagnostics:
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
        self.value = _predictors(seed, mode)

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
        node, _, factors, details = _nodes(self, features, DIMS, visible, (speakers, mask),
                                           reference=return_current and not self.deploy)
        states = (node, *self.graph_core(node, speakers, mask))
        result = {"logits": self.classifier(torch.cat(states, dim=-1)) * mask[..., None]}
        if not self.deploy:
            av = torch.cat((factors["A"], factors["V"]), dim=-1)
            result["text_logits"] = self.auxiliary_heads["T"](factors["T"]) * mask[..., None]
            result["av_logits"] = self.auxiliary_heads["AV"](av) * mask[..., None]
        if return_current:
            result.update({k: details[k] for k in ("current", "support", "scores", "reference") if k in details})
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
    paired_value = None
    for mode in MODES:
        model = make(mode)
        actual = dict(model.named_parameters())
        extras = [k for k in actual if k.startswith("value.")]
        if list(actual) != [*shared, *extras] or any(not torch.equal(v, actual[k]) for k, v in shared.items()):
            raise ValueError("unpaired modality value backbone")
        if mode in STRUCTURES:
            source._exact(logits(model, data), expected)
        if mode in GATED:
            if paired_value is None:
                paired_value = {k: actual[k].clone() for k in extras}
            torch.testing.assert_close({k: actual[k] for k in extras}, paired_value, rtol=0, atol=0)
            model.value["A"][-1].bias.fill_(0.3)
            model.value["V"][-1].bias.fill_(-0.2)
        actual_logits = logits(model, data)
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
    """Check paired parameters, zero gates, prefix causality and deployed logits on synthetic data."""
    return dict(seed=seed, status="PASS", synthetic_only=True,
                iemocap=_probe_dataset(seed, device, meld=False), meld=_probe_dataset(seed, device, meld=True))
