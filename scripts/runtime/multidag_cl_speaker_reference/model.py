"""Causal same-speaker audio and visual references for cross-modal products."""

import torch

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRODUCT, RAW, SQRT2, CandidateOutput, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack

MODES = ("speaker", "reference")
PSEUDOCOUNT = 2


def speaker_reference(factor, same_speaker, visible):
    """Subtract the regularized mean of this modality's strict same-speaker past.

    The relation matrix has receiver rows and source columns. Speaker count
    is unrestricted here. The downstream TrackCore still requires dyads.
    """
    if factor.ndim != 3 or not factor.is_floating_point():
        raise TypeError("expected floating [B,T,D] factors")
    b, t, _ = factor.shape
    if (same_speaker.shape != (b, t, t) or same_speaker.dtype != torch.bool
            or visible.shape != (b, t) or visible.dtype != torch.bool
            or not factor.device == same_speaker.device == visible.device):
        raise ValueError("expected Boolean speaker relations and visibility on the factor device")
    sources = same_speaker.tril(diagonal=-1) & visible[:, None, :]
    # Exclude missing frames from both the sum and its denominator. No
    # detach here: later products can backpropagate to earlier observations.
    valid = factor.masked_fill(~visible[..., None], 0.0)
    total = torch.bmm(sources.to(factor.dtype), valid)
    count = sources.sum(dim=2, keepdim=True)
    return (valid - total / (count + PSEUDOCOUNT)).masked_fill(~visible[..., None], 0.0)


def _visibility(mask, availability, active_modalities):
    if availability is None:
        availability = mask[..., None].expand(*mask.shape, len(BLOCKS))
    elif (availability.shape != (*mask.shape, len(BLOCKS)) or availability.dtype != torch.bool
          or availability.device != mask.device):
        raise ValueError("expected bool availability [B,L,3] on the input device")
    if active_modalities not in (None, "T", "A", "V", "TA", "TV", "AV", "TAV"):
        raise ValueError("invalid modality selector")
    if active_modalities is not None:
        availability = availability & mask.new_tensor([m in active_modalities for m in BLOCKS])
    return availability & mask[..., None]


class ReferenceModel(SeededTrack):
    """Preserve all trained tensors and change only the two nontext product inputs."""

    def __init__(self, seed, mode, deploy=False):
        if mode not in MODES or type(deploy) is not bool:
            raise ValueError("invalid speaker reference mode or deployment flag")
        super().__init__(PRODUCT, seed=seed, deploy=deploy)
        self.mode = mode

    def get_extra_state(self):
        return {**super().get_extra_state(), "mode": self.mode, "speaker_reference_schema": "strict_av_v1",
                "reference_pseudocount": PSEUDOCOUNT if self.mode == "reference" else None}

    def deployment(self):
        deployed = ReferenceModel(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        if self.mode == "speaker":
            return super().forward(text_features=text_features, audio_features=audio_features,
                                   visual_features=visual_features, lengths=lengths,
                                   speaker_ids_int=speaker_ids_int, attention_mask=attention_mask,
                                   active_modalities=active_modalities, availability=availability,
                                   collect_mechanism=collect_mechanism)

        mask = valid_prefix(attention_mask)
        features = {"A": audio_features, "V": visual_features, "T": text_features}
        if lengths.dtype != torch.int64:
            raise ValueError("lengths must be int64 [B]")
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        availability = _visibility(mask, availability, active_modalities)
        parts, factors = {}, {}
        for index, m in enumerate(BLOCKS):
            x = features[m]
            if x.dtype != torch.float32 or x.shape != (*mask.shape, RAW[m]):
                raise TypeError(f"{m} features must be float32 [B,L,{RAW[m]}]")
            if x.device != mask.device or not torch.isfinite(x).all() or torch.count_nonzero(x[~mask]):
                raise ValueError(f"{m} features must be finite on the input device with exact zero padding")
            parts[m], factors[m] = self.encoders[m](x, availability[..., index])

        # History eligibility is modality-specific. Missing text does not
        # erase an observed audio or visual reference for a later utterance.
        pair_inputs = dict(factors)
        for m in ("A", "V"):
            pair_inputs[m] = speaker_reference(factors[m], relations.same_speaker,
                                               availability[..., BLOCKS.index(m)])
        interactions = interaction_pairs(pair_inputs, availability, additive=False)
        q = self.interaction(torch.cat((interactions["TA"], interactions["TV"]), dim=-1)) / SQRT2
        interactions["q"] = q

        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), dim=-1))}
        h0 = torch.cat((*parts.values(), q), dim=-1)
        states = (h0, *self.graph_core(h0, adjacency, relations, attention_mask))
        representation = torch.cat(states, dim=-1)
        logits = self.classifier(representation) * mask[..., None]
        components = self._track_components(h0, adjacency, relations, attention_mask) if collect_mechanism else {}
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, parts, adjacency,
                               availability, auxiliary, factors, interactions, components)


def _synthetic_inputs(seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.tensor([[7, 4, 7, 7, 4], [4, 7, 4, -1, -1], [9, -1, -1, -1, -1]], device=device)
    mask = ids.ge(0)
    inputs = {"speaker_ids_int": ids, "attention_mask": mask, "lengths": mask.sum(1)}
    for field, name in (("text_features", "T"), ("audio_features", "A"), ("visual_features", "V")):
        x = torch.randn(*ids.shape, RAW[name], generator=generator, device="cpu", dtype=torch.float32)
        inputs[field] = x.to(device) * mask[..., None]
    return inputs


def _exact(x, y):
    torch.testing.assert_close(x, y, atol=0, rtol=0)


@torch.no_grad()
def probe(seed, device):
    """Check device execution, strict prefixes and deployment on synthetic inputs."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        inputs = _synthetic_inputs(seed, device)
        mask = inputs["attention_mask"]
        visible = mask[..., None].expand(*mask.shape, 3).clone()
        visible[0, 0, 1] = False  # the first visual factor cannot contribute to the third utterance
        base = SeededTrack(PRODUCT, seed=seed).to(device).eval()
        expected = base(**inputs, availability=visible, collect_mechanism=True)
        params = dict(base.named_parameters())
        training, deployment = {}, {}
        for mode in MODES:
            model = ReferenceModel(seed, mode).to(device).eval()
            actual = dict(model.named_parameters())
            if list(params) != list(actual):
                raise ValueError("parameter order changed")
            for name, tensor in params.items():
                _exact(actual[name], tensor)
            out = model(**inputs, availability=visible, collect_mechanism=True)
            for group in ("encoded_modalities", "factors", "auxiliary"):
                for k, value in getattr(expected, group).items():
                    _exact(getattr(out, group)[k], value)
            if mode == "speaker":
                _exact(out.logits_ta, expected.logits_ta)
            else:
                _exact(out.h_ta[:, :2], expected.h_ta[:, :2])
                _exact(out.interactions["TV"][0, 2], expected.interactions["TV"][0, 2])
                a, text = out.factors["A"][0], out.factors["T"][0]
                torch.testing.assert_close(out.interactions["TA"][0, 2], text[2] * (a[2] - a[0] / 3))
                if torch.allclose(out.interactions["q"], expected.interactions["q"]):
                    raise ValueError("speaker references had no effect")
            changed = {k: v.clone() for k, v in inputs.items()}
            changed["speaker_ids_int"][0, 3:] = 4
            changed["audio_features"][0, 3:].neg_()
            _exact(model(**changed, availability=visible).logits_ta[:, :3], out.logits_ta[:, :3])
            _exact(out.logits_ta[~mask], torch.zeros_like(out.logits_ta[~mask]))
            deployed = model.deployment()
            _exact(deployed(**inputs, availability=visible).logits_ta, out.logits_ta)
            if hasattr(deployed, "auxiliary_heads") or deployed.mode != mode:
                raise ValueError("incorrect speaker reference deployment")
            training[mode] = sum(p.numel() for p in model.parameters())
            deployment[mode] = sum(p.numel() for p in deployed.parameters())
    return {"seed": seed, "modes": list(MODES), "status": "PASS", "synthetic_only": True,
            "training_parameters": training, "deployment_parameters": deployment}
