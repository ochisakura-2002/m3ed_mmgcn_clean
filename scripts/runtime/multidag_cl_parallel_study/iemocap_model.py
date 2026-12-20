"""Two independent IEMOCAP interventions on the seeded product-fusion model."""

from hashlib import sha256

import torch

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, PRODUCT, RAW, SQRT2, CandidateOutput, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import GraphCore, valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility

MODES = ("speaker", "recent", "product_dropout")
DROP_PROBABILITY = 0.2


def recent_operator(operator, h0, adjacency, relations):
    """For j < t, multiply the original 1/t by 2j/t, using one-based positions."""
    mask = relations.same_speaker.diagonal(dim1=1, dim2=2)
    positions = torch.arange(1, mask.size(1) + 1, device=mask.device)
    if not torch.equal(adjacency.sum(-1), (positions - 1) * mask):
        raise ValueError("recent weighting requires full causal prefixes")
    index = positions.to(operator.dtype)
    ratio = 2 * index[None, :] / index[:, None]
    return torch.where(adjacency, operator * ratio, operator)


class _RecentTrack(TrackCore):
    def __init__(self, graph):
        GraphCore.__init__(self, graph.hidden_dim)
        self.initial_residual = graph.initial_residual
        self.readouts = graph.readouts

    def forward(self, h0, adjacency, relations, attention_mask, *, history_attenuation=None):
        if history_attenuation is not None:
            raise ValueError("cannot combine history weighting rules")
        return super().forward(h0, adjacency, relations, attention_mask, history_attenuation=recent_operator)


def product_keep(mask, seed, update_index):
    """One local CPU stream and two Bernoulli decisions per valid utterance.

    In row-major order, each pair of draws controls all 64 coordinates of
    text-audio and text-visual respectively. Padding consumes no draws.
    """
    if type(update_index) is not int or update_index < 0:
        raise ValueError("update_index must be a nonnegative integer")
    key = f"product_dropout/v1/{seed}/{update_index}".encode("ascii")
    generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(sha256(key).digest()[:8], "little"))
    valid = mask.to(device="cpu", dtype=torch.bool)
    keep = torch.zeros((*valid.shape, 2), device="cpu", dtype=torch.bool)
    draws = torch.rand((int(valid.sum()), 2), device="cpu", dtype=torch.float32, generator=generator)
    keep[valid] = draws >= DROP_PROBABILITY
    return keep.to(mask.device)


class Candidate(SeededTrack):
    """Separate the change to graph weights from the training-only regularizer."""

    def __init__(self, seed, mode, deploy=False):
        if mode not in MODES or type(deploy) is not bool:
            raise ValueError("invalid candidate or deployment flag")
        super().__init__(PRODUCT, seed=seed, deploy=deploy)
        self.mode = mode
        # The training runtime derives this index from committed optimizer steps.
        self.update_index = 0
        if mode == "recent":
            self.graph_core = _RecentTrack(self.graph_core)

    def get_extra_state(self):
        return {**super().get_extra_state(), "iemocap_candidate_schema": "parallel_v1", "mode": self.mode,
                "product_dropout": DROP_PROBABILITY if self.mode == "product_dropout" else 0.0}

    def deployment(self):
        model = Candidate(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(self, *, text_features, audio_features, visual_features, lengths,
                speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                collect_mechanism=False):
        if self.mode != "product_dropout" or not self.training or self.deploy:
            return super().forward(text_features=text_features, audio_features=audio_features,
                                   visual_features=visual_features, lengths=lengths, speaker_ids_int=speaker_ids_int,
                                   attention_mask=attention_mask, active_modalities=active_modalities,
                                   availability=availability, collect_mechanism=collect_mechanism)

        mask = valid_prefix(attention_mask)
        if lengths.dtype != torch.int64:
            raise ValueError("lengths must be int64 [B]")
        adjacency = build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)
        relations = self.relation_builder.build(speaker_ids_int, attention_mask)
        availability = _visibility(mask, availability, active_modalities)
        features = {"A": audio_features, "V": visual_features, "T": text_features}
        parts, factors = {}, {}
        for i, name in enumerate(BLOCKS):
            x = features[name]
            if x.dtype != torch.float32 or x.shape != (*mask.shape, RAW[name]):
                raise TypeError(f"{name} features must be float32 [B,L,{RAW[name]}]")
            if x.device != mask.device or not torch.isfinite(x).all() or torch.count_nonzero(x[~mask]):
                raise ValueError(f"{name} features must be finite on the input device with exact zero padding")
            parts[name], factors[name] = self.encoders[name](x, availability[..., i])

        interactions = interaction_pairs(factors, availability, additive=False)
        keep = product_keep(mask, self.seed, self.update_index)
        for i, pair in enumerate(("TA", "TV")):
            interactions[pair] = interactions[pair].masked_fill(~keep[..., i, None], 0.0) / (1 - DROP_PROBABILITY)
        q = self.interaction(torch.cat((interactions["TA"], interactions["TV"]), dim=-1)) / SQRT2
        interactions["q"] = q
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
    """Only synthetic inputs. Restore the caller's CPU and optional GPU random states."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        inputs = _synthetic_inputs(seed, device)
        mask = inputs["attention_mask"]
        base = SeededTrack(PRODUCT, seed=seed).to(device).eval()
        expected = base(**inputs)
        params = dict(base.named_parameters())
        training, deployment = {}, {}
        for mode in MODES:
            model = Candidate(seed, mode).to(device).eval()
            actual = dict(model.named_parameters())
            if list(params) != list(actual):
                raise ValueError("parameter order changed")
            for name, tensor in params.items():
                _exact(actual[name], tensor)
            out = model(**inputs)
            if mode == "recent":
                _exact(out.h_ta[:, :2], expected.h_ta[:, :2])
                if torch.allclose(out.h_ta[0, 2:], expected.h_ta[0, 2:]):
                    raise ValueError("recent weighting had no effect")
            else:
                _exact(out.logits_ta, expected.logits_ta)
            changed = {k: v.clone() for k, v in inputs.items()}
            changed["speaker_ids_int"][0, 3:] = 4
            changed["audio_features"][0, 3:].neg_()
            _exact(model(**changed).logits_ta[:, :3], out.logits_ta[:, :3])
            _exact(out.logits_ta[~mask], torch.zeros_like(out.logits_ta[~mask]))
            deployed = model.deployment()
            _exact(deployed(**inputs).logits_ta, out.logits_ta)
            training[mode] = sum(p.numel() for p in model.parameters())
            deployment[mode] = sum(p.numel() for p in deployed.parameters())
            if hasattr(deployed, "auxiliary_heads") or deployed.mode != mode:
                raise ValueError("incorrect candidate deployment")
            if mode == "product_dropout":
                trial = model.train()(**inputs)
                kept = product_keep(mask, seed, model.update_index)
                for i, pair in enumerate(("TA", "TV")):
                    raw = expected.interactions[pair]
                    _exact(trial.interactions[pair],
                           raw.masked_fill(~kept[..., i, None], 0.0) / (1 - DROP_PROBABILITY))
    return {"seed": seed, "modes": list(MODES), "status": "PASS", "synthetic_only": True,
            "training_parameters": training, "deployment_parameters": deployment}
