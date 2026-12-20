"""Matched controls for the speaker attribution of strictly earlier utterances."""

from itertools import combinations

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT, RAW
from models.multidag_cl.graph_core_variants.common import GraphCore, row_operator
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack


MODES = ("speaker", "balanced", "parity")


class _HistoryControl(TrackCore):
    """Keep the four existing readouts and replace only their message routing."""

    def __init__(self, original, mode):
        # TrackCore.__init__ would draw four new weight tensors.
        GraphCore.__init__(self, original.hidden_dim)
        self.initial_residual = original.initial_residual
        self.readouts = original.readouts
        self.mode = mode

    def forward(self, h0, adjacency, relations, attention_mask, *, history_attenuation=None):
        if history_attenuation is not None:
            raise ValueError("history attenuation is outside the matched control")
        mask = self.validate(h0, adjacency, relations, attention_mask)
        # Enforce the original dyadic input contract even when ignoring identities.
        first = relations.same_speaker[:, 0, :] & mask
        pairs = mask[:, :, None] & mask[:, None, :]
        if not torch.equal((first[:, :, None] == first[:, None, :]) & pairs, relations.same_speaker):
            raise ValueError("role history supports at most two speaker groups")
        if self.mode == "parity":
            # Local indices restart at zero in every valid prefix. Keep the real
            # speaker identifiers in the original batch and in the evidence.
            positions = torch.arange(mask.size(1), device=mask.device).remainder(2)
            proxy = SpeakerRelationBuilder.build(positions.expand_as(mask), mask)
            return super().forward(h0, adjacency, proxy, attention_mask)
        if self.mode != "balanced":
            raise ValueError("invalid history control")

        # M_l = K M_{l-1} + r x is the sum of both original tracks.
        # Because K is lower triangular, the self coefficient satisfies
        # d_l = diag(K) d_{l-1} + r. Only the strict past M_l - d_l x
        # is split. Real-valued operations below remain differentiable.
        operator = row_operator(adjacency, mask, self_terms=True)
        diagonal = operator.diagonal(dim1=1, dim2=2).unsqueeze(-1)
        total, current = h0, h0
        residual = self.initial_residual * h0
        states = []
        for readout in self.readouts:
            total = torch.bmm(operator, total) + residual
            current = diagonal * current + residual
            half = (total - current) * 0.5
            states.append(readout(torch.cat((current + half, half), dim=-1)) * mask[..., None])
        return tuple(states)


class RoleModel(SeededTrack):
    """Original product fusion and objective with one fixed history routing rule."""

    def __init__(self, seed, mode, deploy=False):
        if mode not in MODES or type(deploy) is not bool:
            raise ValueError("invalid role history mode or deployment flag")
        super().__init__(PRODUCT, seed=seed, deploy=deploy)
        if mode != "speaker":
            self.graph_core = _HistoryControl(self.graph_core, mode)

    @property
    def mode(self):
        return getattr(self.graph_core, "mode", "speaker")

    def get_extra_state(self):
        # The parent validates the complete dictionary before loading tensors.
        return {**super().get_extra_state(), "role_history_schema": "strict_past_v1", "mode": self.mode}

    def deployment(self):
        deployed = RoleModel(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()


def _synthetic_inputs(seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.tensor([[7, 7, 4, 7, 4], [4, 7, 7, -1, -1], [9, -1, -1, -1, -1]], device=device)
    mask = ids.ge(0)
    inputs = {"speaker_ids_int": ids, "attention_mask": mask, "lengths": mask.sum(1)}
    for field, key in (("text_features", "T"), ("audio_features", "A"), ("visual_features", "V")):
        values = torch.randn(*mask.shape, RAW[key], generator=generator, device="cpu", dtype=torch.float32)
        inputs[field] = values.to(device) * mask[..., None]
    return inputs


def _exact(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


@torch.no_grad()
def probe(seed, device):
    """Check all modes on synthetic dialogues without consuming training randomness."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        inputs = _synthetic_inputs(seed, device)
        mask, speaker_ids = inputs["attention_mask"], inputs["speaker_ids_int"]
        outputs = {}
        baseline = SeededTrack(PRODUCT, seed=seed).to(device).eval()
        reference = baseline(**inputs)
        parity_ids = torch.arange(mask.size(1), device=device).remainder(2).expand_as(mask)
        parity_reference = baseline(**{**inputs, "speaker_ids_int": parity_ids})
        expected = dict(baseline.named_parameters())
        for mode in MODES:
            model = RoleModel(seed, mode).to(device).eval()
            actual = dict(model.named_parameters())
            if list(actual) != list(expected):
                raise ValueError("parameter order changed")
            for name, tensor in expected.items():
                _exact(actual[name], tensor)
            out = model(**inputs, collect_mechanism=True)
            outputs[mode] = out.logits_ta
            if mode == "speaker":
                _exact(out.h_ta, reference.h_ta)
                _exact(out.logits_ta, reference.logits_ta)
            if mode == "parity":
                _exact(out.h_ta, parity_reference.h_ta)
            for i, state in enumerate(out.layer_states[1:], 1):
                parts = out.readout_components
                reconstructed = parts[f"track_p_depth_{i}"] + parts[f"track_q_depth_{i}"]
                torch.testing.assert_close(reconstructed, state, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(out.h_ta[:, 0], reference.h_ta[:, 0], rtol=2e-5, atol=2e-5)
            _exact(out.h_ta[~mask], torch.zeros_like(out.h_ta[~mask]))
            _exact(out.logits_ta[~mask], torch.zeros_like(out.logits_ta[~mask]))
            renamed = torch.where(mask, 22 - speaker_ids, -99)
            _exact(model(**{**inputs, "speaker_ids_int": renamed}).h_ta, out.h_ta)
            if mode != "speaker":
                _exact(model(**{**inputs, "speaker_ids_int": torch.zeros_like(speaker_ids)}).h_ta, out.h_ta)
            changed = {name: value.clone() for name, value in inputs.items()}
            for field in ("text_features", "audio_features", "visual_features"):
                changed[field][0, 2:] *= -1
            changed["speaker_ids_int"][0, 2:] = 7
            perturbed = model(**changed)
            _exact(perturbed.logits_ta[0, :2], out.logits_ta[0, :2])
            _exact(perturbed.h_ta[1:], out.h_ta[1:])
            deployed = model.deployment()
            _exact(deployed(**inputs).logits_ta, out.logits_ta)
            if deployed.mode != mode or hasattr(deployed, "auxiliary_heads"):
                raise ValueError("wrong deployment model")
        for a, b in combinations(MODES, 2):
            if torch.allclose(outputs[a], outputs[b]):
                raise ValueError(f"indistinguishable synthetic outputs for {a} and {b}")
    return {"seed": seed, "modes": list(MODES), "synthetic_only": True, "status": "PASS",
            "training_parameters": sum(p.numel() for p in expected.values()),
            "deployment_parameters": sum(p.numel() for p in deployed.parameters())}
