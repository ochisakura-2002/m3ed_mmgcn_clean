"""Readout-only allocation of strict causal history by speaker-origin mass."""

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.multidag_cl.graph_core_variants.common import GraphCore, row_operator
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import (
    MeldModel as OriginalMeldModel, MultipartyTrack, _synthetic,
)

MODES = ("speaker", "mass", "prior")
MELD_MODES = ("speaker", "mass", "prior", "balanced")


def _allocate(own, other, current, masses):
    """Apply one scale per track. Empty tracks and equal masses are exact no-ops."""
    a, b = masses.unbind(-1)
    active = (a > 0) & (b > 0) & (a != b)
    safe = torch.where(active[..., None], masses, 1.0)
    roots = safe.sqrt()
    gains = safe.sum(-1, keepdim=True) / (roots * roots.sum(-1, keepdim=True))
    # Add a correction to avoid subtracting and adding the self term on
    # rows where the original assignment is unchanged.
    adjusted = own + (gains[..., :1] - 1) * (own - current)
    return torch.cat((adjusted, other * gains[..., 1:]), dim=-1)


class DyadicMassTrack(TrackCore):
    """Keep the two original vector trajectories and two scalar mass trajectories."""

    def __init__(self, original):
        GraphCore.__init__(self, original.hidden_dim)
        self.initial_residual = original.initial_residual
        self.readouts = original.readouts

    def allocate(self, own, other, current, masses, h0):
        return _allocate(own, other, current, masses)

    def forward(self, h0, adjacency, relations, attention_mask, *, history_attenuation=None):
        if history_attenuation is not None:
            raise ValueError("source mass requires the original sentence kernel")
        mask = self.validate(h0, adjacency, relations, attention_mask)
        first = relations.same_speaker[:, 0, :] & mask
        pairs = mask[:, :, None] & mask[:, None, :]
        if not torch.equal((first[:, :, None] == first[:, None, :]) & pairs, relations.same_speaker):
            raise ValueError("dyadic mass supports at most two speaker groups")
        if not torch.equal(adjacency, pairs.tril(diagonal=-1)):
            raise ValueError("source mass requires full strict prefixes")

        origin = torch.stack((first, mask & ~first), dim=-1).to(h0.dtype)
        initial = h0[:, None] * origin.transpose(1, 2)[..., None]
        kernel = row_operator(adjacency, mask, self_terms=True)
        past = kernel.masked_fill(~adjacency, 0.0)
        diagonal = kernel.diagonal(dim1=1, dim2=2).unsqueeze(-1)
        messages = initial
        residual = self.initial_residual * initial
        valid = mask[..., None]
        d = valid.to(h0.dtype)
        strict = torch.zeros_like(origin)
        states = []
        for readout in self.readouts:
            messages = torch.einsum("bij,bkjh->bkih", kernel, messages) + residual
            # Compute strict mass directly, without subtracting nearly equal
            # totals. The off-diagonal kernel sees the full previous mass,
            # the diagonal sees only its previous strict part. Each extra
            # product is [B,T,T] by [B,T,2], independent of feature values.
            strict = torch.bmm(past, strict + d * origin) + diagonal * strict
            d = diagonal * d + self.initial_residual * valid
            a, b = messages.unbind(1)
            own = torch.where(first[..., None], a, b)
            other = torch.where(first[..., None], b, a)
            masses = torch.where(first[..., None], strict, strict.flip(-1))
            inputs = self.allocate(own, other, d * h0, masses, h0)
            states.append(readout(inputs) * valid)
        return tuple(states)


class Candidate(SeededTrack):
    """The prior intervention lives in the loss, with no graph changes."""

    def __init__(self, seed, mode, deploy=False):
        if mode not in MODES or type(deploy) is not bool:
            raise ValueError("invalid source mass candidate or deployment flag")
        super().__init__(PRODUCT, seed=seed, deploy=deploy)
        self.mode = mode
        if mode == "mass":
            self.graph_core = DyadicMassTrack(self.graph_core)

    def get_extra_state(self):
        return {**super().get_extra_state(), "source_mass_schema": "strict_sqrt_v1", "mode": self.mode}

    def deployment(self):
        deployed = Candidate(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()


class MultipartyReadout(MultipartyTrack):
    """Apply the strict allocation or the identity-free control on MELD."""

    def __init__(self, original, mode):
        if mode not in ("mass", "balanced"):
            raise ValueError("invalid multiparty readout")
        GraphCore.__init__(self, original.hidden_dim)
        self.initial_residual = original.initial_residual
        self.readouts = original.readouts
        self.mode = mode

    def allocate(self, own, other, current, masses, h0):
        return _allocate(own, other, current, masses)

    def forward(self, h0, speakers, mask):
        adjacency = (mask[:, :, None] & mask[:, None, :]).tril(diagonal=-1)
        kernel = row_operator(adjacency, mask, self_terms=True)
        states = []
        if self.mode == "balanced":
            # Current response stays on the first track. Neither the kernel
            # nor the split of strictly earlier messages uses speaker IDs.
            diagonal = kernel.diagonal(dim1=1, dim2=2).unsqueeze(-1)
            current = total = h0
            residual = self.initial_residual * h0
            for readout in self.readouts:
                total = torch.bmm(kernel, total) + residual
                current = diagonal * current + residual
                half = (total - current) * 0.5
                states.append(readout(torch.cat((current + half, half), dim=-1)) * mask[..., None])
            return tuple(states)

        relations = SpeakerRelationBuilder.build(speakers, mask)
        weights = torch.diag_embed(mask.to(h0.dtype))
        residual = self.initial_residual * weights
        for readout in self.readouts:
            # Preserve the original unscaled propagation for every later depth.
            weights = torch.bmm(kernel, weights) + residual
            own_weights = weights * relations.same_speaker
            other_weights = weights * relations.different_speaker
            masses = torch.stack(((own_weights * adjacency).sum(-1), other_weights.sum(-1)), dim=-1)
            current = weights.diagonal(dim1=1, dim2=2).unsqueeze(-1) * h0
            inputs = self.allocate(torch.bmm(own_weights, h0), torch.bmm(other_weights, h0), current, masses, h0)
            states.append(readout(inputs) * mask[..., None])
        return tuple(states)


class MeldModel(OriginalMeldModel):
    def __init__(self, mode, seed=2026):
        if mode not in MELD_MODES:
            raise ValueError("invalid MELD source mass mode")
        super().__init__("speaker", seed=seed)
        self._mode = mode
        if mode in ("mass", "balanced"):
            self.graph_core = MultipartyReadout(self.graph_core, mode)

    @property
    def mode(self):
        return self._mode


def _paired(base, trial):
    expected, actual = dict(base.named_parameters()), dict(trial.named_parameters())
    if list(expected) != list(actual) or any(not torch.equal(p, actual[k]) for k, p in expected.items()):
        raise ValueError("unpaired source mass initialization")


def _exact(x, y):
    torch.testing.assert_close(x, y, atol=0, rtol=0)


@torch.no_grad()
def probe(seed, device):
    """Check paired construction, prefix causality, readout effects and deployment."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        values = _synthetic_inputs(seed, device)
        changed = {k: v.clone() for k, v in values.items()}
        changed["speaker_ids_int"][0, 3:] = 4
        changed["audio_features"][0, 3:].neg_()
        base = SeededTrack(PRODUCT, seed=seed).to(device).eval()
        expected = base(**values)
        for mode in MODES:
            trial = Candidate(seed, mode).to(device).eval()
            _paired(base, trial)
            out = trial(**values)
            if mode == "mass":
                _exact(out.h_ta[:, :2], expected.h_ta[:, :2])
                if torch.allclose(out.h_ta, expected.h_ta):
                    raise ValueError("dyadic mass had no effect")
            else:
                _exact(out.logits_ta, expected.logits_ta)
            _exact(trial(**changed).logits_ta[:, :3], out.logits_ta[:, :3])
            deployed = trial.deployment()
            _exact(deployed(**values).logits_ta, out.logits_ta)
        iemocap = {"modes": list(MODES), "training_parameters": sum(p.numel() for p in base.parameters()),
                   "deployment_parameters": sum(p.numel() for p in deployed.parameters())}

        inputs = _synthetic(seed, device)
        altered = [v.clone() for v in inputs]
        altered[0][0, 4:].neg_()
        altered[3][0, 4:] = 3
        reference = OriginalMeldModel("speaker", seed=seed).to(device).eval()
        target = reference(*inputs)
        for mode in MELD_MODES:
            trial = MeldModel(mode, seed=seed).to(device).eval()
            _paired(reference, trial)
            result = trial(*inputs)
            _exact(result["logits"][:, :4], trial(*altered)["logits"][:, :4])
            _exact(result["text_logits"], target["text_logits"])
            _exact(result["av_logits"], target["av_logits"])
            if mode in ("speaker", "prior"):
                _exact(result["logits"], target["logits"])
            elif torch.allclose(result["logits"], target["logits"]):
                raise ValueError("multiparty readout had no effect")
        meld = {"modes": list(MELD_MODES), "training_parameters": sum(p.numel() for p in reference.parameters()),
                "deployment_parameters": reference.deployment_parameter_count()}
    return {"seed": seed, "status": "PASS", "synthetic_only": True, "iemocap": iemocap, "meld": meld}
