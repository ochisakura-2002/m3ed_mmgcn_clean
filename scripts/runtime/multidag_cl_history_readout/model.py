"""Read strict speaker-origin history without changing propagation or self response."""

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import FACTOR, PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import MeldModel as BaseMeld, _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source_mass

MODES = MELD_MODES = ("speaker", "mass", "equal", "fixed", "agreement")


def _allocate(own, other, current, masses, h0, mode):
    """Only the two strict histories enter the allocation and agreement factors."""
    if mode == "equal":
        # With one source group, keep its entire mass and leave the other empty.
        both = (masses > 0).all(dim=-1, keepdim=True)
        safe = torch.where(both, masses, 1.0)
        gains = (0.5 * safe.sum(-1, keepdim=True)) / safe
        adjusted = own + (gains[..., :1] - 1) * (own - current)
        return torch.cat((adjusted, other * gains[..., 1:]), dim=-1)

    if mode not in ("fixed", "agreement"):
        raise ValueError("expected a strict history readout mode")
    own, other = source_mass._allocate(own, other, current, masses).chunk(2, dim=-1)
    # On empty tracks, subtracting the direct response can leave rounding noise.
    history = torch.stack((own - current, other), dim=-2).masked_fill(masses[..., None] == 0, 0.0)
    gain = 0.75
    if mode == "agreement":
        cosine = F.cosine_similarity(h0.detach().unsqueeze(-2), history.detach(), dim=-1, eps=1e-8)
        gain = gain + 0.25 * cosine.clamp(-1, 1).unsqueeze(-1)
    same, different = (gain * history).unbind(-2)
    return torch.cat((current + same, different), dim=-1)


class DyadicReadout(source_mass.DyadicMassTrack):
    def __init__(self, original, mode, component=None):
        super().__init__(original)
        self.mode = mode
        self.component = component

    def allocate(self, own, other, current, masses, h0):
        pair = _allocate(own, other, current, masses, h0, self.mode)
        return pair if self.component is None else pair * self.component


class MultipartyReadout(source_mass.MultipartyReadout):
    def __init__(self, original, mode):
        super().__init__(original, "mass")
        self.mode = mode

    def allocate(self, own, other, current, masses, h0):
        return _allocate(own, other, current, masses, h0, self.mode)


class Candidate(SeededTrack):
    def __init__(self, seed, mode, deploy=False):
        if mode not in MODES or type(deploy) is not bool:
            raise ValueError("invalid history readout mode or deployment flag")
        super().__init__(PRODUCT, seed=seed, deploy=deploy)
        self.mode = mode
        if mode == "mass":
            self.graph_core = source_mass.DyadicMassTrack(self.graph_core)
        elif mode != "speaker":
            self.graph_core = DyadicReadout(self.graph_core, mode)

    def get_extra_state(self):
        return {**super().get_extra_state(), "history_readout_schema": "strict_v1", "mode": self.mode}

    def deployment(self):
        deployed = Candidate(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()

    @torch.no_grad()
    def _track_components(self, h0, adjacency, relations, attention_mask):
        if self.mode != "agreement":
            return super()._track_components(h0, adjacency, relations, attention_mask)
        # Gate using the full representation. Mask p/q only at the linear readout,
        # otherwise the two diagnostic passes would use different cosines.
        q = h0.new_zeros(h0.size(-1))
        q[-FACTOR:] = 1
        components = {}
        for name, part in (("p", 1 - q), ("q", q)):
            graph = DyadicReadout(self.graph_core, self.mode, component=part.repeat(2))
            states = graph(h0, adjacency, relations, attention_mask)
            components.update({f"track_{name}_depth_{i}": state for i, state in enumerate(states, 1)})
        return components


class MeldModel(BaseMeld):
    def __init__(self, mode, seed=2026):
        if mode not in MELD_MODES:
            raise ValueError("invalid MELD history readout mode")
        super().__init__("speaker", seed=seed)
        if mode == "mass":
            self.graph_core = source_mass.MultipartyReadout(self.graph_core, mode)
        elif mode != "speaker":
            self.graph_core = MultipartyReadout(self.graph_core, mode)


def _check_effects(outputs):
    for i, mode in enumerate(MODES):
        for previous in MODES[:i]:
            if torch.allclose(outputs[mode], outputs[previous]):
                raise ValueError(f"synthetic inputs did not distinguish {mode} and {previous}")


@torch.no_grad()
def probe(seed, device):
    """Exercise both paired models, reference controls, prefix causality and deployment."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        values = _synthetic_inputs(seed, device)
        changed = {k: v.clone() for k, v in values.items()}
        changed["speaker_ids_int"][0, 4] = 7
        changed["audio_features"][0, 4].neg_()
        base = SeededTrack(PRODUCT, seed=seed).to(device).eval()
        outputs = {}
        for mode in MODES:
            trial = Candidate(seed, mode).to(device).eval()
            source_mass._paired(base, trial)
            out = trial(**values)
            outputs[mode] = out.logits_ta
            if mode in ("speaker", "mass"):
                reference = source_mass.Candidate(seed, mode).to(device).eval()
                source_mass._exact(out.h_ta, reference(**values).h_ta)
            source_mass._exact(trial(**changed).h_ta[:, :4], out.h_ta[:, :4])
            deployed = trial.deployment()
            source_mass._exact(deployed(**values).logits_ta, out.logits_ta)
        _check_effects(outputs)
        iemocap = {"modes": list(MODES), "training_parameters": sum(p.numel() for p in base.parameters()),
                   "deployment_parameters": sum(p.numel() for p in deployed.parameters())}

        inputs = _synthetic(seed, device)
        altered = [v.clone() for v in inputs]
        altered[0][0, 5].neg_()
        altered[3][0, 5] = 3
        base = BaseMeld("speaker", seed=seed).to(device).eval()
        target = base(*inputs)
        outputs = {}
        for mode in MELD_MODES:
            trial = MeldModel(mode, seed=seed).to(device).eval()
            source_mass._paired(base, trial)
            result = trial(*inputs)
            outputs[mode] = result["logits"]
            source_mass._exact(result["logits"][:, :5], trial(*altered)["logits"][:, :5])
            source_mass._exact(result["text_logits"], target["text_logits"])
            source_mass._exact(result["av_logits"], target["av_logits"])
            if mode in ("speaker", "mass"):
                reference = source_mass.MeldModel(mode, seed=seed).to(device).eval()
                source_mass._exact(result["logits"], reference(*inputs)["logits"])
        _check_effects(outputs)
        meld = {"modes": list(MELD_MODES), "training_parameters": sum(p.numel() for p in base.parameters()),
                "deployment_parameters": base.deployment_parameter_count()}
    return {"seed": seed, "status": "PASS", "synthetic_only": True, "iemocap": iemocap, "meld": meld}
