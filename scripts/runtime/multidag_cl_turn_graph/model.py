"""Controlled comparisons of four causal graphs with the same product fusion."""

import torch
from torch import nn

from models.multidag_cl.deep_integrated_003.model import ORIGINAL, PRODUCT, RAW
from models.multidag_cl.graph_core_variants.common import GraphCore
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.dag_layer import MultiDAGLayer
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.model import SeededTrack

MODES = ("speaker", "turn", "self_only", "original")


def turn_operator(operator, h0, adjacency, relations):
    """Reweight a validated full-prefix TrackCore kernel in O(B*T*T) space and work.

    Row i (zero-based) has i strict predecessors. Give each contiguous speaker
    run the same share of i/(i+1), then split the share among its observed
    members. Keep the current term, padding and missing edges unchanged.
    """
    mask = relations.same_speaker.diagonal(dim1=1, dim2=2)
    past = torch.arange(mask.size(1), device=mask.device)
    if not torch.equal(adjacency.sum(-1), past * mask):
        raise ValueError("turn weighting requires the full strict prefix")

    # Run numbers start at one. The *preceding* run number is also the
    # number of runs in the strict prefix. At the first position it is zero.
    switches = relations.different_speaker.diagonal(offset=1, dim1=1, dim2=2)
    run = torch.cat((mask[:, :1], switches), dim=1).cumsum(1)
    before = torch.cat((torch.zeros_like(run[:, :1]), run[:, :-1]), dim=1)
    # Count prefix members of source j's run. For every output edge j<i,
    # the summands read only run[0:i], even when a run continues beyond i.
    size = (before[:, :, None] == run[:, None, :]).cumsum(dim=1)
    divisor = (before[:, :, None] * size).clamp_min_(1)
    ratio = past[None, :, None].float() / divisor.float()
    return torch.where(adjacency, operator * ratio, operator)


def _self_operator(operator, h0, adjacency, relations):
    # Repeated application preserves the original diagonal self response
    # at every depth, including each injection of the initial features.
    return operator.masked_fill(adjacency, 0.0)


class _ControlledTrack(TrackCore):
    def __init__(self, graph, mode):
        # Reuse the original parameters, including their initialization order.
        GraphCore.__init__(self, graph.hidden_dim)
        self.initial_residual = graph.initial_residual
        self.readouts = graph.readouts
        self.rule = {"turn": turn_operator, "self_only": _self_operator}[mode]

    def forward(self, h0, adjacency, relations, attention_mask, *, history_attenuation=None):
        if history_attenuation is not None:
            raise ValueError("additional history rules are outside this comparison")
        return super().forward(h0, adjacency, relations, attention_mask, history_attenuation=self.rule)


class GraphModel(SeededTrack):
    """Keep shared modules on their paired random streams and vary only the graph."""

    def __init__(self, seed, mode, deploy=False):
        if mode not in MODES or type(deploy) is not bool:
            raise ValueError("invalid turn graph mode or deployment flag")
        super().__init__(PRODUCT, seed=seed, deploy=deploy)
        self.mode = mode
        if mode == "original":
            self.arm = ORIGINAL
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.random.default_generator.manual_seed(seed * 100000 + 302)
                self.graph_core = nn.ModuleList(MultiDAGLayer(self.graph_width) for _ in range(4)).float()
        elif mode != "speaker":
            self.graph_core = _ControlledTrack(self.graph_core, mode)

    def get_extra_state(self):
        return {**super().get_extra_state(), "turn_graph_schema": "strict_turn_v1", "mode": self.mode}

    def deployment(self):
        deployed = GraphModel(self.seed, self.mode, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = deployed.get_extra_state()
        deployed.load_state_dict(state, strict=True)
        return deployed.eval()


def _synthetic_inputs(seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.tensor([[7, 7, 4, 4, 4], [4, 7, 4, -1, -1], [9, -1, -1, -1, -1]], device=device)
    mask = ids.ge(0)
    inputs = {"speaker_ids_int": ids, "attention_mask": mask, "lengths": mask.sum(1)}
    for field, name in (("text_features", "T"), ("audio_features", "A"), ("visual_features", "V")):
        values = torch.randn(*ids.shape, RAW[name], generator=generator, device="cpu", dtype=torch.float32)
        inputs[field] = values.to(device) * mask[..., None]
    return inputs


def _exact(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


@torch.no_grad()
def probe(seed, device):
    """Lightweight synthetic checks with no training random stream consumption."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        inputs = _synthetic_inputs(seed, device)
        mask = inputs["attention_mask"]
        reference = SeededTrack(PRODUCT, seed=seed).to(device).eval()
        expected = reference(**inputs)
        params = dict(reference.named_parameters())
        training, deployment = {}, {}
        for mode in MODES:
            net = GraphModel(seed, mode).to(device).eval()
            actual = dict(net.named_parameters())
            if mode != "original" and list(params) != list(actual):
                raise ValueError("TrackCore parameter order changed")
            for name, tensor in params.items():
                if mode != "original" or not name.startswith("graph_core."):
                    _exact(actual[name], tensor)
            out = net(**inputs)
            if not torch.isfinite(out.logits_ta).all():
                raise ValueError("nonfinite probe logits")
            _exact(out.logits_ta[~mask], torch.zeros_like(out.logits_ta[~mask]))
            if mode == "speaker":
                _exact(out.h_ta, expected.h_ta)
                _exact(out.logits_ta, expected.logits_ta)
            elif mode == "turn":
                # Strict prefixes of up to two utterances are necessarily uniform.
                _exact(out.h_ta[:, :3], expected.h_ta[:, :3])
                if torch.allclose(out.h_ta[0, 3], expected.h_ta[0, 3]):
                    raise ValueError("unequal strict runs did not change the graph")
            changed = {k: v.clone() for k, v in inputs.items()}
            changed["speaker_ids_int"][0, 4] = 7
            changed["audio_features"][0, 4].neg_()
            _exact(net(**changed).logits_ta[:, :4], out.logits_ta[:, :4])
            deployed = net.deployment()
            _exact(deployed(**inputs).logits_ta, out.logits_ta)
            training[mode] = sum(p.numel() for p in net.parameters())
            deployment[mode] = sum(p.numel() for p in deployed.parameters())
            if hasattr(deployed, "auxiliary_heads") or deployed.mode != mode:
                raise ValueError("incorrect turn graph deployment")
    return {"seed": seed, "modes": list(MODES), "status": "PASS", "synthetic_only": True,
            "training_parameters": training, "deployment_parameters": deployment}
