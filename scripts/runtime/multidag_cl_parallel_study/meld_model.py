"""Seven-class MELD product fusion and causal speaker-origin propagation."""

import torch
from torch import nn

from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, BOTTLENECK, FACTOR, PRIVATE, SQRT2, ResidualEncoder, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import row_operator, valid_prefix
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_turn_graph.model import turn_operator

MODES = ("speaker", "turn")
DIMS = {"T": 600, "A": 300, "V": 342}
CLASSES = 7
WIDTH = sum(PRIVATE.values()) + FACTOR


class MultipartyTrack(TrackCore):
    """Gather messages by source identity at each readout, after propagation."""

    def __init__(self, mode, hidden_dim=WIDTH):
        if mode not in MODES:
            raise ValueError("unknown MELD graph mode")
        super().__init__(hidden_dim, initial_residual=0.1)
        self.mode = mode

    def forward(self, h0, speakers, mask):
        relations = SpeakerRelationBuilder.build(speakers, mask)
        adjacency = (mask[:, :, None] & mask[:, None, :]).tril(diagonal=-1)
        kernel = row_operator(adjacency, mask, self_terms=True)
        if self.mode == "turn":
            kernel = turn_operator(kernel, h0, adjacency, relations)

        # At depth l, W_l[t,j] is the contribution of source j before its
        # features are projected. Readouts never feed back into W. Applying
        # the identity mask within the recurrence would lose paths through
        # intermediate speakers and change the original two-person model.
        identity = torch.diag_embed(mask.to(h0.dtype))
        weights = identity
        residual = self.initial_residual * identity
        states = []
        for readout in self.readouts:
            weights = torch.bmm(kernel, weights) + residual
            own = torch.bmm(weights * relations.same_speaker, h0)
            others = torch.bmm(weights * relations.different_speaker, h0)
            states.append(readout(torch.cat((own, others), dim=-1)) * mask[..., None])
        return tuple(states)


class MeldModel(nn.Module):
    """Paired graph variants with the same asymmetric encoders and shared training recipe."""

    def __init__(self, mode, seed=2026):
        super().__init__()
        if mode not in MODES or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid MELD mode or seed")
        self.seed = seed
        # Preserve the caller's random stream and match the IEMOCAP stream
        # partition for the encoders, classifier tail and graph readouts.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            rng = torch.random.default_generator
            rng.manual_seed(seed)
            self.encoders = nn.ModuleDict({
                m: ResidualEncoder(DIMS[m], PRIVATE[m], BOTTLENECK[m]) for m in BLOCKS
            })
            self.interaction = nn.Linear(2 * FACTOR, FACTOR, bias=False)
            first = nn.Linear(5 * WIDTH, 300)
            self.auxiliary_heads = nn.ModuleDict({
                "T": nn.Linear(FACTOR, CLASSES), "AV": nn.Linear(2 * FACTOR, CLASSES),
            })
            rng.manual_seed(seed * 100000 + 303)
            self.classifier = nn.Sequential(first, nn.ReLU(), nn.Linear(300, 300),
                                            nn.ReLU(), nn.Dropout(0.4), nn.Linear(300, CLASSES))
            rng.manual_seed(seed * 100000 + 301)
            self.graph_core = MultipartyTrack(mode)
        self.float()

    @property
    def mode(self):
        return self.graph_core.mode

    def deployment_parameter_count(self):
        return sum(p.numel() for k, p in self.named_parameters() if not k.startswith("auxiliary_heads."))

    def _encode(self, text, audio, visual, mask):
        # Treat all-zero audio and visual rows as unavailable by convention.
        # Text remains visible at every valid utterance, even for all zeros.
        features = {"A": audio, "V": visual, "T": text}
        visible = torch.stack((audio.ne(0).any(-1), visual.ne(0).any(-1), mask), dim=-1)
        visible = visible & mask[..., None]
        parts, factors = {}, {}
        for i, m in enumerate(BLOCKS):
            parts[m], factors[m] = self.encoders[m](features[m], visible[..., i])
        products = interaction_pairs(factors, visible, additive=False)
        q = self.interaction(torch.cat((products["TA"], products["TV"]), dim=-1)) / SQRT2
        h0 = torch.cat((*parts.values(), q), dim=-1)
        return h0, factors["T"], torch.cat((factors["A"], factors["V"]), dim=-1)

    def forward(self, text, audio, visual, speakers, mask, *, return_current=False):
        if mask.dtype != torch.bool or speakers.dtype != torch.int64 or speakers.shape != mask.shape:
            raise TypeError("expected bool mask and int64 speaker IDs of shape [B,T]")
        if len({t.device for t in (text, audio, visual, speakers, mask)}) != 1:
            raise ValueError("all MELD inputs must share a device")
        mask = valid_prefix(mask)
        if torch.any(torch.where(mask, (speakers < 0) | (speakers > 8), speakers != -1)):
            raise ValueError("speaker IDs must be 0..8 on valid utterances and -1 on padding")
        for m, values in (("T", text), ("A", audio), ("V", visual)):
            if values.dtype != torch.float32 or values.shape != (*mask.shape, DIMS[m]):
                raise TypeError(f"{m} features must be float32 [B,T,{DIMS[m]}]")
            if not torch.isfinite(values).all() or torch.count_nonzero(values[~mask]):
                raise ValueError(f"{m} features must be finite with exact zero padding")

        h0, text_factor, av_factor = self._encode(text, audio, visual, mask)
        layers = self.graph_core(h0, speakers, mask)
        valid = mask[..., None]
        return {
            **({"current": h0} if return_current else {}),
            "logits": self.classifier(torch.cat((h0, *layers), dim=-1)) * valid,
            "text_logits": self.auxiliary_heads["T"](text_factor) * valid,
            "av_logits": self.auxiliary_heads["AV"](av_factor) * valid,
        }


def _synthetic(seed, device):
    speakers = torch.tensor([[7, 7, 1, 5, 1, 8], [2, 8, 0, -1, -1, -1],
                             [5, -1, -1, -1, -1, -1]], device=device)
    mask = speakers.ge(0)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    values = [torch.randn(*mask.shape, DIMS[m], generator=rng, device="cpu",
                          dtype=torch.float32).to(device) * mask[..., None] for m in ("T", "A", "V")]
    values[1][0, 1].zero_()
    values[2][0, 2].zero_()
    return (*values, speakers, mask)


@torch.no_grad()
def probe(device):
    """Exercise both graphs on padded multiparty conversations without real features."""
    device = torch.device(device)
    inputs = _synthetic(2026, device)
    text, audio, visual, speakers, mask = inputs
    renamed = torch.where(mask, 8 - speakers, -1)
    modified = [x.clone() for x in inputs]
    modified[0][0, 4:].neg_()
    modified[3][0, 4:] = 3
    base = MeldModel("speaker").to(device).eval()
    candidate = MeldModel("turn").to(device).eval()
    expected = dict(base.named_parameters())
    actual = dict(candidate.named_parameters())
    if list(expected) != list(actual) or any(not torch.equal(expected[k], actual[k]) for k in expected):
        raise ValueError("unpaired MELD initialization")
    results = []
    for model in (base, candidate):
        out = model(*inputs)
        permuted = model(text, audio, visual, renamed, mask)
        perturbed = model(*modified)
        for k, values in out.items():
            if values.shape != (*mask.shape, CLASSES) or not torch.isfinite(values).all() or values[~mask].any():
                raise ValueError("invalid synthetic MELD outputs")
            torch.testing.assert_close(values, permuted[k], rtol=0, atol=0)
            torch.testing.assert_close(values[:, :4], perturbed[k][:, :4], rtol=0, atol=0)
        results.append(out["logits"])
    torch.testing.assert_close(results[0][:, :3], results[1][:, :3], rtol=0, atol=0)
    if torch.allclose(*results):
        raise ValueError("unequal strict runs should distinguish the two kernels")
    return {"status": "PASS", "synthetic_only": True, "modes": list(MODES),
            "training_parameters": sum(p.numel() for p in base.parameters()),
            "deployment_parameters": base.deployment_parameter_count()}
