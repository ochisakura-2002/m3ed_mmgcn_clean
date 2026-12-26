"""R29 controls. Keep the original state schema, losses, views and evaluation strength."""

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import BLOCKS, FACTOR
from models.multidag_cl.graph_core_variants.common import GraphCore, row_operator
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_paper_validation import ablation
from scripts.runtime.multidag_cl_role_decoder.model import _latest
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from scripts.runtime.multidag_cl_source_mass.model import _allocate

MODES = ("joint_same", "joint_adjacent", "last_hop")


def joint_differences(factors, speakers, visible, mask, *, adjacent):
    """Same target and joint endpoint mask for either choice of reference.

    Compute visibility from the original observations, never from a source's
    eligibility as a target. In particular, first turns can still be sources.
    """
    dtype = factors["T"].dtype
    same = _latest(speakers, mask)[:, :, 0].to(dtype)
    previous = _latest(torch.zeros_like(speakers), mask)[:, :, 0].to(dtype)
    observed = visible.to(dtype)
    common = visible & torch.bmm(same, observed).bool() & torch.bmm(previous, observed).bool()
    lookup = previous if adjacent else same
    delta = {}
    for i, key in enumerate(BLOCKS):
        x = factors[key]
        delta[key] = (x - torch.bmm(lookup, x)) * common[..., i:i+1]
    # The local text modulator stays intact. Only the differences are gated.
    text = factors["T"] * visible[..., 2:]
    return torch.cat((delta["T"], delta["A"], delta["V"],
                      text * delta["A"], text * delta["V"]), dim=-1)


class LastHop(GraphCore):
    """Group each incoming edge by its immediate sender, instead of its origin.

    A self-loop has a same-speaker sender. Subtract only the original current
    utterance from the mass calculation. No scaled readout is propagated.
    """

    def __init__(self, original):
        super().__init__(original.hidden_dim)
        self.initial_residual = original.initial_residual
        self.readouts = original.readouts

    def forward(self, h0, *graph_args):
        if len(graph_args) == 2:
            speakers, mask = graph_args
            adjacency = (mask[:, :, None] & mask[:, None, :]).tril(-1)
            relations = SpeakerRelationBuilder.build(speakers, mask)
        else:
            adjacency, relations, mask = graph_args
        mask = self.validate(h0, adjacency, relations, mask)
        if not torch.equal(adjacency, (mask[:, :, None] & mask[:, None, :]).tril(-1)):
            raise ValueError("last-hop control requires full strict prefixes")
        kernel = row_operator(adjacency, mask, self_terms=True)
        own_edges = kernel * relations.same_speaker
        other_edges = kernel * relations.different_speaker
        weights = torch.diag_embed(mask.to(h0.dtype))
        residual = self.initial_residual * weights
        states = []
        for readout in self.readouts:
            own = torch.bmm(own_edges, weights) + residual
            other = torch.bmm(other_edges, weights)
            weights = torch.bmm(kernel, weights) + residual
            masses = torch.stack(((own * adjacency).sum(-1), other.sum(-1)), dim=-1)
            current = weights.diagonal(dim1=1, dim2=2).unsqueeze(-1) * h0
            tracks = _allocate(torch.bmm(own, h0), torch.bmm(other, h0), current, masses)
            states.append(readout(tracks) * mask[..., None])
        return tuple(states)


class _Control:
    def _configure(self, mode, strength=0.5):
        if mode not in MODES or strength != 0.5:
            raise ValueError("expected a registered R29 control at half inference strength")
        super()._configure(mode, strength)
        if mode == "last_hop":
            self.graph_core = LastHop(self.graph_core)
        return self

    def _source(self, node, factors, speakers, visible, mask):
        if self.ablation == "last_hop":
            return super()._source(node, factors, speakers, visible, mask)
        change = joint_differences(factors, speakers, visible, mask,
                                   adjacent=self.ablation == "joint_adjacent")
        shift = torch.tanh(F.linear(change, self.change.weight))
        if self.deploy or not self.training:
            shift = 0.5 * shift
        return torch.cat((node[..., :-FACTOR], node[..., -FACTOR:] + shift), dim=-1)


class _Iemocap(_Control, ablation._Iemocap):
    pass


class _Meld(_Control, ablation._Meld):
    pass


def build(mode, meld, seed):
    if mode not in MODES or type(meld) is not bool or type(seed) is not int or seed not in SEEDS:
        raise ValueError("invalid supplemental control, dataset flag or seed")
    return (_Meld if meld else _Iemocap)(seed)._configure(mode)
