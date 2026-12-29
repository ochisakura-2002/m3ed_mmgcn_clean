"""R31 MELD-only interventions on the R30 shared model and training criterion."""

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import BLOCKS, SQRT2, interaction_pairs
from scripts.runtime.multidag_cl_paper_validation import ablation
from scripts.runtime.multidag_cl_seed_study import models
from scripts.runtime.multidag_cl_speaker_bridge import training as bridge


class _MixedMeld(ablation._Meld):
    """Keep the R16 state schema. The run configuration carries the mixing fraction."""

    def __init__(self, seed, mix, *, deploy=False):
        super().__init__(seed, deploy=deploy)
        # R18's no_product dispatch routes both training views and inference
        # through _additive_node. Only the pair calculation below changes.
        self._configure("no_product")
        self.mix = mix

    def _new_deployment(self):
        return type(self)(self.seed, self.mix, deploy=True)

    def _additive_node(self, features, dims, visible, mask, speakers, without_change):
        parts, factors = {}, {}
        for i, key in enumerate(BLOCKS):
            x = features[key]
            if x.dtype != torch.float32 or x.shape != (*mask.shape, dims[key]):
                raise TypeError(f"{key} features must be float32 [B,T,{dims[key]}]")
            if not torch.isfinite(x).all() or torch.count_nonzero(x[~mask]):
                raise ValueError(f"{key} features must be finite with exact zero padding")
            parts[key], factors[key] = self.encoders[key](x, visible[..., i])
        product = interaction_pairs(factors, visible, additive=False)
        additive = interaction_pairs(factors, visible, additive=True)
        pairs = {k: (1 - self.mix) * product[k] + self.mix * additive[k] for k in ("TA", "TV")}
        q = self.interaction(torch.cat((pairs["TA"], pairs["TV"]), dim=-1)) / SQRT2
        node = torch.cat((*parts.values(), q), dim=-1)
        if not without_change:
            node = self._source(node, factors, speakers, visible, mask)
        return node, parts, factors, pairs


def build(seed, mix):
    if type(mix) not in (float, int) or mix not in (0, 0.25, 0.5):
        raise ValueError("invalid R31 interaction mix")
    if mix == 0:
        return models.build("shared", True, seed)
    if type(seed) is not int or seed not in models.SEEDS:
        raise ValueError("expected a registered MELD seed")
    return _MixedMeld(seed, mix)


def objective(model, args, labels, index, beta, counts):
    """Weight only the main CE in each view, using the fixed Train histogram."""
    if type(beta) not in (float, int) or beta not in (0, 0.15, 0.30):
        raise ValueError("invalid R31 class exponent")
    if beta == 0:
        return models.objective(model, "shared", args, labels, True, index)
    if isinstance(model, _MixedMeld):
        raise ValueError("R31 does not combine weighting and mixed interactions")
    return weighted_main(model, args, labels, index, beta, counts)


def weighted_main(model, args, labels, index, beta, counts, *, extra_term=None, main_term=None):
    """Shared weighted objective with an optional training loss on each valid view."""
    if (not isinstance(counts, (tuple, list)) or len(counts) != 7
            or any(type(n) is not int or n < 0 for n in counts) or not sum(counts)):
        raise ValueError("expected seven nonnegative Train class counts with positive total")
    weight = torch.tensor([max(n, 1) ** (-beta) for n in counts],
                          device=labels.device, dtype=torch.float32)
    inputs = dict(args, return_current=True)
    # Fork/replay the same dropout stream, in the same order as R19.
    second = bridge._alternate(model, "shared", inputs)
    first = model(**inputs)
    mask = args["mask"]
    av = mask & (args["audio"].ne(0).any(-1) | args["visual"].ne(0).any(-1))

    def term(out):
        logits = out["logits"]
        # Mean reduction for class-index targets divides by sum(weight[labels[mask]]).
        if main_term is None:
            ce = F.cross_entropy(logits[mask], labels[mask], weight=weight)
        else:
            ce = main_term(logits[mask], labels[mask], weight)
        text = F.cross_entropy(out["text_logits"][mask], labels[mask])
        extra = (F.cross_entropy(out["av_logits"][av], labels[av]) if av.any()
                 else 0 * out["av_logits"].sum())
        base = ce + bridge.PLAN["meld"]["auxiliary_weight"] * (text + extra)
        loss = bridge.base.augmented("delta", out, logits, labels, mask, index, base, ce)[0]
        return loss if extra_term is None else loss + extra_term(logits[mask], labels[mask])

    return 0.5 * (term(first) + term(second))
