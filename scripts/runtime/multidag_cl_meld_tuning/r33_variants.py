"""R33 MELD-only training criterion and visibility-conditioned speaker changes."""

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import FACTOR
from scripts.runtime.multidag_cl_paper_validation import ablation
from scripts.runtime.multidag_cl_role_decoder.model import _latest
from scripts.runtime.multidag_cl_seed_study import models
from . import variants


def _settings(hp):
    scales = tuple(hp[k] for k in ("v_none", "v_single", "v_both"))
    if any(type(x) not in (float, int) or x not in (0, .25, .5, .75, 1., 1.25, 1.5) for x in scales):
        raise ValueError("invalid R33 visibility scales")
    aux, balance = hp["neutral_aux"], hp["balance"]
    if (type(aux) not in (float, int) or aux not in (0, .05, .10, .20, .40, .80)
            or type(balance) is not int or balance not in (0, 1) or (balance and aux == 0)
            or hp["beta"] != .3 or hp["mix"] != 0):
        raise ValueError("invalid R33 W30 or neutral loss settings")
    return tuple(float(x) for x in scales)


class _VisibilityMeld(ablation._Meld):
    """Rescale the whole post-tanh correction. Keep all original modality masks."""

    def __init__(self, seed, scales, *, deploy=False):
        super().__init__(seed, deploy=deploy)
        self._configure("shared")
        self.scales = scales

    def _new_deployment(self):
        return type(self)(self.seed, self.scales, deploy=True)

    def _source(self, node, factors, speakers, visible, mask):
        # The original SpeakerChange already masks individual differences. Look
        # up the very same turn, even when that turn has no visual observation.
        source = _latest(speakers, mask)[:, :, 0]
        current = visible[..., 1]
        previous = (source & current[:, None, :]).any(-1)
        none, single, both = self.scales
        scale = torch.where(previous ^ current, single, torch.where(current, both, none))
        scale = scale.masked_fill(~source.any(-1), 0.)
        shift = self.change(factors, speakers, visible, mask) * scale[..., None]
        if self.deploy or not self.training:
            shift = 0.5 * shift
        return torch.cat((node[..., :-FACTOR], node[..., -FACTOR:] + shift), -1)


def build(seed, hp):
    if type(seed) is not int or seed not in models.SEEDS:
        raise ValueError("expected a registered MELD seed")
    scales = _settings(hp)
    if scales == (1., 1., 1.):
        return variants.build(seed, 0)
    return _VisibilityMeld(seed, scales)


def objective(model, args, labels, index, hp, counts):
    """Add a masked neutral vs other CE in both views without adding a head."""
    scales = _settings(hp)
    if getattr(model, "scales", (1., 1., 1.)) != scales:
        raise ValueError("R33 model and visibility recipe disagree")
    strength = hp["neutral_aux"]
    if not strength:
        return variants.objective(model, args, labels, index, .30, counts)

    def auxiliary(logits, targets):
        # Exact group probabilities under the seven-way softmax, in log space.
        grouped = torch.stack((logits[:, 0], torch.logsumexp(logits[:, 1:], dim=1)), dim=1)
        weight = None
        if hp["balance"]:
            # Relative inverse Train frequencies. Normalize by the weight sum
            # of the valid targets, just as in the original weighted main CE.
            freq = (counts[0], sum(counts[1:]))
            weight = logits.new_tensor([1. / max(1, n) for n in freq])
        return strength * F.cross_entropy(grouped, targets.ne(0).long(), weight=weight)

    return variants.weighted_main(model, args, labels, index, .30, counts, extra_term=auxiliary)
