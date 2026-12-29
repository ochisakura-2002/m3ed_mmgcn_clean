"""R34 MELD head and regularization trials, retaining the shared tensor schema."""
from math import log

from torch import nn
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import SQRT2
from scripts.runtime.multidag_cl_paper_validation import ablation
from scripts.runtime.multidag_cl_seed_study import models
from . import variants


def _settings(hp):
    head, smooth, confidence = hp["head"], hp["smooth"], hp["confidence"]
    if (type(head) is not int or head not in range(5)
            or type(smooth) not in (int, float) or smooth not in (0, .01, .03, .05, .08, .12)
            or type(confidence) not in (int, float) or confidence not in (0, .01, .03, .05, .10)
            or hp["beta"] != .30 or hp["mix"] != 0):
        raise ValueError("invalid R34 MELD head or loss settings")
    return head, smooth, confidence


class _ResidualHead(nn.Sequential):
    """Keep the six original layers and add a skip around the second projection."""

    def forward(self, x):
        h = self[1](self[0](x))
        hidden = self[3]((self[2](h) + h) / SQRT2)
        return self[5](self[4](hidden))


class _MeldHead(ablation._Meld):
    def __init__(self, seed, head, *, deploy=False):
        super().__init__(seed, deploy=deploy)
        self._configure("shared")
        self.r34_head = head
        layers = self.classifier
        if head in (1, 2):
            activation = nn.GELU if head == 1 else nn.SiLU
            layers[1], layers[3] = activation(), activation()
        elif head == 3:
            self.classifier = _ResidualHead(*layers)
        elif head == 4:
            # The final dimension belongs to one utterance. No batch, time or padding statistics.
            layers[3] = nn.Sequential(nn.LayerNorm(layers[2].out_features, elementwise_affine=False),
                                      nn.ReLU())
        else:
            raise ValueError("unregistered R34 classifier")

    def _new_deployment(self):
        return type(self)(self.seed, self.r34_head, deploy=True)


def build(seed, hp):
    if type(seed) is not int or seed not in models.SEEDS:
        raise ValueError("expected a registered MELD seed")
    head, _, _ = _settings(hp)
    return _MeldHead(seed, head) if head else variants.build(seed, 0)


def objective(model, args, labels, index, hp, counts):
    """Both training views use the same masked main CE and optional KL to uniform."""
    head, smooth, confidence = _settings(hp)
    if getattr(model, "r34_head", 0) != head:
        raise ValueError("R34 model and classifier recipe disagree")
    if not (smooth or confidence):
        return variants.objective(model, args, labels, index, .30, counts)

    def smoothed(logits, targets, weight):
        # Use the true class weight on the entire smoothed target. Passing weight
        # to cross_entropy would also reweight each class in the uniform part.
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=smooth)
        w = weight[targets]
        return (w * ce).sum() / w.sum()

    def penalty(logits, targets):
        logp = F.log_softmax(logits, dim=-1)
        return confidence * (logp.exp() * (logp + log(logits.size(-1)))).sum(-1).mean()

    return variants.weighted_main(model, args, labels, index, .30, counts,
                                  main_term=smoothed if smooth else None,
                                  extra_term=penalty if confidence else None)
