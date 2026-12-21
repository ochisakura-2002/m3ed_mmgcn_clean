"""Training-only class separation on current, pre-propagation fusion vectors."""

import math

import torch
from torch.nn import functional as F

from .spec import NEUTRAL_FACTOR, TEMPERATURE

_NEUTRAL = {6: 2, 7: 0}  # IEMOCAP, MELD


def separation(current, labels, valid, mode, classes):
    """Return the unweighted loss and per-class counts before/after anchor filtering."""
    if mode not in ("prototype", "joint", "contrast", "neutral"):
        raise ValueError("invalid separation mode")
    if classes not in _NEUTRAL:
        raise ValueError("expected 6 IEMOCAP or 7 MELD classes")
    if (current.ndim != 3 or labels.shape != current.shape[:2] or valid.shape != labels.shape
            or labels.dtype != torch.long or valid.dtype != torch.bool):
        raise ValueError("expected [B,T,D] features and matching [B,T] long labels and bool mask")

    batch, turns, _ = current.shape
    dialogue, turn = valid.nonzero(as_tuple=True)
    y = labels[dialogue, turn]
    member = y[:, None] == torch.arange(classes, device=y.device)
    # support[b,c,j] excludes *all* utterances from dialogue b before any averaging.
    outside = torch.arange(batch, device=y.device)[:, None] != dialogue
    support = outside[:, None, :] & member.T
    available = support.any(-1)
    eligible = (member & available[dialogue]).any(-1) & (available.sum(-1)[dialogue] > 1)
    counts, kept = torch.stack((member.sum(0), (member & eligible[:, None]).sum(0))).tolist()
    if sum(counts) != y.numel():
        raise ValueError("valid utterance has an out-of-range label")
    stats = {"valid": counts, "eligible": kept}
    if not sum(kept):
        return current[:0].sum(), stats

    x = current.flatten(0, 1).index_select(0, dialogue * turns + turn)
    z = F.normalize(x, dim=-1)
    indices = eligible.nonzero().flatten()
    anchors = z.index_select(0, indices)
    rows = dialogue[indices]
    if mode in ("prototype", "joint"):
        # Only anchors receive gradients. A missing class contributes no logit.
        means = (support.to(z.dtype) @ z.detach()) / support.sum(-1, keepdim=True).clamp_min(1)
        centers = F.normalize(means, dim=-1)
        scores = torch.bmm(centers[rows], anchors.unsqueeze(-1)).squeeze(-1) / TEMPERATURE
        allowed = available[rows]
        positive = member[indices]
    else:
        scores = (anchors @ z.T) / TEMPERATURE
        allowed = outside[rows]
        positive = allowed & (y[indices, None] == y)
        if mode == "neutral":
            neutral = y == _NEUTRAL[classes]
            weighted = allowed & ~neutral[indices, None] & neutral
            scores = scores + weighted.to(scores.dtype) * math.log(NEUTRAL_FACTOR)

    # A single class target for prototype CE, or all cross-dialogue positives for SupCon.
    log_prob = F.log_softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
    per_anchor = -log_prob.masked_fill(~positive, 0).sum(-1) / positive.sum(-1)
    return per_anchor.mean(), stats
