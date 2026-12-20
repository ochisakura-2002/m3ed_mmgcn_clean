"""Training-only pairwise loss for changes in a speaker's annotated emotion."""

import torch
from torch.nn import functional as F


def transition_penalty(logits, labels, speakers, mask):
    """Return the batch-normalized loss and unnormalized diagnostics.

    Each row is an independent dialogue. Only the most recent valid earlier
    utterance by the current speaker can supply the previous class. Its label
    is used only to select a competitor in the *current* classification scores.
    """
    if logits.ndim != 3 or logits.size(-1) != 6 or min(logits.shape[:2]) == 0:
        raise ValueError("expected nonempty logits [batch, length, 6]")
    if any(x.shape != logits.shape[:2] or x.device != logits.device for x in (labels, speakers, mask)):
        raise ValueError("labels, speakers and mask must match logits batch, length and device")
    if (logits.dtype != torch.float32 or labels.dtype != torch.long
            or speakers.dtype != torch.long or mask.dtype != torch.bool):
        raise TypeError("expected float32 logits, int64 labels and speakers, and a boolean mask")
    if torch.any(mask & ((labels < 0) | (labels >= 6) | (speakers < 0))):
        raise ValueError("invalid active label or speaker")

    position = torch.arange(logits.size(1), device=logits.device)
    earlier = position[None, :] < position[:, None]
    same = speakers[:, :, None] == speakers[:, None, :]
    eligible = earlier & same & mask[:, None, :]
    previous = torch.where(eligible, position, -1).amax(dim=-1)
    target = labels.masked_fill(~mask, 0)
    old = target.gather(1, previous.clamp_min(0))
    changed = mask & (previous >= 0) & (target != old)

    # Mask before computing differences so that padded scores never enter
    # the nonlinear term. The zero-support path still has a gradient of zero.
    scores = logits.masked_fill(~changed[..., None], 0.0)
    pair = scores.gather(2, torch.stack((old, target), dim=-1))
    gap = pair[..., 0] - pair[..., 1]
    total = F.softplus(gap).masked_fill(~changed, 0.0).sum()
    penalty = total / mask.sum().clamp_min(1)
    stats = {"support": int(changed.sum().item()), "sum": float(total.detach().item()),
             "previous_wins": int((changed & (gap >= 0)).sum().item())}
    return penalty, stats
