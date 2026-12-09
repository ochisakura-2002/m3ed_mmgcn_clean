"""Two source slots with fixed, strictly past turn bands for V2-R01-R."""

from dataclasses import dataclass

import torch

WIDTH = 384
SUPPORT = 4
BANDS = ((1, 4), (5, 16), (17, 32), (1, None))
RING_SIZE = 32


def speaker_slots(ids, valid):
    first = ids[:, :1]
    other = valid & (ids != first)
    positions = torch.arange(ids.shape[1], device=ids.device)
    second_index = torch.where(other, positions, ids.shape[1]).amin(1, keepdim=True)
    second = ids.gather(1, second_index.clamp_max(ids.shape[1] - 1))
    if (valid & (ids < 0)).any() or (other & (ids != second)).any():
        raise ValueError("expected at most two nonnegative speaker IDs per dialogue")
    return other.long()


def _relation_rows(sums, counts, mass, current):
    rows = torch.cat((sums, counts.to(sums.dtype)), dim=-1) / mass[..., None, None]
    # Scope of current is the same for all four temporal bands.
    by_relation = torch.where(current[..., None, None, None].bool(), rows.flip(-2), rows)
    return by_relation.flatten(-2).float()


def history_rows(evidence, support, slots, valid):
    """Return [B,L,4,776] as four exclusive prefix differences."""
    turns = torch.arange(evidence.shape[1], device=evidence.device)
    live = valid[..., None] & (slots[..., None] == torch.arange(2, device=evidence.device))
    evidence_rows = evidence[..., None, :].masked_fill(~live[..., None], 0)
    support_rows = support[..., None, :] & live[..., None]
    evidence_prefix = torch.cat((evidence_rows.new_zeros(evidence_rows[:, :1].shape),
                                 evidence_rows.cumsum(1, dtype=torch.float64)), dim=1)
    support_prefix = torch.cat((torch.zeros_like(support_rows[:, :1]),
                                support_rows.cumsum(1, dtype=torch.int64)), dim=1)
    high = torch.stack([(turns + 1 - low).clamp_min(0) for low, _ in BANDS], dim=-1)
    low = torch.stack([(turns - end).clamp_min(0) if end is not None else torch.zeros_like(turns)
                       for _, end in BANDS], dim=-1)
    result = _relation_rows(evidence_prefix[:, high] - evidence_prefix[:, low],
                            support_prefix[:, high] - support_prefix[:, low],
                            (high - low).clamp_min(1), slots)
    return result.masked_fill(~valid[..., None, None], 0)


@dataclass(frozen=True)
class HistoryState:
    ring: torch.Tensor
    supports: torch.Tensor
    slots: torch.Tensor
    sums: torch.Tensor
    counts: torch.Tensor
    turns: int = 0
    speaker_ids: tuple = ()

    @classmethod
    def empty(cls, device):
        return cls(torch.zeros(RING_SIZE, WIDTH, dtype=torch.float32, device=device),
                   torch.zeros(RING_SIZE, SUPPORT, dtype=torch.bool, device=device),
                   torch.zeros(RING_SIZE, dtype=torch.int8, device=device),
                   torch.zeros(4, 2, WIDTH, dtype=torch.float64, device=device),
                   torch.zeros(4, 2, SUPPORT, dtype=torch.int64, device=device))

    @property
    def payload_bytes(self):
        return 24 + sum(x.numel() * x.element_size() for x in
                        (self.ring, self.supports, self.slots, self.sums, self.counts))

    def bind(self, speaker_id):
        if type(speaker_id) is not int or not 0 <= speaker_id < 2**63:
            raise ValueError("speaker ID must fit nonnegative int64")
        ids = self.speaker_ids if speaker_id in self.speaker_ids else (*self.speaker_ids, speaker_id)
        if len(ids) > 2:
            raise ValueError("at most two speakers per dialogue")
        return ids.index(speaker_id), ids

    def read(self, slot):
        mass = self.counts.new_tensor([
            max(1, (min(end, self.turns) if end is not None else self.turns) - low + 1)
            for low, end in BANDS
        ])
        return _relation_rows(self.sums, self.counts, mass, self.counts.new_tensor(slot))

    def advance(self, evidence, support, slot, ids):
        sums, counts = self.sums.clone(), self.counts.clone()
        sums[0, slot] += evidence
        sums[3, slot] += evidence
        counts[0, slot] += support
        counts[3, slot] += support
        # At each boundary the same turn leaves one finite band. Only the
        # retained transitions enter the next band.
        for band, delay in enumerate((4, 16, RING_SIZE)):
            if self.turns < delay:
                continue
            index = (self.turns - delay) % RING_SIZE
            source = torch.arange(2, device=sums.device) == self.slots[index]
            old_values = source[:, None] * self.ring[index]
            old_counts = source[:, None] & self.supports[index]
            old_counts = old_counts.to(counts.dtype)
            sums[band] -= old_values
            counts[band] -= old_counts
            if band < 2:
                sums[band + 1] += old_values
                counts[band + 1] += old_counts
        ring, supports, slots = self.ring.clone(), self.supports.clone(), self.slots.clone()
        index = self.turns % RING_SIZE
        ring[index], supports[index], slots[index] = evidence, support, slot
        return HistoryState(ring, supports, slots, sums, counts, self.turns + 1, ids)
