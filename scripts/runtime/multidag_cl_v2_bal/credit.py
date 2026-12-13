"""Training-only strict-history feedback for the native four-layer P-Track."""

from functools import lru_cache
from hashlib import sha256

import numpy as np
import torch

MODES = ("OFF", "BAL", "REV", "SCALE")


class CreditHold(ValueError):
    """The frozen feedback rule cannot be applied to this batch."""


@lru_cache(maxsize=16)
def coefficients(n):
    """[target, source, depth], with ordered binary64 prefix accumulation."""
    if type(n) is not int or n < 1:
        raise CreditHold("invalid dialogue length")
    identity = np.eye(n, dtype=np.float64)
    prior = identity
    levels = []
    for _ in range(4):
        prior = np.cumsum(prior, axis=0) / np.arange(1, n + 1)[:, None] + .1 * identity
        levels.append(prior)
    result = np.stack(levels, axis=-1)
    result.setflags(write=False)
    return result


@lru_cache(maxsize=256)
def maps(slots):
    if not slots or slots[0] != 0 or set(slots) - {0, 1}:
        raise CreditHold("invalid absolute speaker slots")
    n = len(slots)
    original = np.tril(coefficients(n).transpose(2, 0, 1), k=-1).transpose(1, 2, 0)
    balanced, reverse = np.zeros_like(original), np.zeros_like(original)
    load = [0.] * n
    past = ([], [])
    identity = sha256(bytes(slots))
    for t, slot in enumerate(slots):
        for indices in past:
            order = sorted(indices, key=lambda j: (load[j], j))
            balanced[t, order] = original[t, indices]
            reverse[t, indices[::-1]] = original[t, indices]
            identity.update(np.asarray(order, dtype='<i4').tobytes())
            for j in order:
                energy = 0.
                for value in balanced[t, j]:
                    energy += float(value) * float(value)
                load[j] += energy
        past[slot].append(t)
    for table in (original, balanced, reverse):
        table.setflags(write=False)
    return (original, balanced, reverse), identity.hexdigest()


def speaker_patterns(mask, speakers):
    if mask.shape != speakers.shape or mask.ndim != 2 or mask.dtype != torch.bool or speakers.dtype != torch.int64:
        raise CreditHold("invalid speaker/mask shape or dtype")
    patterns = []
    for valid, ids in zip(mask.tolist(), speakers.tolist()):
        n = sum(valid)
        if n < 1 or valid != [True] * n + [False] * (len(valid) - n):
            raise CreditHold("expected nonempty valid prefixes")
        ordered = tuple(dict.fromkeys(ids[:n]))
        if min(ordered) < 0 or len(ordered) > 2:
            raise CreditHold("expected at most two nonnegative speaker IDs")
        patterns.append(tuple(ordered.index(speaker) for speaker in ids[:n]))
    return patterns


def scale(original, balanced):
    norms = torch.stack((original.double().norm(), balanced.double().norm()))
    a, b = norms.tolist()
    if not np.isfinite([a, b]).all() or (a == 0 and b != 0):
        raise CreditHold("SCALE undefined or nonfinite strict-history norm")
    if b == 0:
        return torch.zeros_like(original)
    normalized = (original.double() / a) * b
    result = normalized.to(original.dtype)
    if not torch.isfinite(result).all():
        raise CreditHold("SCALE result exceeds FP32 range")
    return result


@torch.no_grad()
def history_adjoint(delta, readouts, patterns):
    """Project by relation/depth, then aggregate on time. No [B,L,L,d] tensor."""
    b, width, total = delta.shape
    d = total // 5
    if (b != len(patterns) or total != 5 * d or len(readouts) != 4
            or any(w.shape != (d, 2 * d) or w.device != delta.device or w.dtype != delta.dtype for w in readouts)
            or any(len(slots) > width for slots in patterns)):
        raise CreditHold("invalid native readout or delta interface")
    # Each layer keeps the same input slice and relation as Native TrackCore.
    projections = [delta[..., (layer + 1)*d:(layer + 2)*d] @ weight.detach()
                   for layer, weight in enumerate(readouts)]
    output = []
    for batch, slots in enumerate(patterns):
        n = len(slots)
        tables, identity = maps(slots)
        weights = torch.from_numpy(np.stack(tables).transpose(0, 3, 2, 1).copy()).to(delta)
        assignment = torch.as_tensor(slots, device=delta.device)
        same = assignment[:, None] == assignment[None, :]
        strict = delta.new_zeros((3, n, d))
        for layer, proj in enumerate(projections):
            own = weights[:, layer] * same
            other = weights[:, layer] * ~same
            strict += own @ proj[batch, :n, :d] + other @ proj[batch, :n, d:]
        output.append((strict, identity))
    return output


def concentration(tensor):
    energy = tensor.double().square().sum(-1)
    total = float(energy.sum())
    if total == 0:
        return {"norm": 0., "first_share": None, "D": None}
    share = energy / total
    return {"norm": total ** .5, "first_share": float(share[0]), "D": float(share.square().sum()) * len(energy)}


def cosine(left, right, left_norm, right_norm):
    return float((left.double() * right.double()).sum()) / (left_norm * right_norm) if left_norm and right_norm else None


class Feedback:
    """One train forward, one upstream delta, one native x adjoint, one removal scope."""

    def __init__(self, mode):
        if mode not in MODES[1:]:
            raise CreditHold("only active modes install feedback")
        self.mode = mode
        self.handles = []
        self.deltas = None
        self.rows = None

    def attach(self, out, speakers, readouts):
        x, u = out.layer_states[0], out.h_ta
        if (self.handles or self.deltas is not None or x.ndim != 3 or x.shape[:2] != out.mask.shape
                or u.shape != (*x.shape[:2], 5*x.shape[-1]) or x.device != u.device
                or x.dtype != torch.float32 or u.dtype != x.dtype or not (x.requires_grad and u.requires_grad)):
            raise CreditHold("invalid or repeated native training forward")
        self.patterns = speaker_patterns(out.mask, speakers)

        @torch.no_grad()
        def upstream(delta):
            if (self.deltas is not None or delta.shape != u.shape or delta.device != u.device
                    or delta.dtype != u.dtype or not torch.isfinite(delta).all()):
                raise CreditHold("invalid or repeated h_ta adjoint")
            self.deltas = history_adjoint(delta.detach(), readouts, self.patterns)
            return delta

        @torch.no_grad()
        def correct(native):
            if (self.deltas is None or self.rows is not None or native.shape != x.shape
                    or native.device != x.device or native.dtype != x.dtype or not torch.isfinite(native).all()):
                raise CreditHold("native x adjoint arrived out of order or is invalid")
            rows = []
            corrected = native.clone()
            for b, (strict, identity) in enumerate(self.deltas):
                if not torch.isfinite(strict).all():
                    raise CreditHold("nonfinite strict-history feedback")
                original, balanced, reverse = strict.unbind()
                selected = {"BAL": balanced, "REV": reverse}.get(self.mode)
                if self.mode == "SCALE":
                    selected = scale(original, balanced)
                n = len(original)
                change = (selected - original).detach()
                incoming = native[b, :n]
                corrected[b, :n] += change
                summaries = {key: concentration(g) for key, g in zip(("original", "bal", "rev", "selected"),
                                                                       (original, balanced, reverse, selected))}
                a, c = float(incoming.double().norm()), float(change.double().norm())
                norm0, normb, norms = (summaries[k]["norm"] for k in ("original", "bal", "selected"))
                scale_error = abs(norms - normb) if self.mode == "SCALE" else None
                scale_cosine = cosine(original, selected, norm0, norms) if self.mode == "SCALE" else None
                if self.mode == "SCALE" and (scale_error > 1e-6 + 1e-5*normb
                                              or scale_cosine is not None and abs(scale_cosine - 1) > 1e-5):
                    raise CreditHold("SCALE violates the same-point norm or direction constraint")
                rows.append({"n": n, "map_sha256": identity, **summaries,
                             "bal_rev_distance": float((balanced.double() - reverse.double()).norm()),
                             "original_selected_dot": float((original.double() * selected.double()).sum()),
                             "scale_ratio": normb / norm0 if norm0 else None,
                             "scale_norm_error": scale_error, "scale_direction_cosine": scale_cosine,
                             "native_x_norm": a, "correction_norm": c,
                             "relative_correction": c / a if a else None,
                             "correction_native_cosine": cosine(change, incoming, c, a)})
            if not torch.isfinite(corrected).all():
                raise CreditHold("nonfinite corrected x adjoint")
            self.rows = rows
            return corrected

        self.handles.append(u.register_hook(upstream))
        self.handles.append(x.register_hook(correct))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.deltas = None
