"""R49 fixed-weight, evaluation-only S/M diagnostics on verified Dev batches.

The caller binds each selected full best.pt to the historical run and checks
P0 scores before scheduling P1 or P2. Nothing here opens files or uses labels.
Only fresh inference instances are constructed. No source edits or hooks.
"""

import torch

from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_paper_validation import ablation, training
from scripts.runtime.multidag_cl_seed_study import models

_ARM = {"S": "no_prototype", "M": "adjacent_matched"}
_TYPES = {
    "iemocap": {"S": ablation._Iemocap, "M": models._MatchedIemocap},
    "meld": {"S": ablation._Meld, "M": models._MatchedMeld},
}
_INPUTS = {
    "iemocap": {"text_features", "audio_features", "visual_features",
                "speaker_ids_int", "lengths", "attention_mask"},
    "meld": {"text", "audio", "visual", "speakers", "mask"},
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _identity(net):
    ds, rule = next(((d, r) for d, types in _TYPES.items()
                     for r, cls in types.items() if type(net) is cls), (None, None))
    _require(ds and net.deploy and net.strength == .5 and net.mode == "shared"
             and net.ablation == _ARM[rule] and not any(m.training for m in net.modules())
             and not any(p.requires_grad for p in net.parameters()), "expected frozen S/M deployment")
    return ds, rule


def build(ds, rule, seed, state, device):
    """Strict full-checkpoint load, then the same deployment path as historical replay."""
    _require(ds in _TYPES and rule in _ARM, "unregistered dataset or reference")
    full = models.build(_ARM[rule], ds == "meld", seed)
    expected = full.state_dict()
    _require(state.keys() == expected.keys(), "expected complete selected training state")
    for key, item in expected.items():
        value = state[key]
        if torch.is_tensor(item):
            _require(torch.is_tensor(value) and item.dtype == value.dtype
                     and item.shape == value.shape and torch.isfinite(value).all(),
                     f"invalid selected tensor: {key}")
        else:
            _require(item == value, f"selected metadata mismatch: {key}")
    full.load_state_dict(state, strict=True)
    net = full.eval().deployment().requires_grad_(False).to(device)
    _require(_identity(net) == (ds, rule), "native configuration mismatch")
    return net


def _copy(net, cls, arm):
    """New eval instance. Both arms have exactly the shared deployment schema."""
    other = cls(net.seed, deploy=True)._configure(arm)
    other.to(next(net.parameters()).device)
    other.load_state_dict(net.state_dict(), strict=True)
    return other.requires_grad_(False).eval()


def _inputs(ds, args):
    _require(set(args) == _INPUTS[ds], "expected unmodified Dev model inputs only")
    mel = ds == "meld"
    mask = args["mask" if mel else "attention_mask"]
    speakers = args["speakers" if mel else "speaker_ids_int"]
    _require(mask.dtype == torch.bool and speakers.dtype == torch.long
             and speakers.shape == mask.shape, "bad speaker or mask tensor")
    return speakers, valid_prefix(mask)


def _forward(net, ds, args, mask):
    z = training.logits(net(**args))
    _require(z.shape == (*mask.shape, 7 if ds == "meld" else 6)
             and z.dtype == torch.float32 and torch.isfinite(z).all(), "invalid Dev logits")
    return z


def _scores(net, batches):
    ds, _ = _identity(net)
    output = []
    for args in batches:
        _, mask = _inputs(ds, args)
        output.extend(_forward(net, ds, args, mask)[mask].cpu().tolist())
    _require(output, "empty Dev batches")
    return output


@torch.no_grad()
def native(model, batches):
    """P0 only. No construction or execution of the opposite lookup."""
    return _scores(model, batches)


@torch.no_grad()
def cross(model, batches):
    """P1. One forward per original batch, using the other registered lookup."""
    ds, rule = _identity(model)
    other = "M" if rule == "S" else "S"
    twin = _copy(model, _TYPES[ds][other], _ARM[other])
    return _scores(twin, batches)


class _Independent:
    """Private P2 evaluator. Dispatch at the row-local, pre-graph correction only."""

    def _source(self, node, factors, speakers, visible, mask):
        # Both functions consume the SAME factors, weights and visibility.
        # _MatchedSource adds the matched eligibility gate to _Controls.
        # Its zero speaker IDs are local to the change lookup. Both functions
        # use SpeakerChange and its two-endpoint checks with no backfill.
        args = (node, factors, speakers, visible, mask)
        s = ablation._Controls._source(self, *args)
        m = super()._source(*args)
        return torch.where(self.use_m[..., None], m, s)

    def run(self, ds, args, mask, rule, target):
        # The selector is freshly constructed for every graph pass, never
        # applied to an earlier pass's hidden states or predictions.
        self.use_m = target if rule == "S" else ~target
        try:
            return _forward(self, ds, args, mask)
        finally:
            del self.use_m


class _IndependentIemocap(_Independent, models._MatchedIemocap):
    pass


class _IndependentMeld(_Independent, models._MatchedMeld):
    pass


def _targets(speakers, mask):
    same = speakers[:, :, None] == speakers[:, None, :]
    has_self = (same & mask[:, None, :]).tril(-1).any(-1)
    switched = torch.zeros_like(mask)
    switched[:, 1:] = speakers[:, 1:] != speakers[:, :-1]
    return mask & switched & has_self


@torch.no_grad()
def local(model, batches, native_scores, *, audit=None):
    """P2 stitched diagnostic. One independent intervention per dialogue per pass.

    Original batch membership, order and padding are unchanged. Graph operations
    are per dialogue. For each batch, rerun a sampled target with that target
    alone changed in the entire batch, requiring exactly identical logits.
    """
    ds, rule = _identity(model)
    cls = _IndependentMeld if ds == "meld" else _IndependentIemocap
    probe = _copy(model, cls, _ARM[rule])
    original = torch.as_tensor(native_scores, dtype=torch.float32, device="cpu")
    _require(original.ndim == 2 and original.shape[1] == (7 if ds == "meld" else 6)
             and original.numel() and torch.isfinite(original).all(), "invalid P0 scores")
    result = []
    total = passes = checks = 0
    for args in batches:
        speakers, mask = _inputs(ds, args)
        n = mask.sum().item()
        base = original[len(result):len(result) + n].to(mask.device)
        _require(len(base) == n, "P0 batch size mismatch")
        native_batch = base.new_zeros((*mask.shape, base.shape[1]))
        native_batch[mask] = base
        stitched = native_batch.clone()
        needed = _targets(speakers, mask)
        order = needed.long().cumsum(1)
        seen = torch.zeros_like(mask)
        for rank in range(1, int(order.max()) + 1):
            chosen = needed & order.eq(rank)
            _require(not (seen & chosen).any() and chosen.sum(1).max() == 1,
                     "P2 targets overlap within a dialogue")
            z = probe.run(ds, args, mask, rule, chosen)
            # All untouched dialogues and all target prefixes stay native.
            before = mask & chosen.long().cumsum(1).eq(0)
            _require(torch.equal(z[before], native_batch[before]),
                     "P2 changed an untouched prefix or dialogue")
            if rank == 1:
                i, j = chosen.nonzero()[0].tolist()
                one = torch.zeros_like(mask)
                one[i, j] = True
                check = probe.run(ds, args, mask, rule, one)
                _require(torch.equal(check[i], z[i]), "P2 individual replay mismatch")
                checks += 1
            stitched[chosen] = z[chosen]
            seen |= chosen
            passes += 1
        _require(torch.equal(seen, needed), "P2 coverage mismatch")
        total += int(seen.sum())
        result.extend(stitched[mask].cpu().tolist())
    _require(len(result) == len(original), "Dev size mismatch")
    if audit is not None:
        audit.update(targets=total, batch_passes=passes, individual_checks=checks,
                     prefix_check="exact", at_most_one_target_per_dialogue=True,
                     stitched_diagnostic=True)
    return result
