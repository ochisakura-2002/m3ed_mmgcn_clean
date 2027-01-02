"""R38 decision rules use only same-seed probabilities. No label or Dev-fitted parameter."""
import torch

from scripts.runtime.multidag_cl_r3_screen.evidence import require
from . import text

REFS = ("b_long", "b_dual", "mix_a")
OLD = (*REFS, "current", "prefix", "focus", "long192", "shared", "mix_b", "a_long")
ZERO = ("dual_rescue", "local_vote", "log_text")
ADDED = (*text.MODES, *("swap_"+m for m in text.MODES), *("pair_"+m for m in text.MODES),
         "multi", "multi_safe")
PRIMARY = "multi_safe"
MIN_RATIO = .75
S = 1


def _close(base, vote):
    """A different first choice must be the unambiguous runner-up, close to the winner."""
    best, winner = base.max(1)
    rival = base.gather(1, vote[:, None]).squeeze(1)
    other = base.clone()
    other.scatter_(1, winner[:, None], -1.)
    other.scatter_(1, vote[:, None], -1.)
    return (winner != vote) & (rival >= MIN_RATIO*best) & (rival > other.amax(1))


def rescue(base, donor, witness):
    vote = donor.argmax(1)
    accept = (vote == S) & (witness.argmax(1) == S) & _close(base, vote)
    return torch.where(accept[:, None], donor, base)


def zero(p):
    base, dual, a = (p[m] for m in REFS)
    # General control: all three shorter views must vote for the same runner-up.
    vote = p["focus"].argmax(1)
    agree = (p["prefix"].argmax(1) == vote) & (p["current"].argmax(1) == vote)
    local = (p["current"] + p["prefix"] + p["focus"])/3
    # Log pool only the text experts, then mix the unchanged shared probabilities.
    floor = torch.finfo(base.dtype).tiny
    logs = sum(w*p[m].clamp_min(floor).log() for m, w in (("prefix", 25), ("long192", 60)))
    return dict(dual_rescue=rescue(base, dual, a),
                local_vote=torch.where((agree & _close(base, vote))[:, None], local, base),
                log_text=(85*(logs/85).softmax(1) + 15*p["shared"])/100)


def enhanced(p, new):
    """Matched swaps, paired mixtures, and a fixed joint candidate with a gate ablation."""
    fixed = 25*p["prefix"] + 15*p["shared"]
    result = dict(new)
    for m in text.MODES:
        result["swap_"+m] = (fixed + 60*new[m])/100
        result["pair_"+m] = (fixed + 30*p["long192"] + 30*new[m])/100
    result["multi"] = (fixed + 30*p["long192"] + sum(10*new[m] for m in text.MODES))/100
    result[PRIMARY] = rescue(result["multi"], p["b_dual"], new["surprise_aux"])
    return result


@torch.no_grad()
def panel(old, endpoint, stage, records=None):
    """Keep historical, zero-fit and new-fit tables separate. Reuse references verbatim."""
    require(endpoint in ("best", "last") and stage in ("history", "zero", "enhanced"), "invalid R38 panel")
    seeds = sorted({s for _, s in old})
    require(seeds and set(old) == {(m, s) for m in OLD for s in seeds}, "missing R38 reference")
    expected = {(m, s) for m in text.MODES for s in seeds} if stage == "enhanced" else set()
    require(set(records or {}) == expected, "incomplete or out-of-order R38 panel")
    out = {}
    for seed in seeds:
        p = {m: old[m, seed] for m in OLD}
        if stage == "history":
            scores = p
        elif stage == "zero":
            scores = zero(p)
        else:
            new = {m: torch.as_tensor(records[m, seed][endpoint], dtype=torch.float64) for m in text.MODES}
            require(all(x.shape == p["b_long"].shape and torch.isfinite(x).all() for x in new.values()),
                    "new text scores invalid")
            scores = enhanced(p, {m: x.softmax(1) for m, x in new.items()})
        out.update({(m, seed): p[m] for m in REFS})
        if stage == "enhanced":
            out["long192", seed] = p["long192"]
        out.update({(m, seed): v for m, v in scores.items()})
    return out
