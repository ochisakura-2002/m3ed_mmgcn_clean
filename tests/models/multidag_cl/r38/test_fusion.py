"""Synthetic filter decisions, recipe identities and isolation across seeds."""
import pytest
import torch

from scripts.runtime.multidag_cl_r38 import fusion
from scripts.workflows.benchmarks.run_merc_r38 import _gate_audit


def _p(rows):
    a = torch.tensor([x+[.01]*(7-len(x)) for x in rows], dtype=torch.float64)
    return a/a.sum(1, keepdim=True)


def test_rescue_needs_two_witnesses_and_a_close_unambiguous_runner_up():
    base = _p([[.40, .31], [.40, .29], [.40, .31], [.40, .31], [.40, .31, .32],
               [.40, .31, .31], [.31, .40], [.40, .31]])
    donor = _p([[.25, .55]]*8)
    witness = donor.clone()
    witness[2] = base[2]
    donor[3] = base[3]
    actual = fusion.rescue(base, donor, witness)
    assert actual.argmax(1).tolist() == [1, 0, 0, 0, 0, 0, 1, 1]
    assert torch.equal(actual[1:7], base[1:7])
    audit = _gate_audit({("multi_safe", 42): actual, ("multi", 42): base},
                        torch.tensor([1, 1, 1, 1, 0, 0, 1, 0]), "enhanced")[0]
    assert audit["switched"] == 2 and audit["corrected"] == audit["broken"] == 1
    assert audit["surprise_recovered"] == audit["false_alarms_added"] == audit["other_correct_lost_to_surprise"] == 1


def test_local_vote_is_not_an_unconditional_surprise_boost():
    base, short = _p([[.4, .15, .35]]*2), _p([[.1, .25, .5]]*2)
    p = {m: base for m in fusion.OLD}
    p.update(prefix=short, focus=short, current=short.clone())
    p["current"][1] = base[1]
    new = fusion.zero(p)
    assert torch.equal(new["dual_rescue"], base)
    assert new["local_vote"].argmax(1).tolist() == [2, 0]
    geo = (short**(25/85))*(base**(60/85))
    assert torch.allclose(new["log_text"], .85*geo/geo.sum(1, keepdim=True)+.15*base)


def test_fixed_mixtures_and_same_seed_only():
    rng = torch.Generator().manual_seed(7)

    def scores():
        return torch.randn(10, 7, generator=rng, dtype=torch.float64)

    old = {(m, s): scores().softmax(1) for s in (42, 100) for m in fusion.OLD}
    records = {(m, s): {"best": scores(), "last": scores()} for s in (42, 100) for m in fusion.text.MODES}
    p = fusion.panel(old, "best", "enhanced", records)
    assert len(p) == (len(fusion.REFS)+1+11)*2
    fixed = .25*old["prefix", 42] + .15*old["shared", 42]
    z = {m: records[m, 42]["best"].softmax(1) for m in fusion.text.MODES}
    for m in z:
        assert torch.allclose(p["swap_"+m, 42], fixed+.6*z[m])
        assert torch.allclose(p["pair_"+m, 42], fixed+.3*old["long192", 42]+.3*z[m])
    assert torch.allclose(p["multi", 42], fixed+.3*old["long192", 42]+.1*sum(z.values()))
    records["target_first", 100]["best"].zero_()
    old["b_dual", 100].fill_(1/7)
    repeated = fusion.panel(old, "best", "enhanced", records)
    for m in fusion.ADDED:
        assert torch.equal(p[m, 42], repeated[m, 42])
    with pytest.raises(ValueError):
        fusion.panel(old, "best", "zero", records)
    with pytest.raises(ValueError):
        fusion.panel(old, "best", "enhanced", {})
    records["target_first", 100]["last"][0, 0] = torch.nan
    with pytest.raises(ValueError):
        fusion.panel(old, "last", "enhanced", records)
