"""Synthetic logits only. No real MELD inputs or training."""
from math import log
from statistics import mean, stdev

import pytest
import torch

from scripts.runtime.multidag_cl_r35 import analysis as r35
from scripts.runtime.multidag_cl_r36 import analysis as a


def _inputs(stage="fusion", full=False):
    y = torch.arange(1109 if full else 37) % 7
    rnd = torch.Generator().manual_seed(36)
    seeds = r35.SEEDS if full else (42, 100)
    modes = list(r35.TEXT) + (["no_weight", "recent6", "long192"] if stage == "text" else [])
    base = {s: torch.randn(len(y), 7, generator=rnd, dtype=torch.double) for s in seeds}
    chosen = {(m, s): torch.randn(len(y), 7, generator=rnd, dtype=torch.double) for m in modes for s in seeds}
    return chosen, base, y


def _one(rows, **key):
    matches = [r for r in rows if all(r[k] == v for k, v in key.items())]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize("stage", ["fusion", "text"])
def test_controls_identical_to_r35_and_candidates_independent(stage):
    chosen, base, y = _inputs(stage)
    original = {k: z for k, z in chosen.items() if k[0] in r35.TEXT}
    control = r35.tables(original, base, y, tiny=True)
    result = a.tables(chosen, base, y, stage=stage, tiny=True)
    assert len(result) == 9
    assert all(rows and all(set(r) == set(rows[0]) for r in rows) for rows in result.values())
    assert all(not ({"logits", "labels", "utterance_id", "dialogue_id", "prediction"} & set(rows[0]))
               for rows in result.values())
    modes = {r["mode"] for r in result["summary.csv"]}
    for seed in base:
        probabilities = {m: z.softmax(1) for (m, s), z in chosen.items() if s == seed}
        p, q, f = (probabilities[k] for k in r35.TEXT)
        b = base[seed].softmax(1)
        if stage == "fusion":
            expected = dict(mix_a=.10*p+.25*q+.50*f+.15*b, mix_b=.25*q+.60*f+.15*b, mix_c=.25*q+.50*f+.25*b)
        else:
            expected = {m: probabilities[m] for m in ("no_weight", "recent6", "long192")}
        assert modes == (set(expected) | {"focus", "shared", r35.MAIN}
                         | ({"text_ensemble"} if stage == "fusion" else set()))
        for mode in modes - set(expected):
            old = _one(control["per_seed.csv"], mode=mode, seed=seed)
            new = _one(result["per_seed.csv"], mode=mode, seed=seed)
            assert all(old[k] == new[k] for k in (*r35.METRICS, "correct", "n"))
        for mode, values in expected.items():
            key = dict(seed=seed, mode=mode)
            row = _one(result["per_seed.csv"], **key)
            pred = values.argmax(1)
            assert row["dev_ce"] == pytest.approx(-float(values[range(len(y)), y].log().mean()), abs=1e-12)
            assert row["correct"] == int((pred == y).sum())
            counts = [r["count"] for r in result["confusion.csv"] if r["seed"] == seed and r["mode"] == mode]
            assert counts == torch.bincount(7*y + pred, minlength=49).tolist()
            neutral = _one(result["neutral.csv"], **key)
            assert neutral["nonneutral_to_neutral"] == int(((y != 0) & (pred == 0)).sum())
            assert neutral["neutral_correct"] + neutral["nonneutral_correct"] == row["correct"]
            for ref, old in (("focus", f.argmax(1)), (r35.MAIN, (p+q+f+b).argmax(1))):
                rec = _one(result["transitions.csv"], **key, reference=ref)
                assert rec["wrong_to_correct"] == int(((old != y) & (pred == y)).sum())
                assert rec["correct_to_wrong"] == int(((old == y) & (pred != y)).sum())
                assert sum(rec[k] for k in ("both_correct", "both_wrong", "wrong_to_correct",
                                             "correct_to_wrong")) == len(y)
                assert rec["nonneutral_to_neutral_errors_added"] - rec["nonneutral_to_neutral_errors_removed"] == (
                    neutral["nonneutral_to_neutral"] - int(((y != 0) & (old == 0)).sum()))


def test_paired_statistics_and_leave_one_out_five_seeds():
    chosen, base, y = _inputs(full=True)
    out = a.tables(chosen, base, y)
    assert len(out["per_seed.csv"]) == 35
    for m, ref in (("mix_a", "focus"), ("mix_b", "mix_a"), ("mix_c", "mix_b"), ("mix_c", r35.MAIN)):
        for metric in r35.METRICS:
            key = dict(mode=m, reference=ref, metric=metric)
            diffs = [_one(out["per_seed.csv"], mode=m, seed=s)[metric]
                     - _one(out["per_seed.csv"], mode=ref, seed=s)[metric] for s in base]
            paired = [_one(out["paired.csv"], seed=s, **key)["delta"] for s in base]
            assert paired == pytest.approx(diffs, abs=1e-12)
            loo = [mean(diffs[:i]+diffs[i+1:]) for i in range(5)]
            group = _one(out["paired.csv"], seed="", **key)
            assert group["mean"] == pytest.approx(mean(diffs), abs=1e-12)
            assert group["sd"] == pytest.approx(stdev(diffs), abs=1e-12)
            assert (group["loo_min"], group["loo_max"]) == pytest.approx((min(loo), max(loo)), abs=1e-12)
            assert group["wins"] == sum(x < 0 if metric == "dev_ce" else x > 0 for x in diffs)
            assert group["wins"] + group["losses"] + group["ties"] == len(base)


def test_zero_weight_exclusion_and_extreme_logits():
    chosen, base, y = _inputs()
    for z in (*chosen.values(), *base.values()):
        z.zero_().scatter_(1, y[:, None], -10000.)
    before = a.tables(chosen, base, y, tiny=True)
    chosen["current", 42].mul_(-1)
    after = a.tables(chosen, base, y, tiny=True)
    for mode in ("mix_b", "mix_c"):
        row = _one(after["per_seed.csv"], mode=mode, seed=42)
        assert row["dev_ce"] == pytest.approx(10000 + log(6))
        assert row == _one(before["per_seed.csv"], mode=mode, seed=42)
    assert _one(after["per_seed.csv"], mode="mix_a", seed=42)["dev_ce"] == pytest.approx(-log(.1))
    assert [r for r in before["per_seed.csv"] if r["seed"] == 100] == [
        r for r in after["per_seed.csv"] if r["seed"] == 100]


def test_reject_mixed_stage_missing_or_invalid_inputs():
    chosen, base, y = _inputs("text")
    with pytest.raises(ValueError, match="stage"):
        a.tables(chosen, base, y, stage="other", tiny=True)
    with pytest.raises(ValueError, match="text runs"):
        a.tables(chosen, base, y, tiny=True)
    with pytest.raises(ValueError, match="seed set"):
        a.tables(chosen, base, y, stage="text")
    with pytest.raises(ValueError, match="labels"):
        a.tables(chosen, base, y-1, stage="text", tiny=True)
    for z in (base[42]*float("nan"), base[42][:-1], base[42][:, :-1], base[42].long()):
        chosen["long192", 42] = z
        with pytest.raises(ValueError, match="logits"):
            a.tables(chosen, base, y, stage="text", tiny=True)
    del chosen["long192", 42]
    with pytest.raises(ValueError, match="text runs"):
        a.tables(chosen, base, y, stage="text", tiny=True)
