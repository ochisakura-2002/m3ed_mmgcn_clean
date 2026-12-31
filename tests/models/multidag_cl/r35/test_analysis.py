"""Synthetic MELD logits only. No input data, checkpoints or training."""
from math import isfinite, log
from statistics import mean, stdev

import pytest
import torch

from scripts.runtime.multidag_cl_r35 import analysis as a


def _inputs():
    y = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 6], dtype=torch.long)
    rng = torch.Generator().manual_seed(930)
    seeds = (42, 100)
    baseline = {s: torch.randn(len(y), 7, generator=rng, dtype=torch.double) for s in seeds}
    texts = {(m, s): torch.randn(len(y), 7, generator=rng) for m in a.TEXT for s in seeds}
    return texts, baseline, y


def _one(rows, **conditions):
    hits = [r for r in rows if all(r[k] == v for k, v in conditions.items())]
    assert len(hits) == 1
    return hits[0]


def test_fixed_probability_pools_match_direct_oracle_and_export_aggregates_only():
    texts, baseline, y = _inputs()
    out = a.tables(texts, baseline, y, tiny=True)
    assert all(rows and all(set(r) == set(rows[0]) for r in rows) for rows in out.values())
    assert all(not ({"logits", "utterance_id", "dialogue_id", "labels"} & set(rows[0])) for rows in out.values())
    assert len(out["summary.csv"]) == 9 and len(out["confusion.csv"]) == 9*2*49
    assert _one(out["summary.csv"], primary=1)["mode"] == "text75_shared25"
    assert _one(out["summary.csv"], mode="shared")["source"] == "original_shared"
    for seed in baseline:
        shared = baseline[seed].softmax(1)
        single = {m: texts[m, seed].double().softmax(1) for m in a.TEXT}
        ensemble = sum(single.values())/3
        expected = dict(single, shared=shared, text_ensemble=ensemble, text75_shared25=.75*ensemble+.25*shared,
                        **{m+"_shared50": (shared+prob)/2 for m, prob in single.items()})
        for mode, probs in expected.items():
            ident = dict(mode=mode, seed=seed)
            row = _one(out["per_seed.csv"], **ident)
            assert row["dev_ce"] == pytest.approx(-mean(log(p[t]) for p, t in zip(probs.tolist(), y)))
            pred = probs.argmax(1)
            hits = [int(((pred == k) & (y == k)).sum()) for k in range(7)]
            support = [int((y == k).sum()) for k in range(7)]
            f1 = [200*hits[k]/(support[k]+int((pred == k).sum())) for k in range(7)]
            recall = [100*hits[k]/support[k] for k in range(7)]
            assert row["accuracy_pct"] == pytest.approx(100*sum(hits)/len(y))
            assert row["macro_f1_pct"] == pytest.approx(mean(f1))
            assert row["uar_pct"] == pytest.approx(mean(recall))
            assert row["weighted_f1_pct"] == pytest.approx(sum(f*n for f, n in zip(f1, support))/len(y))
            for k in range(7):
                cls = _one(out["classwise.csv"], **ident, class_id=k)
                assert cls["f1_pct"] == pytest.approx(f1[k]) and cls["recall_pct"] == pytest.approx(recall[k])
            flat = [r["count"] for r in out["confusion.csv"] if r["seed"] == seed and r["mode"] == mode]
            assert flat == torch.bincount(7*y+pred, minlength=49).tolist()


def test_paired_reference_directions_summaries_and_seed_isolation():
    texts, base, y = _inputs()
    first = a.tables(texts, base, y, tiny=True)
    texts["prefix", 100] = -100*texts["prefix", 100]
    last = a.tables(texts, base, y, tiny=True)
    assert [r for r in first["per_seed.csv"] if r["seed"] == 42] == [
        r for r in last["per_seed.csv"] if r["seed"] == 42]
    assert first["per_seed.csv"] != last["per_seed.csv"]
    for metric in a.METRICS:
        vals = [_one(first["per_seed.csv"], seed=s, mode=a.MAIN)[metric] for s in base]
        row = _one(first["summary.csv"], mode=a.MAIN)
        assert row[metric+"_mean"] == mean(vals) and row[metric+"_sd"] == stdev(vals)
        for ref in ("shared", "current"):
            ident = dict(mode=a.MAIN, reference=ref, metric=metric)
            deltas = [v-_one(first["per_seed.csv"], seed=s, mode=ref)[metric] for v, s in zip(vals, base)]
            for seed, d in zip(base, deltas):
                assert _one(first["paired.csv"], seed=seed, **ident)["delta"] == pytest.approx(d)
            agg = _one(first["paired.csv"], seed="", **ident)
            assert agg["mean"] == pytest.approx(mean(deltas)) and agg["sd"] == pytest.approx(stdev(deltas))
            assert agg["wins"] == sum(d < 0 if metric == "dev_ce" else d > 0 for d in deltas)
            assert agg["wins"]+agg["losses"]+agg["ties"] == 2
    for name, fields, metric in (("classwise", dict(class_id=3), "recall_pct"),
                                 ("confusion", dict(true_id=3, pred_id=1), "count")):
        group = _one(first[name+"_summary.csv"], mode=a.MAIN, **fields)
        values = [_one(first[name+".csv"], mode=a.MAIN, seed=s, **fields)[metric] for s in base]
        assert group[metric+"_mean"] == mean(values) and group[metric+"_sd"] == stdev(values)


def test_thresholds_use_unrounded_weighted_f1_and_ce_resists_underflow():
    assert a._thresholds(63.99999999) == dict(meets_64=0, meets_68=0)
    assert a._thresholds(64) == dict(meets_64=1, meets_68=0)
    assert a._thresholds(68) == dict(meets_64=1, meets_68=1)
    texts, baseline, y = _inputs()
    for scores in (*texts.values(), *baseline.values()):
        scores.zero_()
        scores.scatter_(1, y[:, None], -10000.)
    out = a.tables(texts, baseline, y, tiny=True)
    for row in out["summary.csv"]:
        assert isfinite(row["dev_ce_mean"]) and row["dev_ce_mean"] == pytest.approx(10000+log(6))
        assert row["meets_64"] == row["meets_68"] == 0
    assert all(r["ties"] == 2 for r in out["paired.csv"] if r["seed"] == "")


def test_wrong_member_seed_shape_nonfinite_labels_rejected():
    texts, base, y = _inputs()
    with pytest.raises(ValueError, match="seed set"):
        a.tables(texts, base, y)
    with pytest.raises(ValueError, match="text runs"):
        a.tables({k: v for k, v in texts.items() if k != ("focus", 42)}, base, y, tiny=True)
    for bad in (y.float(), y[:, None], y+1, y-1, y[:0]):
        with pytest.raises(ValueError, match="labels"):
            a.tables(texts, base, bad, tiny=True)
    for bad in (base[42][1:], base[42][:, :6], base[42].long(), base[42]*float("nan")):
        with pytest.raises(ValueError, match="logits"):
            a.tables(texts, {**base, 42: bad}, y, tiny=True)


def test_full_size_synthetic_panel_and_perfect_accuracy():
    y = torch.arange(1109) % 7
    perfect = torch.nn.functional.one_hot(y, 7)*10
    base = {s: perfect.double() for s in a.SEEDS}
    texts = {(m, s): perfect.float() for s in a.SEEDS for m in a.TEXT}
    out = a.tables(texts, base, y)
    assert len(out["per_seed.csv"]) == 45
    assert len(out["paired.csv"]) == (9*2-2)*5*6
    assert all(r["weighted_f1_pct_mean"] == 100 and r["meets_68"] == 1 and r["seeds_ge_64"] == 5
               for r in out["summary.csv"])
