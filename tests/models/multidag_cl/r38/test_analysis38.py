"""Synthetic paired MELD diagnostics, including changes between two errors."""
import json

import numpy as np
import pytest
import torch

from scripts.runtime.multidag_cl_r38 import analysis


def _panel():
    y = torch.tensor([1, 1, 1, 0, 0, 4, 4, 6])
    rows = [dict(Dialogue_ID=str(9950+i//3), Utterance="PRIVATE", Speaker="REDACTED") for i in range(len(y))]
    before = [0, 1, 4, 0, 1, 4, 0, 0]
    after = [1, 4, 0, 1, 0, 4, 1, 0]
    probs = {}
    for seed in (42, 100):
        for mode, hits in (("b_long", before), ("b_dual", after if seed == 42 else before),
                           ("mix_a", y), ("new", after if seed == 42 else y), ("tie", before)):
            p = torch.full((len(y), 7), 0.05, dtype=torch.float64)
            p[torch.arange(len(y)), hits] = 0.7
            probs[mode, seed] = p
    return probs, y, rows


@pytest.fixture(scope="module")
def results():
    return analysis.tables(*_panel(), tiny=True)


def _read(results, table, **filters):
    return [r for r in results[table+".csv"] if all(r[k] == v for k, v in filters.items())]


def test_error_paths(results):
    key = dict(mode="new", seed=42, reference="b_long")
    t, = _read(results, "transitions", **key)
    assert (t["both_correct"], t["both_wrong"], t["wrong_to_correct"], t["correct_to_wrong"]) == (1, 3, 2, 2)
    assert t["changed_wrong_label"] == 2
    neutral, = _read(results, "surprise", rival="neutral", **key)
    assert neutral["gain"] == neutral["miss_before"] == neutral["miss_after"] == 1
    assert neutral["loss"] == 0  # Same miss count hides a different error.
    assert neutral["fp_added"] == neutral["fp_removed"] == 1
    assert neutral["other_hit_lost"] == neutral["other_hit_gained"] == 1
    joy, = _read(results, "surprise", rival="joy", **key)
    assert joy["loss"] == joy["fp_added"] == 1 and joy["other_hit_lost"] == 0
    cls, = _read(results, "classwise_paired", emotion="surprise", **key)
    assert cls["delta_correct"] == 0 and cls["delta_fp"] == 1 and cls["delta_precision_pp"] < 0
    for scope, support, correct in (("all", 8, 3), ("surprise", 3, 1)):
        strata = _read(results, "strata", mode="new", seed=42, scope=scope, reference="b_dual")
        assert len(strata) == 4 and sum(r["n"] for r in strata) == support
        assert sum(r["candidate_correct"] for r in strata) == correct


def test_per_seed_and_summary(results):
    for name, rows in results.items():
        assert name.endswith(".csv") and rows and all(list(row) == list(rows[0]) for row in rows)
    assert all(token not in json.dumps(results) for token in ("PRIVATE", "REDACTED", '"9950"', "Dialogue_ID"))
    perfect, = _read(results, "summary", mode="mix_a")
    assert perfect["weighted_f1_pct_mean"] == 100 and perfect["weighted_f1_pct_sd"] == 0
    assert all(perfect[f"seeds_ge_{t}"] == 2 and perfect[f"meets_{t}"] == 1 for t in (64, 65, 66, 68))
    for ref in analysis.REFS:
        pair = dict(mode="new", reference=ref)
        a, b, overall = _read(results, "paired", metric="weighted_f1_pct", **pair)
        assert overall["mean"] == pytest.approx((a["delta"]+b["delta"])/2)
        assert overall["sd"] == pytest.approx(abs(a["delta"]-b["delta"])/np.sqrt(2))
        assert overall["loo_min"] == min(a["delta"], b["delta"])
        assert overall["loo_max"] == max(a["delta"], b["delta"])
        for item in (a, b):
            parts = _read(results, "classwise_paired", seed=item["seed"], **pair)
            assert sum(r["wf1_contribution_pp"] for r in parts) == pytest.approx(item["delta"])


def test_anonymous_counts_and_paired_interval(results):
    tie, = _read(results, "bootstrap", mode="tie")
    assert tie["lower_2_5"] == tie["upper_97_5"] == tie["delta_mean"] == 0
    row, = _read(results, "bootstrap", mode="new")
    assert row["reference"] == "b_long" and row["replicates"] == 20000
    # Reconstruct pooled matrices directly, independently of the compact implementation.
    counts = np.zeros((2, 2, 3, 7, 7))
    for arm, mode in enumerate(("new", "b_long")):
        for s, seed in enumerate((42, 100)):
            for r in _read(results, "dialogue_counts", mode=mode, seed=seed):
                counts[arm, s, int(r["dialogue"][1:]), r["true_id"], r["pred_id"]] = r["count"]
            expected = [r["count"] for r in _read(results, "confusion", mode=mode, seed=seed)]
            assert counts[arm, s].sum(axis=0).ravel().tolist() == expected
    rng = np.random.default_rng(row["rng_seed"])
    groups = rng.integers(3, size=(row["replicates"], 3))
    draws = rng.integers(2, size=(row["replicates"], 2))
    unique, ids = np.unique(np.sort(groups, axis=1), axis=0, return_inverse=True)
    matrix = counts[:, :, unique].sum(axis=3)
    n = matrix.sum(axis=-1)
    tp = matrix.diagonal(axis1=-2, axis2=-1)
    wf = (200*tp*n/np.maximum(1, n+matrix.sum(axis=-2))).sum(axis=-1) / n.sum(axis=-1)
    delta = (wf[0]-wf[1])[draws, ids.reshape(-1, 1)].mean(axis=1)
    assert np.percentile(delta, [2.5, 97.5]).tolist() == pytest.approx([row["lower_2_5"], row["upper_97_5"]])


def test_malformed_data_rejected():
    probs, y, rows = _panel()
    with pytest.raises(ValueError, match="population|seed"):
        analysis.tables(probs, y, rows)
    with pytest.raises(ValueError, match="alignment"):
        analysis.tables(probs, y, rows[:-1], tiny=True)
    probs["new", 42][1, 2] = -0.01
    with pytest.raises(ValueError, match="probabilities"):
        analysis.tables(probs, y, rows, tiny=True)
    del probs["new", 42]
    with pytest.raises(ValueError, match="seed"):
        analysis.tables(probs, y, rows, tiny=True)
