"""Synthetic-only checks for the R49 anonymous-count recomputation."""
import csv

import numpy as np
import pytest

from scripts.runtime.multidag_cl_r49 import reproduce as r


def write(folder, rows):
    with (folder / "dialogue_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(r.INPUT)
        w.writerows(rows)


def read(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows(ds="IEMOCAP", exp="global", both=False, seeds=r.SEEDS):
    nd, n = r.DEV[ds]
    k = len(r.LABELS[ds])
    for seed in seeds:
        for tr in "SM":
            for inf in ("SM" if both else tr):
                for i in range(nd):
                    pred = i if inf == "S" else i + 1
                    yield ds, f"d{i+1:04d}", seed, tr, inf, exp, i % k, pred % k, n // nd + (i < n % nd)


def test_missing_and_header_only(tmp_path):
    write(tmp_path, [])
    report = r.run(tmp_path, tmp_path / "empty")
    assert not read(tmp_path / "empty", "scores")
    assert report["datasets"]["IEMOCAP"]["local"]["D_M"]["n"] == 0
    assert all(not row["mean_pp"] for row in read(tmp_path / "empty", "intervals"))
    write(tmp_path, rows("MELD", "historical", seeds=r.SEEDS[:-1]))
    result = r.run(tmp_path)
    assert len(read(tmp_path, "paired")) == 4
    assert result["datasets"]["MELD"]["historical"]["native"]["missing"] == ["SS/3407", "MM/3407"]
    assert all(not line["weighted_f1_mean"] for line in read(tmp_path, "score_summary"))
    assert r.run(tmp_path) == result
    write(tmp_path, [])
    with pytest.raises(FileExistsError):
        r.run(tmp_path)


def test_directions_replay_and_stitched(tmp_path):
    write(tmp_path, [*rows(exp="historical"), *rows(both=True), *rows(exp="local", both=True)])
    result = r.run(tmp_path)["datasets"]["IEMOCAP"]
    assert len(read(tmp_path, "scores")) == 50
    assert len(read(tmp_path, "classes")) == 300
    assert len(read(tmp_path, "paired")) == 30
    assert "同向" in result["conclusion"]
    for exp in r.PAIRS:
        for name, item in result[exp].items():
            assert item["n"] == item["positive"] == 5
            assert item["sd_pp"] == 0
            assert item["mean_pp"] == 100 and item["ci95_pp"] == [100, 100]
    assert all(row["delta_weighted_f1_pp"] == "100.0" for row in read(tmp_path, "paired"))
    assert all(len(row) == 14 for row in read(tmp_path, "intervals"))


@pytest.mark.parametrize("change", ["duplicate", "fraction", "support", "incomplete", "dialogue", "unlisted",
                                    "negative", "class", "historical_swap"])
def test_bad_counts(tmp_path, change):
    data = [list(row) for row in rows(exp="historical", seeds=(42,))]
    if change == "duplicate":
        data.append(data[0])
    elif change == "fraction":
        data[0][-1] = 0.3
    elif change == "support":
        data[0][-3] = 1
    elif change == "incomplete":
        data.pop()
    elif change == "dialogue":
        data[0][1] = "d2048"
    elif change == "unlisted":
        data[0][2] = 74
    elif change == "negative":
        data[0][-1] = -1
    elif change == "class":
        data[0][-2] = 6
    else:
        data[0][4] = "M"
    write(tmp_path, data)
    with pytest.raises(ValueError):
        r.run(tmp_path)


def test_scores():
    cm = np.array([[4, 1, 0], [2, 0, 0], [0, 0, 0]])
    metrics, classes = r.scores(cm)
    assert list(map(float, metrics)) == pytest.approx([800/11 * 5/7, 400/7, 800/33, 80/3])
    assert classes[2] == (0, 0, 0, 0, 0)
    assert classes[0][:4] == (5, 6, 4, 80)


def test_bootstrap_against_direct_recomputation(monkeypatch):
    # Nonuniform dialogue sizes and seed effects; cross the implementation's batch boundary.
    monkeypatch.setattr(r, "REPS", 527)
    rng = np.random.default_rng(881)
    a = rng.integers(0, 10, size=(5, 7, 3, 3))
    b = np.roll(a, 1, axis=-1)
    b[1:3] = a[1:3]
    # Preserve a fixed truth population for all seeds.
    for arm in (a, b):
        arm[..., 2] = 30 - arm[..., 0] - arm[..., 1]
        arm *= np.arange(1, 8)[None, :, None, None]
    rng = np.random.default_rng(37001)
    dialogs = rng.integers(7, size=(527, 7))
    seeds = rng.integers(5, size=(527, 5))

    def f1(arr, seed, draw):
        conf = arr[seed, draw].sum(axis=0)
        return float(r.scores(conf)[0][0])

    samples = [np.mean([f1(a, s, draw) - f1(b, s, draw) for s in chosen])
               for draw, chosen in zip(dialogs, seeds)]
    assert r.bootstrap(a, b) == pytest.approx(np.percentile(samples, [2.5, 97.5]), abs=1e-11)
    assert r.bootstrap(b, a) == pytest.approx(-np.percentile(samples, [97.5, 2.5]), abs=1e-11)
