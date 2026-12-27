"""Synthetic paired panels only. No training, corpora or checkpoints."""
import csv
from io import StringIO
import json
from statistics import mean, stdev
from zipfile import ZipFile

import pytest

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_meld_tuning import report
from scripts.runtime.multidag_cl_paper_validation.training import metrics
from scripts.runtime.multidag_cl_supplement import bundle


def _panel(screen=(2026, 42), fresh=(100, 2024, 3407)):
    # One example per class. Vary the number of adjacent swaps to get known paired effects.
    labels = list(range(7))

    def score(n):
        pred = labels[:]
        for i in range(0, 2*n, 2):
            pred[i:i+2] = reversed(pred[i:i+2])
        return metrics(labels, [[int(j == p) for j in labels] for p in pred], 7)

    scores = [score(n) for n in range(4)]
    arms = {"baseline": {}, "trial": {}, "rejected": {}}
    n_jobs = len(screen)*3 + len(fresh)*2
    plan = dict(arms=arms, screen_seeds=screen, confirm_seeds=fresh, top_k=1, fits=n_jobs, updates=n_jobs*2)
    info = dict(batch_size=32, counts={"dev": [1, 7], "train": [1, 7]}, epochs=2, steps=1,
                dev_keys="private_sentinel")
    rec = dict(r30=plan, hold=HOLD.copy(), meld=info, head="synthetic", synthetic=True, sources={},
               binding_sha256="1"*64, supplement_inputs=dict(stage="meld"), tape="private_sentinel")
    fits = {}
    for i, seed in enumerate(screen+fresh):
        for mode in arms:
            if seed in fresh and mode == "rejected":
                continue
            n = {"baseline": 1, "trial": i % 3, "rejected": 3}[mode]
            step = dict(batch="private_sentinel", loss=2., grad_norm=1.)
            history = [dict(epoch=e, seconds=1., reserved_bytes=0, steps=[step], lr=.0005,
                            fit=scores[0], dev=scores[n], predicted="private_sentinel") for e in (1, 2)]
            fits[mode, seed] = dict(identity=dict(initial="a"*64, seed=seed, mode=mode), history=history,
                                    selected=1, best_sha256="b"*64, warnings={}, best="private_sentinel")
    return rec, {"preflight": True}, {"finalists": ["trial"], "unused": "private_sentinel"}, fits


def _rows(z, name):
    return list(csv.DictReader(StringIO(z.read(name+".csv").decode())))


def test_panels_units_and_privacy(tmp_path):
    target = tmp_path / "r30.zip"
    params = _panel()
    info = report.collect(target, *params)
    assert info == report.collect(target, *params) == bundle.verify(target, info["sha256"])
    assert (info["fits"], info["epochs"], info["updates"]) == (12, 24, 24)
    assert target.with_suffix(".sha256").read_text() == info["sha256"]+"  r30.zip\n"
    with ZipFile(target) as z:
        assert all(b"private_sentinel" not in z.read(name) for name in z.namelist())
        assert all(name.endswith((".csv", ".json", ".txt")) for name in z.namelist())
        assert json.loads(z.read("report.json"))["hold"] == HOLD
        assert json.loads(z.read("preflight.json")) == params[1]
        selected = _rows(z, "per_seed")
        assert len(selected) == len({(r["mode"], r["seed"]) for r in selected}) == 12
        epochs = _rows(z, "epochs")
        assert sum(r["selected"] == "True" for r in epochs) == 12
        assert all(float(r["mean_batch_objective"]) == 2. for r in epochs)
        assert len(_rows(z, "classes")) == 84 and len(_rows(z, "class_pairs")) == 49
        assert len(_rows(z, "pairs")) == 7
        assert len(json.loads(selected[0]["confusion"])) == 7
        summaries = {(r["panel"], r["mode"]): r for r in _rows(z, "paired_summary")}
        assert len(summaries) == 4
        expected = [200/7, 0., -200/7, 200/7, 0.]
        for stage, data in (("screen", expected[:2]), ("fresh", expected[2:]), ("pooled", expected)):
            item = summaries[stage, "trial"]
            assert int(item["n_seeds"]) == len(data)
            assert float(item["weighted_f1_pp_mean"]) == pytest.approx(mean(data))
            assert float(item["weighted_f1_pp_sd"]) == pytest.approx(stdev(data))
            assert int(item["weighted_f1_losses"]) == sum(x < 0 for x in data)
        assert "uar" in json.loads(summaries["screen", "rejected"]["declines"])
        assert any("f1" in json.loads(row["declines"]) for row in _rows(z, "class_contrasts"))
        assert all(r["mode"] != "rejected" or r["panel"] == "screen" for r in _rows(z, "summary"))


def test_screen_only_and_no_single_seed_sd(tmp_path):
    target = tmp_path / "screen.zip"
    report.collect(target, *_panel((42,), ()))
    with ZipFile(target) as z:
        assert {r["panel"] for r in _rows(z, "paired_summary")} == {"screen"}
        assert all(not r["uar_pct_sd"] for r in _rows(z, "summary"))


@pytest.mark.parametrize("change", ["reused_seed", "missing", "hold", "wrong_choice", "confusion", "budget", "baseline"])
def test_refuse_bad_evidence(tmp_path, change):
    rec, checks, state, results = _panel()
    if change == "reused_seed":
        rec["r30"]["confirm_seeds"] = [2026]
    elif change == "missing":
        del results["trial", 42]
    elif change == "hold":
        rec["hold"]["test_forward_count"] = 1
    elif change == "wrong_choice":
        results["trial", 42]["selected"] = 2
    elif change == "budget":
        rec["r30"]["updates"] += 1
    elif change == "confusion":
        results["trial", 42]["history"][0]["dev"]["confusion"][0][0] += 1
    else:
        state["finalists"] = ["baseline"]
    target = tmp_path / "invalid.zip"
    with pytest.raises(ValueError):
        report.collect(target, rec, checks, state, results)
    assert not target.exists()
