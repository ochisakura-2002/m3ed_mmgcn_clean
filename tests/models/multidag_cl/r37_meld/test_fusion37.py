"""Build both historical archive layouts from synthetic logits without a model."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_r36 import replay
from scripts.runtime.multidag_cl_r37_meld import analysis, protocol
from scripts.workflows.benchmarks import run_merc_r36 as previous
from scripts.workflows.benchmarks import run_merc_r37_meld as run
from tests.models.multidag_cl.r36.test_replay import make_archive


def _historical(paths, old, data):
    seeds = sorted(data[4])
    cfg = dict(previous.protocol.recipe(), epochs=2, seeds=seeds, updates_per_epoch=2,
               fits=6, updates=24, fusion_combinations_both_endpoints=12)
    rec = dict(plan=cfg, hold=protocol.HOLD, synthetic=True, sources={}, head="synthetic")
    binding = sha256(run.bundle.as_json(rec)).hexdigest()
    source, proof = replay.load(old, data, tiny=True)
    first = dict(previous.panel("fusion", source, data, True), proof=proof, binding=binding)
    checks = dict(updates=0)
    state = dict(phase="ARCHIVED", binding=binding, completed={}, fit_failures=[],
                 fusion=sha256(run.bundle.as_json(first)).hexdigest())
    rng = torch.Generator().manual_seed(352)
    records = {}
    for mode in cfg["modes"]:
        for seed in seeds:
            job = f"{mode}_{seed}"
            identity = dict(binding=binding, mode=mode, seed=seed, synthetic=True)
            values = [torch.randn(len(data[3]), 7, generator=rng).tolist() for _ in range(2)]
            history = [dict(epoch=i, steps=2, loss=1., **previous.training.endpoint(z, data[3]))
                       for i, z in enumerate(values, 1)]
            best = previous.training.select(history)
            item = dict(identity=identity, selected=best, history=history, parameters=123, peak_reserved=0,
                        best=values[best-1], last=values[-1], best_sha256=sha256(job.encode()).hexdigest())
            raw = run.bundle.as_json(item)
            state["completed"][job] = sha256(raw).hexdigest()
            records[mode, seed] = item
            # Other R36 branch scores and all model weights need not be present.
            if mode == "long192":
                dst = paths.runs_root/job/"result.json"
                dst.parent.mkdir(parents=True)
                dst.write_bytes(raw)
    second = previous.panel("text", {**source, **records}, data, True)
    info = previous.pack(paths.analysis_root/"r36_meld.zip", rec, checks, state, first, second, records)
    state["sha256"] = info["sha256"]
    paths.manifest_root.mkdir(parents=True)
    for name, value in (("receipt", rec), ("preflight", checks), ("state", state)):
        previous.durable_json(paths.manifest_root/(name+".json"), value)


@pytest.fixture
def case(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected model access")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(previous.training, "fit", forbidden)
    monkeypatch.setattr(replay.training, "fit", forbidden)
    try:
        paths, p36, p35 = protocol.paths_for(tmp_path)
        labels = torch.arange(19) % 7
        rng = torch.Generator().manual_seed(119)
        shared = {s: torch.randn(19, 7, generator=rng) for s in (42, 100)}
        data = ["private_fake_text"], ["private_fake_text"], labels, labels, shared
        assert p35 == make_archive(tmp_path, data)
        _historical(p36, p35, data)
        cfg = dict(protocol.recipe(), seeds=sorted(shared), fusion_combinations_both_endpoints=12,
                   control_matrices_both_endpoints=12)
        rec = dict(plan=cfg, hold=protocol.HOLD, head="synthetic", sources={}, synthetic=True)
        yield paths, p36, p35, rec, data
    finally:
        torch.set_num_threads(threads)


def test_plan_guard():
    cfg = protocol.recipe()
    assert cfg["test"] == "HOLD" and cfg["fusion_combinations_both_endpoints"] == 30
    assert cfg["fits"] == cfg["updates"] == cfg["forwards"] == 0
    assert cfg["fusion_input_order"] == ["current", "prefix", "focus", "long192", "shared"]
    assert cfg["probability_weights_pct"] == {
        "a_long": [10, 25, 0, 50, 15], "b_long": [0, 25, 0, 60, 15], "b_dual": [0, 25, 30, 30, 15]}
    assert set(protocol.NEW) <= protocol.source_files().keys()
    with pytest.raises(ValueError, match="checkout"):
        protocol.guard("0"*40)


def test_end_to_end_return(case):
    paths, p36, p35, rec, data = case

    def historical_digests():
        return {p: sha256(p.read_bytes()).hexdigest() for group in (p36, p35)
                for p in group.experiment_root.rglob("*") if p.is_file()}

    before = historical_digests()
    info = run.execute(*case)
    assert info["fits"] == info["updates"] == info["forwards"] == 0
    assert info["r35_replayed_matrices"] == 36 and info["score_files"] == 8
    assert info["fusion_combinations"] == info["r36_replayed_matrices"] == 12
    dst = Path(info["archive"])
    assert dst == paths.analysis_root/"r37_meld.zip" and not paths.runs_root.exists()
    assert dst.with_suffix(".sha256").read_text() == info["sha256"]+"  r37_meld.zip\n"
    dst.with_suffix(".sha256").unlink()
    assert run.execute(*case) == info and dst.with_suffix(".sha256").is_file()
    assert historical_digests() == before
    with ZipFile(dst) as z:
        assert z.testzip() is None and len(z.namelist()) == 39
        for name in z.namelist():
            assert name.endswith((".csv", ".json", ".txt"))
            assert b"private_fake_text" not in z.read(name) and b'"last":[[' not in z.read(name)
        assert json.loads(z.read("report.json"))["hold"] == protocol.HOLD
        assert len(replay._rows(z, "branches.csv")) == 8
        assert len(replay._rows(z, "overview.csv")) == 12
        for prefix in ("", "last_"):
            def rows(name):
                return replay._rows(z, prefix+name+".csv")
            assert len(rows("per_seed")) == 12 and len(rows("summary")) == 6
            assert len(rows("confusion")) == 12*49 and len(rows("confusion_summary")) == 6*49
            assert len(rows("classwise")) == 12*7 and len(rows("classwise_summary")) == 6*7
            assert len(rows("classwise_paired_summary")) == len(analysis.PAIRS)*7
            assert len(rows("strata_summary")) == 3*2*4
            for r in rows("transitions"):
                assert int(r["n"]) == sum(int(r[k]) for k in ("both_correct", "both_wrong",
                                                              "wrong_to_correct", "correct_to_wrong"))
            for mode in analysis.MIXES:
                for seed in ("42", "100"):
                    strata = [r for r in rows("strata") if r["mode"] == mode
                              and r["reference"] == "mix_a" and r["seed"] == seed]
                    assert len(strata) == 4 and sum(int(r["n"]) for r in strata) == len(data[3])
                    now = next(r for r in rows("per_seed") if r["mode"] == mode and r["seed"] == seed)
                    assert sum(int(r["candidate_correct"]) for r in strata) == int(now["correct"])
                delta = [r for r in rows("paired") if r["metric"] == "weighted_f1_pct" and
                         r["vs_a"] == "1" and r["mode"] == mode]
                assert len(delta) == 3 and delta[-1]["seed"] == ""
                values = [float(r["delta"]) for r in delta[:-1]]
                assert float(delta[-1]["mean"]) == mean(values)
                assert float(delta[-1]["sd"]) == stdev(values)
                assert float(delta[-1]["loo_min"]) == min(values)
                assert float(delta[-1]["loo_max"]) == max(values)
    other = dict(rec, head="different")
    with pytest.raises(ValueError, match="overwrite"):
        run.execute(paths, p36, p35, other, data)
    assert sha256(dst.read_bytes()).hexdigest() == info["sha256"]


@pytest.mark.parametrize("fault", ["missing", "tamper", "cross_seed", "receipt", "ledger", "zip", "r35"])
def test_missing_or_mismatched_scores_block_output(case, fault):
    paths, p36, p35, _, data = case
    score = p36.runs_root/"long192_42"/"result.json"
    if fault == "missing":
        score.unlink()
    elif fault == "tamper":
        score.write_bytes(score.read_bytes()+b" ")
    elif fault == "cross_seed":
        score.write_bytes((p36.runs_root/"long192_100"/"result.json").read_bytes())
    elif fault == "receipt":
        (p36.manifest_root/"receipt.json").write_text("{}")
    elif fault == "ledger":
        fp = p36.manifest_root/"state.json"
        fp.write_bytes(run.bundle.as_json(dict(json.loads(fp.read_bytes()), binding="mismatch")))
    elif fault == "zip":
        (p36.analysis_root/"r36_meld.zip").unlink()
    else:
        (p35.runs_root/"current_42"/"result.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError), match="R3[56]"):
        run.execute(*case)
    assert not paths.analysis_root.exists()


@pytest.mark.parametrize("mode,endpoint,field", [("mix_a", "best", "dev_ce"), ("mix_b", "last", "count"),
                                                ("long192", "best", "count"), ("long192", "last", "dev_ce")])
def test_no_candidates_if_any_control_drifts(case, monkeypatch, mode, endpoint, field):
    evaluate = analysis.evaluate

    def drift(records, shared, labels, which, *, controls, tiny):
        assert controls
        result = evaluate(records, shared, labels, which, controls=controls, tiny=tiny)
        if which == endpoint:
            if field == "count":
                result[mode, 42][3][6][0] += 1
            else:
                result[mode, 42][1][field] += .0001
        return result

    monkeypatch.setattr(analysis, "evaluate", drift)
    with pytest.raises(ValueError, match="R36 replay mismatch: .*field "+field):
        run.execute(*case)
    assert not case[0].analysis_root.exists()


def test_full_shape_five_seed_matches_independent_probability_averages():
    # Use the production dimensions and seed set with random synthetic scores.
    cfg = protocol.recipe()
    n, seeds = cfg["dev"][1], cfg["seeds"]
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        generator = torch.Generator().manual_seed(128)
        labels = torch.arange(n) % 7
        shared = {s: torch.randn(n, 7, generator=generator, dtype=torch.double) for s in seeds}
        records = {(m, s): {e: torch.randn(n, 7, generator=generator).tolist() for e in cfg["endpoints"]}
                   for m in analysis.ORDER[:-1] for s in seeds}
        for endpoint in cfg["endpoints"]:
            controls = analysis.evaluate(records, shared, labels, endpoint, controls=True)
            fresh = analysis.evaluate(records, shared, labels, endpoint, controls=False)
            assert len(fresh) == len(controls) == 15
            tables = analysis.tables({**controls, **fresh}, seeds, labels)
            assert len(tables["per_seed"]) == 30
            assert len(tables["strata"]) == 3*5*2*4
            assert len(tables["confusion"]) == 30*49
            for (mode, seed), (pred, rates, _, _) in fresh.items():
                probs = [torch.tensor(records[m, seed][endpoint], dtype=torch.double).softmax(1)
                         for m in ("current", "prefix", "focus", "long192")]
                probs.append(shared[seed].softmax(1))
                weights = torch.tensor(cfg["probability_weights_pct"][mode], dtype=torch.double)/100
                expected = torch.einsum("b,buc->uc", weights, torch.stack(probs))
                assert torch.equal(pred, expected.argmax(1))
                ce = -expected[torch.arange(n), labels].log().mean().item()
                assert rates["dev_ce"] == pytest.approx(ce, abs=1e-12, rel=0)
            for row in tables["paired"]:
                if row["seed"] == "":
                    assert row["wins"] + row["ties"] + row["losses"] == row["n_pairs"] == 5
    finally:
        torch.set_num_threads(old_threads)


def test_zero_coefficients_and_extreme_target_scores():
    y = torch.zeros(1, dtype=torch.long)
    z = torch.tensor([[-2000., 0., 0., 0., 0., 0., 0.]], dtype=torch.double)
    # The inactive current and focus terms are deliberately omitted.
    probs = {m: z.softmax(1) for m in ("prefix", "long192", "shared")}
    logs = {m: z.log_softmax(1)[:, 0] for m in probs}
    pred, rates, _, _ = analysis.mixture(analysis.MIXES["b_long"], probs, logs, y)
    assert pred.item() == 1
    assert rates["dev_ce"] == pytest.approx(-logs["prefix"].item(), rel=0, abs=1e-12)
