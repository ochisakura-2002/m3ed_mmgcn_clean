"""Synthetic workflow, release and archive tests. No corpus assets or network."""
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_supplement import bundle, graph
from scripts.workflows.benchmarks import run_merc_supplement as run
from utils.output_paths import resolve_output_paths


def test_pairing_direction_and_sample_sd():
    rows, refs = [], {}
    for seed, x in [(42, 0.2), (100, 0.4)]:
        for mode in graph.MODES:
            values = {k: x if mode == "joint_same" else 0.1 for k in bundle.METRICS}
            rows.append(dict(values, seed=seed, mode=mode, version="new", weight_sha256="fixture", epoch=3))
        dev = {k: .5 for k in bundle.METRICS}
        dev["recall"] = [.5, .5]
        refs["meld", "shared", seed] = dict(dev=dev, epoch=2, weight_sha256="old", version="old")
    means, paired, aggregate = bundle.contrasts(rows, refs, "meld", (42, 100))
    assert len(means) == 4 and len(paired) == 6
    assert aggregate[0]["weighted_f1_mean"] == pytest.approx(20)
    assert aggregate[0]["weighted_f1_sd"] == pytest.approx(200 ** .5)
    assert aggregate[1]["weighted_f1_mean"] == pytest.approx(40)
    with pytest.raises(ValueError, match="incomplete"):
        bundle.contrasts(rows[:-1], refs, "meld", (42, 100))


@pytest.mark.parametrize("dataset", ["iemocap", "meld"])
def test_end_to_end_resume_and_aggregate_only(tmp_path, monkeypatch, dataset):
    def paths_for(args, study):
        assert args.synthetic_dir == tmp_path
        return resolve_output_paths(output_base=tmp_path, experiment_date=study.date,
                                    experiment_group=study.group, batch_id=study.batch)

    monkeypatch.setattr(run, "paths_for", paths_for)
    before = torch.get_num_threads()
    rng = torch.get_rng_state()
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")

    def call(action, pause=False):
        return run.workflow(SimpleNamespace(dataset=dataset, action=action, synthetic_dir=tmp_path,
                                            stop_after_one=pause, candidate_head=None))

    try:
        assert call("preflight")["updates"] == 0
        assert call("run", True)["replay_outcomes"] == 1
        with pytest.raises(ValueError, match="resume"):
            call("collect")
        assert call("resume")["phase"] == "COMPLETE"
        info = call("collect")
        assert info["synthetic"] and info["fits"] == 4 and info["probes"] == 528 and info["skipped"] == 0
        assert info["replayed"] == 8 and call("collect") == info
        assert call("status")["phase"] == "ARCHIVED"
        with ZipFile(info["archive"]) as z:
            assert not any(n.endswith((".pt", ".pkl", ".npz", ".bin")) or "private" in n for n in z.namelist())
            assert json.loads(z.read("report.json"))["hold"]["test_policy"] == "HOLD"
            assert b'"pred"' not in z.read("p1_runs.csv").splitlines()[0]
            assert b"prediction_in_dev_order" not in z.read("p1_runs.csv")
        assert list(tmp_path.rglob("aligned_predictions.csv"))
        with pytest.raises(ValueError, match="checksum"):
            bundle.verify(Path(info["archive"]), "0"*64)
    finally:
        torch.set_rng_state(rng)
        torch.set_num_threads(before)
