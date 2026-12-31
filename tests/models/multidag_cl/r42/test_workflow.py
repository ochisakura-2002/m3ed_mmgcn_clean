"""End-to-end synthetic checks for the independent R42 protocol."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint
from scripts.workflows.benchmarks import run_merc_r42 as flow
from utils.output_paths import resolve_output_paths


def test_fixed_budget_and_actual_turn_identity():
    p = flow.protocol.recipe()
    assert p["epochs"] == 600 and p["updates"] == 11700
    assert p["fits"] == 25 and all("M0" != k for k in p["tasks"])
    row = dict(dialogue_id="Ses04F_impro01", utterance_ids=["Ses04F_impro01_M000"],
               speaker_ids_int=torch.tensor([1]), labels=[0], split="train")
    assert flow.protocol.inspect_dialogue(row, "train") == {"Ses04M"}
    with pytest.raises(ValueError, match="speaker"):
        flow.protocol.inspect_dialogue(dict(row, speaker_ids_int=torch.tensor([0])), "train")
    with pytest.raises(ValueError, match="duplicate"):
        flow.protocol.restrict(dict(train=[row, row], dev=[]), True)
    with pytest.raises(ValueError, match="Train/Dev"):
        flow.protocol.restrict(dict(train=[], dev=[], extra=[]), True)


def test_r42_resume_and_anonymized_package(tmp_path, monkeypatch):
    paths = resolve_output_paths(output_base=tmp_path, experiment_date="20261231",
                                 experiment_group="merc_r42", batch_id="r42_supplement")
    monkeypatch.setattr(flow, "paths_for", lambda _: paths)
    cpu = torch.device("cpu")
    threads, rng = torch.get_num_threads(), checkpoint.rng(cpu)

    def run(action, pause=False):
        return flow.workflow(SimpleNamespace(action=action, synthetic_dir=tmp_path,
                                             candidate_head=None, stop_after_one=pause))

    try:
        assert run("preflight")["performed_updates"] == 0
        assert run("resume", True)["completed"] == 1
        with pytest.raises(ValueError, match="resume"):
            run("collect")
        assert run("resume")["phase"] == "COMPLETE"
        info = run("collect")
        assert info == run("collect") and run("status")["phase"] == "ARCHIVED"
        assert (info["fits"], info["historical"], info["epochs"], info["updates"]) == (10, 2, 20, 32)
        path = Path(info["archive"])
        with ZipFile(path) as z:
            assert json.loads(z.read("report.json"))["hold"]["test_policy"] == "HOLD"
            assert all(sha256(z.read(k)).hexdigest() == v for k, v in json.loads(z.read("manifest.json")).items())
            assert all(n.endswith((".txt", ".json", ".csv")) for n in z.namelist())
            records = lambda f: list(csv.DictReader(z.read(f+".csv").decode().splitlines()))
            for r in records("epochs"):
                if r["dataset"] == "iemocap":
                    assert bool(r["dev_ce"]) == (r["epoch"] == "2")
            for r in records("predictions"):
                assert r["dialogue_id"][1:].isdigit() and r["checkpoint_sha256"] and r["split"] == "Dev"
                assert bool(r["gap"]) == bool(r["reference_visible_T"]) == bool(r["reference_turn"])
            assert len(records("summary")) == 6
        path.write_bytes(b"bad")
        with pytest.raises(ValueError, match="checksum"):
            run("collect")
    finally:
        checkpoint.restore(rng, cpu)
        torch.set_num_threads(threads)
