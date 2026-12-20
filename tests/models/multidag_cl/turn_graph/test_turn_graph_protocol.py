"""Evidence, pairing and namespace tests. No real dataset or GPU is needed."""
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
import yaml

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, git_head
from scripts.runtime.multidag_cl_role_history import bundle as old_bundle
from scripts.runtime.multidag_cl_turn_graph.bundle import _compute, _cost
from scripts.runtime.multidag_cl_turn_graph.evidence import CONFIG, prepare, previous_archive
from scripts.runtime.multidag_cl_turn_graph.model import MODES
from scripts.runtime.multidag_cl_turn_graph.spec import PLAN
from scripts.workflows.benchmarks.run_merc_role_history import ROLE_HISTORY, paths_for
from scripts.workflows.benchmarks.run_merc_turn_graph import STUDY


def test_studies_cannot_share_synthetic_directory_or_result_path():
    assert STUDY.group != ROLE_HISTORY.group and STUDY.batch != ROLE_HISTORY.batch
    args = SimpleNamespace(candidate_head=None, synthetic_dir=ROOT / "tmp/turn_graph_test_registration")
    assert paths_for(args, STUDY).analysis_root.name == STUDY.batch
    with pytest.raises(ValueError):
        paths_for(args)
    args.synthetic_dir = ROOT / "tmp/role_history_test_registration"
    with pytest.raises(ValueError):
        paths_for(args, STUDY)


def test_previous_archive_is_optional_and_does_not_supply_predictions(tmp_path):
    assert previous_archive(tmp_path) == {"status": "UNAVAILABLE"}
    path = tmp_path / "outputs/20261220/merc_role_history/analysis/batches/role_history_2026/role_history_2026.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unrelated")
    assert previous_archive(tmp_path) == {"status": "DIFFERENT",
                                          "remote_sha256": sha256(b"unrelated").hexdigest()}


def test_runtime_costs_are_not_deployment_latency():
    ep = {"dev_seconds": 5., "steps": [{"update_seconds": 2.}, {"update_seconds": 4.}],
          "gpu_peak_reserved_bytes": 20, "gpu_peak_bytes": 10}
    run = {"history": [ep], "parameter_count": 42, "deployment_parameter_count": 31}
    cost = _cost(run, False)
    assert cost["median_update_seconds"] == 3 and cost["median_dev_pass_seconds"] == 5
    assert cost["peak_allocated_bytes"] == 10 and cost["peak_reserved_bytes"] == 20
    ep["gpu_peak_bytes"] = 21
    with pytest.raises(ValueError):
        _cost(run, False)
    ep["dev_seconds"] = float("inf")
    with pytest.raises(ValueError):
        _cost(run, True)


def test_plan_and_four_fresh_paired_initializations(tmp_path):
    assert yaml.safe_load((ROOT / CONFIG).read_bytes()) == PLAN
    assert list(MODES) == PLAN["train"] and PLAN["candidate"] == "turn"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        datasets, options, receipt, rows = prepare(True, git_head(), tmp_path, qualification=False)
    finally:
        torch.set_num_threads(threads)
    assert not rows and receipt["new"] == list(MODES)
    assert any(row["speaker_ids_int"].tolist() == [0, 0, 1, 0] for row in datasets["train"])
    assert options["binding"] == receipt["binding_sha256"]
    inits = receipt["initializations"]
    assert inits["speaker"] == inits["turn"] == inits["self_only"]
    assert len({i["shared_sha256"] for i in inits.values()}) == 1
    assert inits["original"]["all_sha256"] != inits["speaker"]["all_sha256"]
    assert inits["original"]["seeds"]["original"] == PLAN["graph_seed_original"]
    assert len(receipt["signatures"]) == 4
    # The old and new verifiers must reject each other's protocol.
    with pytest.raises(ValueError):
        old_bundle._compute(receipt, {}, {}, [])
    with pytest.raises(ValueError):
        _compute(dict(receipt, arms=old_bundle.ARMS), {}, {}, [])
    with pytest.raises(ValueError):
        _compute(dict(receipt, hold=dict(receipt["hold"], test_forward_count=1)), {}, {}, [])
