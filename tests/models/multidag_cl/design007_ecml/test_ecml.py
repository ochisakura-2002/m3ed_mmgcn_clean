"""A1 acceptance against actual model, optimizer and transaction entry points."""

import json
import tarfile

import numpy as np
import pytest
import torch

from models.experimental.multidag_cl_design007_ecml import PARAMETERS, WEIGHT, conditional
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.design007_ecml_analysis import screen_result
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_design007_ecml.preflight import first_update
from scripts.runtime.multidag_cl_design007_ecml.runtime import Runtime, deployment_reload, load_deployment, objective
from scripts.runtime.multidag_cl_design003_p2.history import F0
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.workflows.benchmarks import run_merc_design007_ecml as workflow
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


@pytest.fixture
def runtime():
    torch.set_num_threads(1)
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    return Runtime(datasets, experiment={"fixture": True}, data_identity={"kind": "synthetic"},
                   git_head=workflow.BASE, synthetic=True)


def force_inversions(model):
    with torch.no_grad():
        model.classifier[2].bias.add_(3)
        model.classifier[5].bias[1].add_(5)


def test_dense_main_and_parameter_identity(runtime):
    batch = synthetic_batch([4, 2])
    measured = first_update(runtime, batch)
    assert measured["dry_targets"][0]["supported"] == 6
    assert measured["dry_targets"][1]["supported"] == 4
    assert measured["dropout_rng"][2][0]["shape"] == [2, 4, 300]
    assert (runtime.parameter_count, runtime.deployment_parameter_count) == PARAMETERS
    assert sum(p.numel() for p in runtime.auxiliary) == 1164
    assert not runtime.optimizer.state and runtime.optimizer_steps == 0


@pytest.mark.parametrize("index,target", [(0, "q"), (1, "h")])
def test_conditional_inversion_and_strict_gradient_routing(runtime, index, target):
    model = runtime.model
    force_inversions(model)
    batch = synthetic_batch([2])
    batch["labels"].zero_()
    visible = torch.zeros((1, 2, 3), dtype=torch.bool)
    visible[0, 1 - index] = True
    output, ce, total, item, _ = objective(runtime, batch, index, availability=visible)
    assert item.supported.tolist() == [[False, True]]
    assert item.counts()["common_pairs"] > 0 and item.loss > 0
    assert item.loss.dtype == total.dtype == torch.float64
    deficits = (item.reference[:, 1:] - item.reference[:, :1]).relu()
    gaps = (item.full[:, 1:] - item.full[:, :1]).relu()
    expected = (item.reference[:, 1:].softmax(-1) * deficits / (1 + deficits) * gaps).sum()
    torch.testing.assert_close(item.loss, expected)
    torch.testing.assert_close(total, ce.double() + WEIGHT * expected)
    w = model.classifier[0]
    params = [output.layer_states[0], w.weight, w.bias, model.classifier[2].weight,
              model.classifier[5].bias, *runtime.auxiliary]
    x, first, *detached = torch.autograd.grad(item.loss, params, allow_unused=True)
    assert all(grad is None for grad in detached)
    if target == "q":
        assert x[0, 1, -64:].abs().max() > 0
        assert torch.count_nonzero(x[0, 1, :-64]) == torch.count_nonzero(x[0, 0]) == 0
        assert torch.count_nonzero(first[:, :320]) == 0
    else:
        assert x[0, 0].abs().max() > 0
        assert torch.count_nonzero(x[0, 1]) == torch.count_nonzero(first[:, :384]) == 0


def test_actual_updates_cover_supported_and_empty_routes(runtime):
    force_inversions(runtime.model)
    batch = synthetic_batch([3, 1])
    batch["labels"][batch["attention_mask"]] = 0
    visible = batch["attention_mask"][..., None].expand(-1, -1, 3)
    aux = tuple(p.detach().clone() for p in runtime.auxiliary)
    rows = [runtime.train_step(batch, availability=mask)
            for mask in (visible, visible, torch.zeros_like(visible), torch.zeros_like(visible))]
    assert [row["target"] for row in rows] == ["q", "h", "q", "h"]
    assert [row["condition_counts"]["supported"] for row in rows] == [4, 2, 0, 0]
    assert all(row["condition"] > 0 for row in rows[:2])
    assert all(row["condition"] == 0 and row["objective"] == row["hard_ce"] for row in rows[2:])
    assert all(p.grad is None and p not in runtime.optimizer.state and torch.equal(p, old)
               for p, old in zip(runtime.auxiliary, aux))
    for index in (0, 1):
        output, _, _, item, _ = objective(runtime, batch, index, availability=torch.zeros_like(visible))
        grad, = torch.autograd.grad(item.loss, (output.layer_states[0],))
        assert torch.count_nonzero(grad) == 0


def test_zero_margin_has_zero_route_and_strict_deploy_rejects_bad_schema(runtime):
    batch = synthetic_batch([2])
    model = runtime.model.eval()
    inputs = checked_input(batch, runtime.device)
    out = model(**inputs)
    g = torch.zeros_like(out.h_ta[..., :300], requires_grad=True)
    with torch.no_grad():
        model.classifier[5].weight.zero_()
        model.classifier[5].bias.zero_()
    item = conditional(model, out, inputs["speaker_ids_int"], batch["labels"], g, "q", term=g)
    grad, = torch.autograd.grad(item.loss, (g,))
    assert item.loss == 0 and item.counts()["reference_pairs"] == 0
    assert torch.count_nonzero(grad) == 0
    deployed, _ = deployment_reload(model)
    corrupted = deployed.state_dict()
    corrupted["interaction.weight"] = corrupted["interaction.weight"].double()
    with pytest.raises(ValueError, match="shapes or dtypes"):
        load_deployment(corrupted, runtime.device)
    bad = checked_input(synthetic_batch([3, 2]), runtime.device)
    bad["speaker_ids_int"][0] = torch.tensor([4, -8, 9])
    with pytest.raises(ValueError, match="at most two"):
        deployed(**bad)


def test_exact_prespecified_best_score_boundary():
    ref = {"arm": PRODUCT, "endpoint": "Best", "valid_target_count": 980, "correct": 695,
           "weighted_f1": .705916268969, "accuracy": 695 / 980}
    best = {**ref, "arm": "A1", "weighted_f1": .710916268969}
    f0 = {**ref, "arm": F0, "correct": 693, "accuracy": 693 / 980, "weighted_f1": .69962663}
    tables = {"overall_metrics": [best], "historical_endpoints": [ref, f0],
              "r_d_net": [{"control": PRODUCT, "endpoint": "Best", "group": "ALL", "net": 0}]}
    assert screen_result(tables)["positive_best_signal"]
    best["weighted_f1"] -= 1e-12
    assert screen_result(tables)["mixed_overall_signal"]
    best.update(correct=696, weighted_f1=.71, accuracy=696 / 980)
    assert screen_result(tables)["positive_best_signal"]


def _run(action, name, *extra, mode=True):
    args = [action, "--date", "20261202", "--batch-id", name]
    if mode:
        args.extend(["--mode", "synthetic"])
    assert workflow.main([*args, *extra]) == 0
    return workflow.locate(workflow.parse(args))


def _state(paths):
    return json.loads((paths.manifest_root / "state.json").read_text(encoding="utf-8"))


def _last(paths):
    return load_checkpoint(workflow.run_dir(paths) / "checkpoints/last_model.pt", torch.device("cpu"))


def _same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for lvalue, rvalue in zip(left, right):
            _same(lvalue, rvalue)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    else:
        assert left == right


def test_real_epoch_and_analysis_recovery(monkeypatch):
    # Keep evidence in the task scratch directory, using ordinary mkdir on Windows.
    from uuid import uuid4

    monkeypatch.setattr(workflow, "LOCAL", workflow.LOCAL / "tests" / uuid4().hex[:8])
    clean = _run("smoke", "continuous", "--epochs", "2", mode=False)
    paused = _run("smoke", "recovered", "--epochs", "2", "--pause-after", "1", mode=False)
    assert _last(paused)["optimizer_steps"] == 1
    assert _state(paused)["phase"] == "TRAINING_INTERRUPTED"
    with pytest.raises(RuntimeError, match="after staging analysis"):
        _run("resume-training", "recovered", "--pause-analysis")
    checkpoint = _last(paused)
    result_path = workflow.run_dir(paused) / "result.json"
    digest = sha256_file(result_path)
    checkpoint_path = workflow.run_dir(paused) / "checkpoints/last_model.pt"
    checkpoint_file_digest = sha256_file(checkpoint_path)
    assert _state(paused)["phase"] == "ANALYSIS_INTERRUPTED"
    assert checkpoint["optimizer_steps"] == 2
    assert [row["steps"][0]["target"] for row in checkpoint["history"]] == ["q", "h"]
    original = _last(clean)
    for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "batch_pairing", "selector"):
        _same(original[key], checkpoint[key])
    _run("resume-analysis", "recovered")
    assert sha256_file(result_path) == digest and sha256_file(checkpoint_path) == checkpoint_file_digest
    published = _state(paused)
    assert published["phase"] == "PUBLISHED"
    archive = workflow.archived(paused)
    _run("collect", "recovered")
    assert workflow.main(["verify", str(archive)]) == 0
    with tarfile.open(archive, "r:gz") as bundle:
        sealed = json.load(bundle.extractfile("batch_state.json"))
        logs = json.load(bundle.extractfile("recovery_events.json"))
    assert sealed["phase"] == "ANALYSIS"
    assert [e["recovery"]["action"] for e in logs if "recovery" in e] == ["resume-training", "resume-analysis"]
    assert sum(e["phase"] == "TRAINING_COMPLETE" for e in published["events"]) == 1
