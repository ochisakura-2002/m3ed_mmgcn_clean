from copy import deepcopy

import numpy as np
import pytest
import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.fusion.model import FusionTAV
from scripts.runtime.multidag_cl_e1.runtime import E1Runtime, InvalidRun, device_parity, read_completed_arm, train_arm
from scripts.runtime.multidag_cl_e1.spec import ARMS, CONTROL, EXPECTED_PARAMETERS, arm_config, load_arm_config
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_fusion.spec import make_final_config
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector, load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.training import PROTOCOL
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import MODEL_INPUTS, SyntheticDialogues
from tests.models.multidag_cl.tav_full_audit_v1.conftest import artifact_dir


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def synthetic():
    return {split: SyntheticDialogues(split) for split in ("train", "dev")}


def runtime(arm, datasets, *, pairing=None):
    return E1Runtime(make_final_config("F0", 100), datasets, arm, experiment={"arm": arm, "mode": "synthetic"},
                     pairing=pairing, device="cpu", synthetic_only=True, git_head="synthetic-test",
                     data_identity={"kind": "synthetic_train_dev_only"})


def assert_identical(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_identical(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for one, two in zip(left, right):
            assert_identical(one, two)
    else:
        assert left == right


def test_runtime_paired_init_rng_tape_and_hold(synthetic):
    off = runtime(CONTROL, synthetic)
    assert type(off.model) is FusionTAV
    candidates = [runtime(arm, synthetic) for arm in ARMS]
    digest = off.initialization["shared_initial_state_sha256"]
    rng = off.initialization["training_rng_identity"]
    tape = off.audit_sampler(None, epochs=3)
    for candidate in candidates:
        assert candidate.initialization["shared_initial_state_sha256"] == digest
        assert candidate.initialization["training_rng_identity"] == rng
        assert candidate.audit_sampler(None, epochs=3) == tape
        assert candidate.parameter_count == EXPECTED_PARAMETERS[candidate.arm]
        assert candidate.optimizer.param_groups[0]["foreach"] is False
        assert candidate.optimizer.param_groups[0]["lr"] == PROTOCOL["optimizer"]["learning_rate"]
        with pytest.raises(ValueError, match="Test|split"):
            candidate.loader("test")
        with pytest.raises(ValueError, match="Test|split"):
            candidate.evaluate(split="test")
    assert candidates[0].initialization == candidates[1].initialization
    assert candidates[2].initialization == candidates[3].initialization
    assert device_parity(off, candidates)["training_dropout_rng"] == "EXACT_DIGEST"
    assert training_rng_identity("cpu") == rng
    with pytest.raises(InvalidRun, match="unsmoothed"):
        E1Runtime(make_final_config("F0", 100), synthetic, "B", experiment={}, synthetic_only=True,
                  device="cpu", train_label_smoothing=0.1)


def test_runtime_resume_and_strict_deployment(artifact_dir, synthetic):
    expected = runtime(CONTROL, synthetic)
    control = train_arm(expected, artifact_dir / "ctrl", epochs=2)
    pairing = control["batch_pairing"]
    assert runtime("B", synthetic).audit_sampler(pairing, epochs=2)["train"]
    continuous = artifact_dir / "continuous"
    interrupted = artifact_dir / "interrupted"
    result = train_arm(runtime("B", synthetic, pairing=pairing), continuous, epochs=2)
    assert train_arm(runtime("B", synthetic, pairing=pairing), interrupted, epochs=2, stop_after=1) is None
    assert not (interrupted / "result.json").exists()
    with pytest.raises(InvalidRun, match="identical E1 recipe"):
        train_arm(runtime("B0", synthetic, pairing=pairing), interrupted, epochs=2, resume=True)
    resumed = train_arm(runtime("B", synthetic, pairing=pairing), interrupted, epochs=2, resume=True)
    assert resumed["Best"] == result["Best"]
    assert resumed["E30"] == result["E30"]
    a, b = [load_checkpoint(path / "checkpoints/last_model.pt", torch.device("cpu"))
            for path in (continuous, interrupted)]
    for key in ("model_state_dict", "rng_state", "optimizer_state_dict", "selector", "batch_pairing"):
        assert_identical(a[key], b[key])
    assert a["optimizer_steps"] == 2
    for row in result["history"]:
        step = row["steps"][0]
        expected_objective = step["hard_ce"] + 0.10 * step["text_ce"] + 0.15 * step["extra_ce"]
        assert step["objective"] == pytest.approx(expected_objective, abs=1e-6)
        assert row["fit"]["valid_target_count"] == step["valid_targets"]
        assert step["gradient_routing_sample"]["graph_core"]["text_grad_tensors"] == 0
        assert step["gradient_routing_sample"]["graph_core"]["extra_grad_tensors"] == 0
    assert len(result["Best"]["mechanism"]) == len(result["Best"]["predictions"])
    assert result["Best"]["diagnostic_losses"]["hard_ce"] == result["Best"]["metrics"]["loss"]
    assert result["deployment_parameter_count"] == EXPECTED_PARAMETERS[CONTROL]
    checked = runtime("B", synthetic, pairing=pairing)
    assert read_completed_arm(checked, continuous, epochs=2) == result
    f0_state = load_checkpoint(continuous / "checkpoints/deploy_state_dict.pt", torch.device("cpu"))
    deployed = FusionTAV(make_final_config("F0", 100)).eval()
    deployed.load_state_dict(f0_state, strict=True)
    assert all(not key.startswith("e1.") for key in f0_state)
    best = load_checkpoint(continuous / "checkpoints/best_model.pt", torch.device("cpu"))
    checked.model.load_state_dict(best["model_state_dict"], strict=True)
    checked.model.eval()
    batch = collate([synthetic["dev"][0], synthetic["dev"][1]])
    inputs = {key: batch[key] for key in MODEL_INPUTS}
    with torch.no_grad():
        output = checked.model(**inputs)
        assert torch.equal(output.logits_ta, deployed(**inputs).logits_ta)
        assert output.auxiliary is None
    wrong = deepcopy(a)
    wrong["test_checkpoint_selection_count"] = 1
    with pytest.raises(ValueError, match="Test HOLD"):
        checked.validate_checkpoint(wrong)
    wrong = deepcopy(a)
    wrong["selector"]["best"]["val_loss"] += 1
    with pytest.raises(InvalidRun, match="selector"):
        checked.validate_checkpoint(wrong)
    with (continuous / "checkpoints/deploy_state_dict.pt").open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(InvalidRun, match="checkpoint identity differs"):
        read_completed_arm(checked, continuous, epochs=2)


def test_config_and_frozen_selector(artifact_dir):
    config = artifact_dir / "arm.yaml"
    for arm in (CONTROL, *ARMS):
        raw = arm_config(arm)
        config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert load_arm_config(config) == raw
        assert raw["enabled"] is (arm in ARMS)
    config.write_text(yaml.safe_dump({**raw, "seed": 100.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen contract"):
        load_arm_config(config)
    selector = ValidationCheckpointSelector()
    assert selector.update(epoch=4, val_weighted_f1=0.5, val_loss=0.8)
    assert selector.update(epoch=2, val_weighted_f1=0.5, val_loss=0.7)
    assert not selector.update(epoch=3, val_weighted_f1=0.5, val_loss=0.7)
    assert selector.update(epoch=5, val_weighted_f1=0.51, val_loss=0.9)
    assert selector.best.epoch == 5


def test_resume_after_uncommitted_run_initialization(artifact_dir, synthetic):
    run = artifact_dir / "owned_run"
    run.mkdir()
    unexpected = run / "unexpected.txt"
    unexpected.write_text("preserve", encoding="utf-8")
    with pytest.raises(InvalidRun, match="cannot be overwritten"):
        train_arm(runtime("A0", synthetic), run, epochs=1, resume=True)
    assert unexpected.read_text(encoding="utf-8") == "preserve"
    recoverable = artifact_dir / "before_identity_commit"
    recoverable.mkdir()
    (recoverable / "run_identity.json.tmp").write_text("partial", encoding="utf-8")
    assert train_arm(runtime("A0", synthetic), recoverable, epochs=1, resume=True)["optimizer_steps"] == 1
