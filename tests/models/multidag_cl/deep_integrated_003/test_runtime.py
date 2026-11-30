from pathlib import Path
from uuid import uuid4
import shutil

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, read_completed
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH, ROOT, load_recipe
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector, load_checkpoint
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues


@pytest.fixture(autouse=True, scope="module")
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def artifact():
    parent = (ROOT / "tmp/deep_integrated_003_test").resolve()
    path = parent / uuid4().hex
    path.mkdir(parents=True)
    yield path
    if path.resolve() != path or path.parent != parent:
        raise AssertionError("test output path escaped its parent")
    shutil.rmtree(path)


def runtime():
    return CandidateRuntime(PRODUCT, {split: SyntheticDialogues(split) for split in ("train", "dev")},
                            experiment={"fixture": "pytest"}, data_identity={"fixture": True},
                            git_head="synthetic_fixture", synthetic=True)


def test_recipe_and_exact_tie_break(artifact):
    recipe = load_recipe()
    assert recipe["training"]["epochs"] == 30 and recipe["training"]["steps_per_epoch"] == 7
    changed = artifact / "wrong.yaml"
    changed.write_bytes(CONFIG_PATH.read_bytes().replace(b"batch_size: 16", b"batch_size: 4"))
    with pytest.raises(ValueError, match="registered"):
        load_recipe(changed)
    select = ValidationCheckpointSelector()
    for epoch, weighted, ce in ((1, .6, 1.0), (2, .7, 1.4), (3, .7, .9), (4, .7, .9), (5, .69, .6)):
        select.update(epoch=epoch, val_weighted_f1=weighted, val_loss=ce, global_step=epoch * 7)
    assert select.best.epoch == 3


def test_diagnostic_preserves_parameter_gradients_mode_and_rng():
    active = runtime()
    batch = next(active.loader("train"))
    _, loss = active.forward_batch(batch, split="train")
    loss.backward()
    active.model.encoders["T"].eval()
    modes = [module.training for module in active.model.modules()]
    params = tuple(active.model.parameters())
    weights = [p.detach().clone() for p in params]
    grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
    before = training_rng_identity(active.device)
    report = active.diagnose()
    assert report["scale"]["q"]["rms"] > 0
    assert report["gradient"]["encoders.T"]["weighted_text_ce"]["norm"] > 0
    assert training_rng_identity(active.device) == before
    assert modes == [module.training for module in active.model.modules()]
    for parameter, weight, grad in zip(params, weights, grads):
        assert torch.equal(parameter, weight)
        assert (parameter.grad is None) if grad is None else torch.equal(parameter.grad, grad)
    assert active.optimizer_steps == 0 and not active.optimizer.state


def test_real_epoch_transaction_resume_and_duplicate_rejection(artifact):
    continuous, interrupted = artifact / "continuous", artifact / "interrupted"
    train_arm(runtime(), continuous, epochs=2)
    assert train_arm(runtime(), interrupted, epochs=2, stop_after=1) is None
    train_arm(runtime(), interrupted, epochs=2, resume=True)
    a, b = (read_completed(runtime(), run, epochs=2) for run in (continuous, interrupted))
    for key in ("Best", "E30", "best_epoch", "initialization", "batch_pairing", "optimizer_steps"):
        assert a[key] == b[key]
    for left, right in zip(a["history"], b["history"]):
        for key in ("dev", "fit", "diagnostic", "initial_diagnostic"):
            assert left[key] == right[key]
        assert [{k: v for k, v in step.items() if k != "update_seconds"} for step in left["steps"]] == [
            {k: v for k, v in step.items() if k != "update_seconds"} for step in right["steps"]]
    last1, last2 = (load_checkpoint(run / "checkpoints/last_model.pt", torch.device("cpu"))
                    for run in (continuous, interrupted))
    for key, tensor in last1["model_state_dict"].items():
        counterpart = last2["model_state_dict"][key]
        assert torch.equal(tensor, counterpart) if isinstance(tensor, torch.Tensor) else tensor == counterpart
    for index, values in last1["optimizer_state_dict"]["state"].items():
        for key, tensor in values.items():
            assert torch.equal(tensor, last2["optimizer_state_dict"]["state"][index][key])
    assert torch.equal(last1["rng_state"]["torch"], last2["rng_state"]["torch"])
    with pytest.raises(FileExistsError):
        train_arm(runtime(), continuous, epochs=2)
    with pytest.raises(ValueError, match="unfinished"):
        train_arm(runtime(), continuous, epochs=2, resume=True)


def test_runtime_refuses_development_split_outside_train_dev():
    active = runtime()
    with pytest.raises(ValueError):
        next(active.loader("test"))
    with pytest.raises(ValueError):
        active.evaluate(split="test")
    with pytest.raises(ValueError):
        active.test_loader()
