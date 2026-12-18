"""SYNTHETIC_ONLY native E1 interruption and recovery at all phase boundaries."""

from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pytest
import torch
import yaml

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_e1.runtime import _state_identity, train_arm
from scripts.runtime.multidag_cl_fusion.runtime import state_digest
from scripts.runtime.multidag_cl_merc_a006.binding import rng_digest
from scripts.runtime.multidag_cl_merc_i007.binding import PARENT, synthetic_data
from scripts.runtime.multidag_cl_merc_i007.recipe import recipe
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity


STOPS = (5, 10, 11, 29)
KEYS = ("v1r", "v1n", "v1ls", "pr", "an", "bn", "cn")


def stable_history(history):
    return [
        {**{key: value for key, value in epoch.items()
            if key not in ("seconds", "dev_seconds", "fit_seconds", "steps")},
         "steps": [{key: value for key, value in step.items() if key != "update_seconds"}
                   for step in epoch["steps"]]}
        for epoch in history
    ]


def transaction(checkpoint):
    moments = {f"{index}.{key}": value for index, state in checkpoint["optimizer_state_dict"]["state"].items()
               for key, value in state.items()}
    state = {
        "model": _state_identity(checkpoint["model_state_dict"]), "adam": state_digest(moments),
        "optimizer": checkpoint["optimizer_state_dict"]["param_groups"],
        "rng": rng_digest(checkpoint["rng_state"], cuda=False),
        "selector": checkpoint["selector"], "schedule": checkpoint["schedule"],
        "history_sha256": json_identity(stable_history(checkpoint["history"])),
        "tape": checkpoint["batch_pairing"], "step": checkpoint["optimizer_steps"],
    }
    if "best_checkpoint" in checkpoint:
        state["best"] = transaction(checkpoint["best_checkpoint"])
    return state


def fixture_runtime(key, directory, *, cls=None, epochs=30):
    module = import_module(f"scripts.runtime.multidag_cl_merc_i007_{key}.runtime")
    cfg = yaml.safe_load(Path(f"configs/multidag_cl/merc_i007_{key}/seed100.yaml").read_bytes())
    experiment = {**cfg, **HOLD, "scope": "synthetic", "synthetic_only": True,
                  "endpoint_epoch": epochs, "batch_id": f"syn_{key}_recovery"}
    runtime = (cls or module.Runtime)(synthetic_data(epochs), experiment=experiment,
                                     data_identity={"kind": "SYNTHETIC_ONLY"}, git_head=PARENT,
                                     synthetic=True, ledger=directory / "last_possible_update.json")
    return module, runtime


def test_schedule_phase_boundaries():
    steps = (1, 35, 36, 70, 71, 77, 140, 209, 210)
    assert [recipe("A-N", s, 690)["gamma"] for s in steps] == [.2, .2, .2 + .8 / 35, 1., 1., 1., 1., 1., 1.]
    assert [recipe("A-N", s, 690)["phase"] for s in steps] == [
        "early", "early", "ramp", "ramp", "late", "late", "late", "late", "late"]
    assert recipe("P-R", 210, 690)["aux_weight"] == .025
    assert recipe("V1-LS", 210, 600)["lr"] == .0005
    assert recipe("V1-N", 140, 600)["lr"] == pytest.approx(.0002625, abs=1e-18)
    for arm, lr_area in (("V1-R", .0715125), ("V1-N", .0715125), ("V1-LS", .105)):
        assert sum(recipe(arm, step, 690)["lr"] for step in range(1, 211)) == pytest.approx(lr_area, abs=1e-15)


@pytest.mark.parametrize("key", KEYS)
def test_continuous_and_segmented_native_schedule(key):
    torch.set_num_threads(1)
    start = perf_counter()
    base = Path("tmp/I007/recovery_cases") / f"{key}_{uuid4().hex}"
    continuous, interrupted = base / "continuous", base / "interrupted"
    module = import_module(f"scripts.runtime.multidag_cl_merc_i007_{key}.runtime")
    saved = {}

    class Capture(module.Runtime):
        def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
            improved = super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
            if epoch in STOPS:
                point = load_checkpoint(directory / "last_model.pt", torch.device("cpu"))
                saved[epoch] = transaction(point)
            return improved

    _, fresh = fixture_runtime(key, continuous, cls=Capture)
    uninterrupted = train_arm(fresh, continuous, epochs=30)
    assert len(saved) == len(STOPS) and uninterrupted["optimizer_steps"] == 210
    for index, stop in enumerate(STOPS):
        _, recovering = fixture_runtime(key, interrupted)
        assert train_arm(recovering, interrupted, epochs=30, resume=index > 0, stop_after=stop) is None
        checkpoint = load_checkpoint(interrupted / "checkpoints/last_model.pt", torch.device("cpu"))
        assert transaction(checkpoint) == saved[stop]
        ledger = json.loads((interrupted / "last_possible_update.json").read_bytes())
        assert ledger == {"step": 7 * stop, "recipe": json_identity(recovering.experiment)}
        assert not (interrupted / "result.json").exists()
        if index == 0:
            wrong_step = deepcopy(checkpoint)
            wrong_step["schedule"]["lr"] *= 2
            with pytest.raises(ValueError, match="schedule"):
                recovering.validate_last(wrong_step)
            altered = deepcopy(checkpoint)
            altered["optimizer_state_dict"]["state"][0]["exp_avg_sq"].flatten()[0] = -1
            with pytest.raises(ValueError, match="negative"):
                recovering.validate_last(altered)
            if key == "an":
                wrong_buffer = deepcopy(checkpoint)
                wrong_buffer["model_state_dict"]["recipe_step"].add_(1)
                with pytest.raises(ValueError, match="buffer"):
                    recovering.validate_last(wrong_buffer)
    _, reloaded = fixture_runtime(key, interrupted)
    resumed = train_arm(reloaded, interrupted, epochs=30, resume=True)
    assert resumed["optimizer_steps"] == 210
    assert stable_history(uninterrupted["history"]) == stable_history(resumed["history"])
    for endpoint in ("Best", "E30"):
        assert uninterrupted[endpoint] == resumed[endpoint]
    for file in ("last_model.pt", "best_model.pt", "deploy_state_dict.pt"):
        expected = load_checkpoint(continuous / "checkpoints" / file, torch.device("cpu"))
        observed = load_checkpoint(interrupted / "checkpoints" / file, torch.device("cpu"))
        assert (transaction(expected) == transaction(observed) if file != "deploy_state_dict.pt"
                else _state_identity(expected) == _state_identity(observed))
    assert module.read_completed(fresh, continuous, epochs=30) == uninterrupted
    assert module.read_completed(reloaded, interrupted, epochs=30) == resumed
    report = {
        "scope": "SYNTHETIC_ONLY", "arm": module.ARM, "seed": 100, "epochs": 30,
        "steps_per_epoch": 7, "updates_per_run": 210, "interruptions": list(STOPS),
        "deterministic_trajectory_sha256": json_identity(stable_history(resumed["history"])),
        "model_and_deployment_equivalent": True, "optimizer_and_rng_equivalent": True,
        "best_and_endpoints_equivalent": True, "strict_failure_checks": True,
        "train_targets_per_epoch": reloaded.pairing["population"]["train"]["utterances"],
        "checkpoint_sets": {"continuous": uninterrupted["checkpoints"], "resumed": resumed["checkpoints"]},
        "wall_seconds": perf_counter() - start,
    }
    (base / "recovery_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SYNTHETIC_ONLY recovery receipt {base / 'recovery_receipt.json'}", flush=True)
