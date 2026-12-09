from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.v2_r01_r.model import ARM, V2R01R
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.analysis.models.multidag_cl.v2_r01_r_analysis import _pair, classification_verdict, export, verify
from scripts.runtime.multidag_cl_e1.runtime import read_completed_arm, train_arm
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import (
    ValidationCheckpointSelector, load_checkpoint, save_checkpoint_atomic,
)
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import MODEL_INPUTS, SyntheticDialogues
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError, load_reference
from scripts.runtime.multidag_cl_v2_r01_r.runtime import Runtime, auxiliary_weights, objectives
from scripts.runtime.multidag_cl_v2_r01_r.spec import EPOCHS, STEPS, UPDATES, load_recipe
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import population
from scripts.workflows.benchmarks.run_merc_v2_r01_r import main


def runtime():
    return Runtime({split: SyntheticDialogues(split) for split in ("train", "dev")},
                   experiment={**HOLD, "arm": "V2-R01-R"}, data_identity={"kind": "synthetic"},
                   git_head="synthetic", synthetic=True)


def train_batch(subject):
    return collate([subject.dataset("train")[i] for i in range(3)])


def test_each_loss_has_the_registered_gradient_dependencies():
    subject = runtime()
    batch = train_batch(subject)
    out, ce = subject.forward_batch(batch, split="train")
    loss, _, _ = objectives(subject.model, out, batch["labels"], ce, 0)
    model = subject.model
    variables = [model.encoders["A"].input.weight, model.encoders["A"].factor.weight,
                 model.heads["A"].weight, model.pair_projections["AV"].weight, model.gates["AV"].weight,
                 model.history_readouts[0].weight, model.current_readout.weight, model.head.weight, out.current.values]
    main_path = torch.autograd.grad(loss["hard_ce"], variables, retain_graph=True, allow_unused=True)
    assert all(main_path[i] is not None for i in (0, 1, 3, 4, 5, 6, 7, 8))
    assert main_path[2] is None
    assert main_path[3].count_nonzero() and not main_path[4].count_nonzero()
    current = torch.autograd.grad(loss["current_ce"], variables, retain_graph=True, allow_unused=True)
    assert current[2] is None and current[5] is None
    assert all(current[i] is not None for i in (0, 1, 3, 4, 6, 7, 8))
    uni = torch.autograd.grad(loss["a_ce"], variables, retain_graph=True, allow_unused=True)
    assert uni[0] is not None and uni[2] is not None
    assert all(uni[i] is None for i in (1, 3, 4, 5, 6, 7, 8))
    past = torch.autograd.grad(out.relations[0, 1].sum(), out.current.values)[0]
    assert past[0, 0].count_nonzero() and not past[0, 1:].count_nonzero() and not past[1:].count_nonzero()
    subject.train_step(batch)
    assert model.pair_projections["AV"].weight.count_nonzero()
    subject.train_step(batch)
    assert model.gates["AV"].weight.grad.count_nonzero()


def test_auxiliary_support_missing_and_exact_schedule():
    subject = runtime()
    batch = train_batch(subject)
    inputs = {key: batch[key] for key in MODEL_INPUTS}
    mask = batch["attention_mask"].bool()
    availability = torch.zeros((*mask.shape, 3), dtype=torch.bool)
    availability[0, 0, 0] = True
    output = subject.model(**inputs, availability=availability)
    main, _ = masked_cross_entropy(output.logits_ta, batch["labels"], mask)
    losses, supports, _ = objectives(subject.model, output, batch["labels"], main, 0)
    assert supports == {"hard_ce": int(mask.sum()), "a_ce": 1, "v_ce": 0, "t_ce": 0, "current_ce": 1}
    assert losses["v_ce"].item() == 0 and losses["v_ce"].requires_grad
    assert losses["t_ce"].item() == 0 and losses["t_ce"].requires_grad
    torch.testing.assert_close(losses["uni_ce"], losses["a_ce"] / 3)
    output = subject.model(**inputs, availability=torch.zeros_like(availability))
    main, _ = masked_cross_entropy(output.logits_ta, batch["labels"], mask)
    empty, supports, _ = objectives(subject.model, output, batch["labels"], main, 0)
    assert supports["current_ce"] == 0 and empty["current_ce"].item() == 0 and empty["current_ce"].requires_grad
    assert auxiliary_weights(0) == auxiliary_weights(20) == (.15, .15)
    assert auxiliary_weights(21) == pytest.approx((.15 - .10 / 21, .15 * 20 / 21))
    assert auxiliary_weights(40) == pytest.approx((.15 - .10 * 20 / 21, .15 / 21))
    assert auxiliary_weights(41) == auxiliary_weights(209) == pytest.approx((.05, 0))
    subject.optimizer_steps = 40
    assert subject.train_step(batch)["current_ce"] is not None
    assert subject.train_step(batch)["current_ce"] is None
    settings = subject.optimizer.param_groups[0]
    assert isinstance(subject.optimizer, torch.optim.AdamW)
    assert [settings[k] for k in ("lr", "betas", "eps", "weight_decay", "foreach")] == [
        .0005, (.9, .999), .000001, 0., False]
    subject.optimizer_steps = UPDATES
    with pytest.raises(ValueError, match="budget"):
        subject.train_step(batch)


def test_optimizer_clip_and_nonfinite_reject_before_commit():
    subject = runtime()
    batch = train_batch(subject)
    parameter = subject.model.head.bias
    handle = parameter.register_hook(lambda gradient: gradient * 1e5)
    row = subject.train_step(batch)
    handle.remove()
    grad_norm = sum(p.grad.double().square().sum() for p in subject.model.parameters() if p.grad is not None).sqrt()
    assert row["clipped"] and row["gradient_norm"] > 5 and float(grad_norm) <= 5.00001
    handle = parameter.register_hook(lambda gradient: gradient * float("nan"))
    before = parameter.detach().clone()
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            subject.train_step(batch)
    finally:
        handle.remove()
    assert subject.optimizer_steps == 1 and torch.equal(before, parameter)


def test_resume_equivalent_to_continuous_and_rejects_changed_schedule(tmp_path):
    uninterrupted = runtime()
    direct = train_arm(uninterrupted, tmp_path / "direct", epochs=3)
    run = tmp_path / "resumed"
    assert train_arm(runtime(), run, epochs=3, stop_after=1) is None
    checkpoint = run / "checkpoints/last_model.pt"
    initial = load_checkpoint(checkpoint, torch.device("cpu"))
    wrong = deepcopy(initial)
    wrong["history"][0]["steps"][0]["current_weight"] = 1.
    bad = tmp_path / "bad.pt"
    save_checkpoint_atomic(bad, wrong)
    with pytest.raises(ValueError, match="schedule"):
        runtime().resume(bad)
    continued = runtime()
    result = train_arm(continued, run, epochs=3, resume=True)
    assert read_completed_arm(continued, run, epochs=3) == result
    assert direct["Best"] == result["Best"] and direct["E30"] == result["E30"]
    after = load_checkpoint(checkpoint, torch.device("cpu"))
    baseline = load_checkpoint(tmp_path / "direct/checkpoints/last_model.pt", torch.device("cpu"))
    assert after["selector"] == baseline["selector"] and after["batch_pairing"] == baseline["batch_pairing"]
    assert torch.equal(after["rng_state"]["torch"], baseline["rng_state"]["torch"])
    for key, value in after["model_state_dict"].items():
        other = baseline["model_state_dict"][key]
        assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
    for left, right in zip(after["optimizer_state_dict"]["state"].values(),
                           baseline["optimizer_state_dict"]["state"].values()):
        assert all(torch.equal(left[k], right[k]) for k in left)
    deploy = V2R01R()
    deploy.load_state_dict(load_checkpoint(run / "checkpoints/deploy_state_dict.pt", torch.device("cpu")))
    assert len(deploy.heads) == 3


def test_selection_and_scientific_verdict_boundaries():
    selector = ValidationCheckpointSelector()
    assert selector.update(epoch=1, val_weighted_f1=.4, val_loss=.9)
    assert selector.update(epoch=2, val_weighted_f1=.4, val_loss=.8)
    assert not selector.update(epoch=3, val_weighted_f1=.4, val_loss=.8)
    assert selector.update(epoch=4, val_weighted_f1=.5, val_loss=.99)
    assert selector.best.epoch == 4
    baseline = {"accuracy": .70, "weighted_f1": .68}
    for acc, wf, desired in ((.71, .685, "STRONG_GO"), (.705, .685, "GO"), (.706, .68, "REVIEW"),
                             (.703, .681, "REVIEW"), (.703, .68, "STOP"), (.7, .68, "STOP"),
                             (.697, .69, "STOP"), (.7, .686, "REVIEW")):
        assert classification_verdict({"accuracy": acc, "weighted_f1": wf}, baseline)["status"] == desired
    assert classification_verdict(baseline, baseline, valid=False)["status"] == "INVALID"
    assert classification_verdict(baseline, None)["status"] == "NOT_EVALUATED"
    assert classification_verdict({"accuracy": float("nan"), "weighted_f1": 1.}, baseline)["status"] == "INVALID"


def test_paired_analysis_reports_repair_damage_and_pp():
    expected = [("a", "one", 0), ("b", "one", 1), ("c", "two", 1), ("d", "two", 0)]
    table = defaultdict(list)
    common = {"weighted_f1": .5, "macro_f1": .5, "uar": .5}
    table["overall_metrics"] = [dict(common, arm=PRODUCT, endpoint="Best", accuracy=.25),
                               dict(common, arm=ARM, endpoint="Best", accuracy=.5)]

    def details(classes):
        return [{"true_label_id": target, "predicted_label_id": pred, "shift_group": "NO_HISTORY",
                 "nll": .5, "brier": .5, "confidence": .5}
                for (_, _, target), pred in zip(expected, classes)]

    _pair(table, "Best", details([1, 0, 0, 0]), details([0, 1, 0, 1]), expected)
    row = table["r_d_net"][0]
    assert (row["r"], row["d"], row["net"], row["support"]) == (2, 1, 1, 4)
    acc = next(row for row in table["paired_bootstrap"] if row["metric"] == "accuracy")
    assert acc["delta_pp"] == 25 and len(acc["draw_sha256"]) == 64


def test_reference_unavailable_mismatch_and_recipe(tmp_path):
    missing, wrong = tmp_path / "missing.tar.gz", tmp_path / "wrong.tar.gz"
    assert load_reference(missing, missing)[0]["status"] == "ASSET_UNAVAILABLE"
    assert main(["history-check", "--paired-archive", str(missing), "--original-archive", str(missing)]) == 3
    wrong.write_bytes(b"synthetic nonmatching archive")
    with pytest.raises(ReferenceError, match="SHA"):
        load_reference(wrong, missing)
    assert main(["history-check", "--paired-archive", str(wrong), "--original-archive", str(missing)]) == 4
    assert (EPOCHS, STEPS, UPDATES) == (30, 7, 210)
    config = load_recipe()
    path = tmp_path / "unknown.yaml"
    config["training"]["epochs"] = 2
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="locked"):
        load_recipe(path)


def test_actual_cli_smoke_analysis_and_no_overwrite(tmp_path, capsys):
    args = ["--experiment-date", "20261209", "--batch-id", "fixture", "--synthetic-root", str(tmp_path)]
    command = ["smoke", *args, "--epochs", "2"]
    assert main(command) == 0
    status = capsys.readouterr().out.splitlines()[-1]
    path = Path(json.loads(status)["archive_path"])
    assert verify(path)["updates"] == 2
    assert verify(path)["classification"]["status"] == "NOT_EVALUATED"
    directory = path.with_name("fixture")
    alternate = path.with_name("recovered.tar.gz")
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    group = path.parents[2]
    result = json.loads((group / "runs/v2_r01_r_s100_fixture/result.json").read_text(encoding="utf-8"))
    identity = json.loads((directory / "identity.json").read_text(encoding="utf-8"))
    checked = export(directory, alternate, result=result, dev=datasets["dev"], expected=population(datasets)["dev"],
                     identity=identity, preflight={}, tape={}, reference=None)
    assert checked == verify(alternate) and checked["classification"]["status"] == "NOT_EVALUATED"
    assert main(["status", *args]) == 0
    assert main(["verify", str(path)]) == 0
    assert main(command) == 5
    assert main(["preflight", "--experiment-date", "20261209", "--batch-id", "never",
                 "--approved-head", "invalid"]) == 5
