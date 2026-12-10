from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.v2_r02_cs_analysis import _step_check, classification_verdict
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_r02_cs.pairing import generator, replay_batch
from scripts.runtime.multidag_cl_v2_r02_cs.probe import qualification, resource_probe
from scripts.runtime.multidag_cl_v2_r02_cs.runtime import (
    Runtime, batch_turns, capture_first_affine, captured_affine, cross_session_loss,
)
from scripts.workflows.benchmarks.run_merc_v2_r02_cs import parse, synthetic_turns


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def runtime(enabled, *, zero=False):
    data = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    meta = synthetic_turns(data["train"])
    if zero:
        meta = {did: tuple(replace(t, session="Ses01", actor="Ses01" + t.actor[-1]) for t in turns)
                for did, turns in meta.items()}
    options = {"experiment": {"synthetic": True}, "data_identity": {}, "git_head": "fixture", "synthetic": True}
    instance = Runtime(data, **options, dialogues=meta, enabled=enabled)
    return instance, collate(list(data["train"])), data, options


def test_affine_equivalence_full_gradients_and_deployment():
    proof = qualification(torch.device("cpu"))
    assert proof["path_parity"]["required_pass"] and proof["optimizer_updates"] == 0
    assert proof["affine"]["max_abs_error"] < 1e-6
    errors = proof["affine"]["errors"]
    assert all(key in errors for key in ("classifier.0.weight", "classifier.0.bias", "classifier.2.weight",
        "classifier.2.bias", "classifier.5.weight", "classifier.5.bias", "left_evidence_gradient",
        "right_evidence_gradient", "graph_core.readouts.3.weight", "encoders.T.input.weight"))


def test_resource_path_is_synthetic_and_has_pairs():
    report = resource_probe(torch.device("cpu"), repeats=1)
    assert report["pairs"] > 0 and report["on"]["median_seconds"] > 0


def test_capture_cleanup_pad_exclusion_and_gradient_routing():
    run, batch, _, _ = runtime(True)
    model = run.model
    layer = model.classifier[0]
    with pytest.raises(RuntimeError, match="fixture"):
        with capture_first_affine(model.classifier):
            raise RuntimeError("fixture")
    assert not layer._forward_hooks
    with capture_first_affine(model.classifier) as captures:
        out, _ = run.forward_batch(batch, split="train")
    affine = captured_affine(captures, out.mask)
    assert not layer._forward_hooks and len(captures) == 1 and affine.shape[-1] == 300
    turns = batch_turns(batch, run.dialogues)
    edges, weights, proof = replay_batch(turns, generator("pairing"), generator("lambda"))
    assert proof["real_denominator"] == int(out.mask.sum()) == len(turns)
    edges = edges[:1]
    weights = weights[:1]
    loss = cross_session_loss(model.classifier, affine, out.mask, batch["labels"], edges, weights, generator("dropout"))
    aux = tuple(model.auxiliary_heads.parameters())
    gradients = torch.autograd.grad(loss, (affine, *aux), allow_unused=True)
    assert gradients[1:] == (None,) * len(aux)
    locations = gradients[0][out.mask].abs().sum(-1).nonzero().flatten().tolist()
    assert locations == sorted(edges[0]) and not gradients[0][~out.mask].any()
    with capture_first_affine(model.classifier) as new:
        assert not new
        run.forward_batch(batch, split="train")
    assert new[0] is not captures[0]
    with pytest.raises(ValueError, match="expected one"):
        captured_affine(new + captures, out.mask)


def _snapshot(run, step):
    model = state_digest({name: value.detach() for name, value in run.model.named_parameters()})
    optim = state_digest({f"{i}/{key}": val for i, state in run.optimizer.state_dict()["state"].items()
                         for key, val in state.items()})
    return model, optim, json_identity(training_rng_identity(run.device)), step["objective"]


def test_off_and_zero_update_match_the_v1_runtime_bitwise():
    off, batch, data, options = runtime(False)
    off_step = off.train_step(batch)
    expected = _snapshot(off, off_step)
    actual_v1 = CandidateRuntime(PRODUCT, data, **options)
    v1_step = actual_v1.train_step(batch)
    assert _snapshot(actual_v1, v1_step) == expected
    assert off_step["dropout"] == v1_step["dropout"] and not off.streams
    zero, _, _, _ = runtime(True, zero=True)
    states = zero.private_rng_state()
    zero_step = zero.train_step(batch)
    assert zero_step["cs"] == 0.0 and zero_step["pairing"]["zero_pair_reason"] == "SINGLE_SESSION"
    assert _snapshot(zero, zero_step) == expected
    assert all(torch.equal(states[key], s) for key, s in zero.private_rng_state().items())


def test_on_keeps_real_forward_main_rng_and_parameter_schema():
    off, batch, _, _ = runtime(False)
    frozen, _ = off.forward_batch(batch, split="train")
    main_rng = training_rng_identity(off.device)
    on, _, _, _ = runtime(True)
    with capture_first_affine(on.model.classifier) as captures:
        real, _ = on.forward_batch(batch, split="train")
    assert len(captures) == 1 and torch.equal(frozen.logits_ta, real.logits_ta)
    assert main_rng == training_rng_identity(on.device)
    assert list(off.model.state_dict()) == list(on.model.state_dict())
    assert list(off.model.deployment().state_dict()) == list(on.model.deployment().state_dict())
    assert on.parameter_count == 2326402 and on.deployment_parameter_count == 2325238
    step = on.train_step(batch)
    _step_check(step)
    assert step["pairing"]["pair_count"] > 0 and step["cs"] > 0
    altered = deepcopy(step)
    altered["objective"] += .2
    with pytest.raises(ValueError, match="update evidence"):
        _step_check(altered)


def test_mask_and_label_rejections():
    model, batch, _, _ = runtime(True)
    fake = deepcopy(batch)
    fake["labels"][~fake["attention_mask"]] = 0
    with pytest.raises(ValueError, match="padding"):
        model.train_step(fake)
    bad_valid = deepcopy(batch)
    bad_valid["labels"][bad_valid["attention_mask"]] = -100
    with pytest.raises(ValueError):
        model.train_step(bad_valid)
    assert not model.model.classifier[0]._forward_hooks and model.optimizer_steps == 0


def test_run_requires_approval_and_best_rules():
    with pytest.raises(SystemExit):
        parse(["run", "--experiment-date", "20261209", "--batch-id", "fixture", "--approved-head", "sha"])
    selection = ValidationCheckpointSelector()
    assert selection.update(epoch=1, val_weighted_f1=.71, val_loss=.9, global_step=1)
    assert selection.update(epoch=2, val_weighted_f1=.71, val_loss=.89, global_step=2)
    assert not selection.update(epoch=3, val_weighted_f1=.71, val_loss=.89, global_step=3)
    base = {"accuracy": .70, "weighted_f1": .70}
    for accuracy, f1, wanted in [(.71, .705, "STRONG_GO"), (.705, .705, "GO"), (.705, .70, "REVIEW"),
                                  (.701, .701, "REVIEW"), (.70, .70, "STOP")]:
        assert classification_verdict({"accuracy": accuracy, "weighted_f1": f1}, base)["status"] == wanted
