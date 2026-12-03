"""Run explicitly, in a dedicated pytest process for the frozen source guards."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch

from scripts.runtime.multidag_cl_chain04.checks import certify_weights, new_model, step_rows
from scripts.runtime.multidag_cl_chain04.cli import _verify_seed_result
from scripts.runtime.multidag_cl_chain04.evaluate import _scores, best_predictions
from scripts.runtime.multidag_cl_chain04.integration import FEATURES, PTrack
from scripts.runtime.multidag_cl_chain04.synthetic import fixture


CPU = torch.device("cpu")


@pytest.mark.parametrize("seed", [42, 100])
def test_observation_is_opt_in(seed):
    interface = PTrack(new_model(seed, deploy=True).eval())
    inputs, _ = fixture(CPU, lengths=(8, 5))
    for operation in (interface.dense, interface.scan):
        old = operation(**inputs)
        new, views = operation(**inputs, observe=True)
        assert torch.equal(old.logits_ta, new.logits_ta)
        assert views.track_states.shape == views.strict_history.shape == (2, 8, 2, 4, 384)
        assert views.history_block_available.shape == (2, 8, 2, 4)
        assert views.speaker_slot[1, 5:].tolist() == [-1, -1, -1]
        assert not views.history_speaker_seen[:, 0].any()
        assert not views.h0.requires_grad
    raw = interface.initial_state()
    observed = interface.initial_state(track_support=True)
    assert raw.storage_bytes()["support"] == 0
    for turn in step_rows(inputs)[0]:
        a, raw = interface.step(raw, **turn)
        b, observed, views = interface.step(observed, **turn, observe=True)
        assert torch.equal(a, b) and torch.equal(raw.sums, observed.sums)
        assert raw.storage_bytes()["sums"] == 12288
        assert observed.storage_bytes()["support"] == 8


def test_invalid_call_does_not_write_even_to_caller_owned_tensors():
    interface = PTrack(new_model(100, deploy=True).eval())
    inputs, _ = fixture(CPU, lengths=(8,))
    state = interface.initial_state(track_support=True)
    turn = step_rows(inputs)[0][0]
    _, next_state, view = interface.step(state, **turn, observe=True)
    with torch.inference_mode():
        view.history_block_available.fill_(True)
    assert not state.support.any() and not next_state.support.any()
    with pytest.raises(ValueError, match="invalid persisted"):
        interface.step(replace(next_state, count=0), **turn)
    with pytest.raises(ValueError, match="FP32 without autocast"):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            interface.step(next_state, **turn)
    assert next_state.count == 1 and not next_state.sums.any()


def test_original_state_metadata_types_and_training_mode():
    model = new_model(42)
    best = {"model_state_dict": cpu_snapshot(model.state_dict())}
    deploy = cpu_snapshot(model.deployment().state_dict())
    impostor = deepcopy(deploy)
    impostor["_extra_state"]["w100_fixture"] = 0
    with pytest.raises(ValueError, match="metadata types"):
        certify_weights(42, best, impostor, CPU)
    with pytest.raises(ValueError, match="eval mode"):
        PTrack(model).initial_state()


def test_prediction_certifier_on_synthetic_980_key_dev_population():
    model = new_model(100).eval()
    dense = PTrack(model)
    adapter = PTrack(model.deployment())
    batch = synthetic_batch([49] * 20)
    samples = [
        {**{k: batch[k][i] for k in (*FEATURES, "speaker_ids_int", "labels")}, "dialogue_id": did,
         "utterance_ids": tuple(batch["utterance_ids"][i]), "split": "dev"}
        for i, did in enumerate(batch["dialogue_ids"])
    ]
    tape = {"dev": {"1": [{"dialogue_ids": batch["dialogue_ids"][i:j], "valid_targets": (j - i) * 49}
                          for i, j in ((0, 16), (16, 20))]}}
    predictions = []
    for group in (samples[:16], samples[16:]):
        logits = dense.dense(**checked_input(collate(group), CPU)).logits_ta
        for i, sample in enumerate(group):
            for t, uid in enumerate(sample["utterance_ids"]):
                values = logits[i, t]
                predictions.append({"utterance_id": uid, "dialogue_id": sample["dialogue_id"], "position": t,
                                    "speaker": int(sample["speaker_ids_int"][t]), "true_label": int(sample["labels"][t]),
                                    "logits": values.tolist(), "predicted_label": int(values.argmax())})
    labels = torch.tensor([r["true_label"] for r in predictions])
    scores = _scores(torch.tensor([r["logits"] for r in predictions], dtype=torch.float64), labels)
    run = {"predictions": predictions, "best": {"epoch": 1, **scores["metrics"]}}
    result = best_predictions(dense, adapter, samples, run, CPU, tape)
    assert result["required_pass"]
    assert len(result["predictions"]) == 980
    assert result["historical_dense"]["argmax_changes"] == 0
    assert result["historical_dense"]["all"]["outside"] == 0
    assert result["metrics"]["historical"]["metrics"]["accuracy"] == scores["metrics"]["accuracy"]
    _verify_seed_result("seed_100", {**result, "weights": {"seed": 100}})
    predictions[0]["logits"] = [x + 0.002 for x in predictions[0]["logits"]]
    blocked = best_predictions(dense, adapter, samples, run, CPU, tape)
    assert not blocked["required_pass"]
    assert blocked["deployment_status"] == "BLOCKED_BY_HISTORICAL_DENSE"
    assert blocked["historical_dense"]["all"]["outside"] == 6
    assert blocked["historical_dense"]["argmax_changes"] == 0



def test_protocol_a_actor_overlap_uses_turn_speaker_not_dialogue_prefix():
    from types import SimpleNamespace
    from scripts.runtime.multidag_cl_chain04.history import protocol_a_actor_overlap

    def row(dialogue, speaker, split):
        return {"utterance_id": f"{dialogue}_{speaker}000", "dialogue_id": dialogue,
                "speaker": speaker, "split": split}

    rows = [row("Ses04F_impro01", s, "train") for s in "FM"] + [
        row("Ses04M_impro02", s, "dev") for s in "FM"]
    views = {s: SimpleNamespace(rows={r["utterance_id"]: r for r in rows}) for s in ("train", "dev")}
    assert protocol_a_actor_overlap(views) == ["Ses04F", "Ses04M"]
    # Old prefix logic would find no overlap at all for these two dialogues.
    rows[1]["speaker"] = "F"
    with pytest.raises(ValueError, match="turn speaker differs"):
        protocol_a_actor_overlap(views)
    rows[1]["speaker"] = "M"
    del views["train"].rows[rows[1]["utterance_id"]]
    with pytest.raises(ValueError, match="actor overlap differs"):
        protocol_a_actor_overlap(views)
