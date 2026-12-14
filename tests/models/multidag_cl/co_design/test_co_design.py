import math

import numpy as np
import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.co_design.model import (
    CoDesign, MODES, correction, dense_current, edge_values, hidden, load_deployment, pair_gate,
)
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.analysis.models.multidag_cl.co_design import contrasts, directions, performance_gate
from scripts.runtime.multidag_cl_co_design.online import Online
from scripts.runtime.multidag_cl_co_design.runtime import Runtime, directional_terms, train_population
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.training import classification_report
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_r03.objective import representations
from scripts.workflows.benchmarks.run_merc_co_design import recipe


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def sample():
    data = SyntheticDialogues("train")
    batch = collate([data[2], data[0]])
    return checked_input(batch, "cpu")


@pytest.fixture
def runtime():
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    _, support = train_population(datasets["train"], formal=False)
    return Runtime(datasets, arm="AB", recipe={**recipe(), "arm": "AB", "train_support": support},
                   data_identity={}, git_head="fixture", synthetic=True)


def test_projectors():
    gen = torch.Generator().manual_seed(101)
    u, delta = torch.randn(2, 19, 6, generator=gen, dtype=torch.float64)
    g = pair_gate(u)
    eye = torch.eye(6, dtype=u.dtype)
    edges = torch.triu_indices(6, 6, 1)
    incidence = eye[edges[0]] - eye[edges[1]]
    matrix = torch.einsum("ki,nk,kj->nij", incidence, edge_values(g), incidence) / 6
    trace = matrix.diagonal(dim1=-1, dim2=-2).sum(-1)
    torch.testing.assert_close(trace, 5 * edge_values(g).mean(-1))
    torch.testing.assert_close(correction(delta, g, "pair"), (matrix @ delta[..., None])[..., 0])
    torch.testing.assert_close(correction(delta, torch.ones_like(g), "pair"), correction(delta, g, "native"))
    perm = [5, 2, 0, 1, 4, 3]
    torch.testing.assert_close(correction(delta[..., perm] + 5, pair_gate(u[..., perm] + 20), "pair"),
                               correction(delta, g, "pair")[..., perm])
    spectrum = torch.linalg.eigvalsh(matrix)
    assert torch.all(spectrum[:, 1:] >= .25) and torch.all(spectrum[:, 1:] <= 1)
    assert not torch.equal(correction(delta, g, "pair"), correction(delta, g, "scalar"))


@pytest.mark.parametrize("arm", ["AB", "S+B"])
def test_native_dropout_mask_and_transactions(runtime, sample, arm):
    original = DeepIntegrated003(PRODUCT)
    candidate = CoDesign(original, {"arm": arm})
    out = original.eval()(**sample)
    candidate.train()
    full = out.h_ta.detach()
    c = dense_current(candidate.graph_core, full)
    c_hid, v_hid = hidden(candidate.classifier, c), hidden(candidate.classifier, full)
    before = training_rng_identity(torch.device("cpu"))
    with torch.random.fork_rng(devices=[]), observe_dropout(original.classifier[4]) as original_calls:
        mask = original.classifier[4](torch.ones_like(v_hid))
        v_native = original.classifier[5](v_hid * mask)
        u = original.classifier[5](c_hid * mask)
        u0 = original.classifier[5](c_hid)
        native_after = training_rng_identity(torch.device("cpu"))
    assert training_rng_identity(torch.device("cpu")) == before
    with torch.random.fork_rng(devices=[]), observe_dropout(candidate.classifier[4]) as calls:
        observed = candidate.classifier(full)
        assert training_rng_identity(torch.device("cpu")) == native_after
    expected = u + correction(v_native - u, pair_gate(u0), MODES[arm][0])
    expected[:, :1] = v_native[:, :1]
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    assert original_calls == calls == [{"shape": [2, 4, 300], "training": True}]
    assert tuple(candidate.named_parameters())[0][1] is tuple(original.named_parameters())[0][1]
    assert original.state_dict().keys() == candidate.state_dict().keys()
    assert [id(p) for p in runtime.model.parameters()] == [id(p) for p in runtime.optimizer.param_groups[0]["params"]]


@pytest.mark.parametrize("arm", ["AB", "B", "S+B", "A+U"])
def test_isolated_history_gradient(sample, arm):
    model = CoDesign(DeepIntegrated003(PRODUCT), {"arm": arm}).eval()
    out = model(**sample)
    c, s, o = representations(model, out, sample["speaker_ids_int"])
    torch.testing.assert_close((c + s + o)[out.mask], out.h_ta[out.mask], atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(dense_current(model.graph_core, out.h_ta)[out.mask], c[out.mask], atol=0, rtol=0)
    h = (s + o)[0, 2:3]
    labels = torch.tensor([3])
    loss = directional_terms(model.classifier, c[0, 2:3], h, labels, MODES[arm][0]).mean()
    classifiers = tuple(model.classifier.parameters())
    readouts = tuple(model.graph_core.readouts.parameters())
    c_grad, h_grad, x_grad, *gradient = torch.autograd.grad(
        loss, (c, h, out.layer_states[0], *classifiers, *readouts), allow_unused=True)
    assert c_grad is None and all(g is None for g in gradient[:len(classifiers)])
    assert h_grad.norm() > 0 and all(g is not None and g.norm() > 0 for g in gradient[len(classifiers):])
    assert x_grad[0, :2].norm() > 0
    assert torch.count_nonzero(x_grad[0, 2:]) == torch.count_nonzero(x_grad[1]) == 0
    # Keep stop-gradient coordinates fixed in the finite-difference experiment.
    c1, h1 = c[0, 2:3].detach().double(), h.detach().double()
    direction = (h_grad / h_grad.norm()).double()
    model.classifier.double()
    f = lambda value: float(directional_terms(model.classifier, c1, value, labels, MODES[arm][0]).mean())
    finite_difference = (f(h1 + 1e-5 * direction) - f(h1 - 1e-5 * direction)) / 2e-5
    assert math.isclose(finite_difference, float(h_grad.norm()), rel_tol=2e-3, abs_tol=2e-5)


def test_zero_history_loss_and_off(runtime, sample):
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    off = Runtime(datasets, arm="OFF", recipe={"arm": "OFF"}, data_identity={}, git_head="fixture", synthetic=True)
    assert type(off.model) is DeepIntegrated003
    baseline = DeepIntegrated003(PRODUCT).eval()
    off.model.eval()
    assert torch.equal(off.model(**sample).logits_ta, baseline(**sample).logits_ta)
    short = {**datasets["train"][0]}
    for key, value in short.items():
        if isinstance(value, torch.Tensor) or key == "utterance_ids":
            short[key] = value[:1]
    runtime.dialogues[short["dialogue_id"]] = (
        short["dialogue_id"], short["utterance_ids"], tuple(short["speaker_ids_int"].tolist()), tuple(short["labels"].tolist()))
    losses, _, stats, history, _ = runtime.compute_update(collate([short]))
    assert not stats["support"] and history is None and losses["direction_risk"].item() == 0
    assert off.model.get_extra_state() == baseline.get_extra_state()


@pytest.mark.parametrize("arm", ["AB", "A", "B", "S+B", "A+U"])
def test_dense_and_recipe_bound_deployment(sample, arm):
    base = DeepIntegrated003(PRODUCT).eval()
    model = CoDesign(base, {"arm": arm}).eval()
    ordinary = base(**sample).logits_ta
    out = model(**sample)
    assert torch.equal(out.logits_ta[:, 0], ordinary[:, 0])
    assert not torch.count_nonzero(out.logits_ta[~out.mask])
    if arm == "B":
        assert torch.equal(out.logits_ta, ordinary)
    shortened = {key: value[:1, :2] if value.ndim > 1 else value.new_tensor([2]) for key, value in sample.items()}
    prefix = model(**shortened).logits_ta
    torch.testing.assert_close(out.logits_ta[:1, :2], prefix, atol=2e-6, rtol=2e-5)
    changed = {**sample, "speaker_ids_int": sample["speaker_ids_int"] + 500}
    torch.testing.assert_close(out.logits_ta, model(**changed).logits_ta, rtol=0, atol=0)
    state = model.deployment().state_dict()
    restored = load_deployment(state, recipe=model.recipe)
    torch.testing.assert_close(out.logits_ta, restored(**sample).logits_ta, atol=0, rtol=0)
    for wrong in ("OFF", *[a for a in MODES if a not in (arm, "OFF")]):
        with pytest.raises(ValueError, match="identity mismatch"):
            load_deployment(state, recipe={"arm": wrong})
    online = Online(restored)
    torch.testing.assert_close(out.logits_ta, online.scan(**sample).logits_ta, rtol=2e-5, atol=3e-6)
    for i, length in enumerate(sample["lengths"]):
        state = online.initial_state()
        for pos in range(length):
            turn = {name: sample[name][i, pos] for name in ("text_features", "audio_features", "visual_features")}
            logit, state = online.step(state, speaker_id=int(sample["speaker_ids_int"][i, pos]), **turn)
            torch.testing.assert_close(logit, out.logits_ta[i, pos], rtol=2e-5, atol=3e-6)
    assert online.initial_state().count == 0


def test_dialogue_bootstrap_and_unsupported_directions():
    ids = [("d1", "u1"), ("d2", "u2"), ("d2", "u3")]
    y = np.asarray([0, 1, 2])
    assignments = {name: np.asarray(z) for name, z in {
        "V1": [1, 1, 3], "A": [0, 1, 3], "B": [1, 1, 2], "AB": [0, 1, 2],
    }.items()}
    results = contrasts(ids, y, assignments, repetitions=100)
    assert results["I_AB"]["accuracy"]["difference"] == pytest.approx(0)
    assert results["AB-V1"]["accuracy"]["difference"] == pytest.approx(2 / 3)
    assert len(results["AB-V1"]["leave_one_dialogue"]) == 2
    matrix = directions([{"true_label": 2, "position": 1, "logits": [0., 0., 1., 0., 0., 0.]}])
    assert matrix["strict"]["supported_pairs"] == 0 and matrix["strict"]["equal_pair_risk"] is None


def test_exact_same_best_gate():
    def result(labels, predicted):
        logits = np.eye(6)[predicted] * 8
        probabilities = np.exp(logits - 8)
        probabilities /= probabilities.sum(1, keepdims=True)
        loss = float(-np.log(probabilities[np.arange(len(labels)), labels]).mean())
        report = classification_report(labels, predicted, loss=loss)
        report["predictions"] = [{"utterance_id": f"u{i}", "dialogue_id": "d", "true_label": int(label),
                                  "predicted_label": int(p), "logits": z.tolist(), "probabilities": prob.tolist()}
                                 for i, (label, p, z, prob) in enumerate(zip(labels, predicted, logits, probabilities))]
        return {"Best": report, "E30": None}

    gold = np.arange(980) % 6
    for correct in (700, 701, 706):
        predicted = np.where(np.arange(980) < correct, gold, (gold + 1) % 6)
        gate = performance_gate(result(gold, predicted))
        assert gate["pass"] == (correct >= 701)
        assert gate["correct"] == correct
        assert gate["ideal_accuracy"] == (correct == 706)
    skewed = np.where(np.arange(980) < 701, 0, 1)
    gate = performance_gate(result(skewed, np.zeros(980, dtype=int)))
    assert gate["correct"] == 701 and not gate["pass"]
