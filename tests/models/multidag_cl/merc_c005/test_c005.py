import json
from itertools import product

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.merc_c005.model import (
    ARM, PARAMETERS, change_pairs, helmert, make_model, pair_scores,
)
from models.multidag_cl.deep_integrated_003.model import PRODUCT, SQRT2, DeepIntegrated003
from scripts.analysis.models.multidag_cl.merc_c005 import evaluate_pairs, persistence_slopes
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_merc_c005.runtime import Runtime, edge_losses, joint_objective
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def inputs(*speakers):
    data = SyntheticDialogues("train")
    rows = [{**data[i], "speaker_ids_int": torch.tensor(s)}
            for i, s in zip((2, 1, 0), speakers)]
    return collate(rows)


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-12), (torch.float32, 2e-6)])
def test_enumerate_pair_distribution_and_gradient(dtype, atol):
    generator = torch.Generator().manual_seed(100)
    u = torch.randn(6, generator=generator, dtype=dtype, requires_grad=True)
    previous = torch.randn(6, generator=generator, dtype=dtype, requires_grad=True)
    contrast = torch.randn(5, 5, generator=generator, dtype=dtype, requires_grad=True)
    basis = helmert().to(dtype)
    torch.testing.assert_close(basis.T @ basis, torch.eye(5, dtype=dtype), atol=2e-7, rtol=0)
    torch.testing.assert_close(basis.sum(0), torch.zeros(5, dtype=dtype), atol=2e-7, rtol=0)
    force = basis @ contrast @ basis.T
    assert not torch.allclose(force, force.T)
    assert force.sum(0).abs().max() < 1e-6 and force.sum(1).abs().max() < 1e-6
    z, scores, _ = pair_scores(u, previous, force)
    enumerated = torch.stack([(previous[a].double() + u[b].double() + force[a, b].double()).exp()
                              for a, b in product(range(6), repeat=2)]).reshape(6, 6)
    pi = enumerated / enumerated.sum()
    error = (z.softmax(-1).double() - pi.sum(0)).abs()
    assert error.max() < atol
    assert z.argmax() == pi.sum(0).argmax()
    observed = scores.flatten().softmax(0).reshape(6, 6).double()
    torch.testing.assert_close(observed, pi, atol=atol, rtol=0)
    a, b = 2, 4
    marginal = -z.log_softmax(0)[b]
    conditional = -(previous + force[:, b]).log_softmax(0)[a]
    joint = -observed[a, b].log()
    assert abs(float(marginal + conditional - joint)) < atol
    ref = pi.sum(0) - F.one_hot(torch.tensor(b), 6)
    reverse = pi / pi.sum(0)
    grad_force = reverse * ref + 0.5 * (reverse[:, b] - F.one_hot(torch.tensor(a), 6))[:, None] * F.one_hot(torch.tensor(b), 6)
    grad = torch.autograd.grad(marginal + .5 * conditional, contrast)[0]
    torch.testing.assert_close(grad.double(), basis.double().T @ grad_force @ basis.double(), atol=atol, rtol=0)
    if dtype == torch.float64:
        direction = torch.randn(5, 5, generator=generator, dtype=dtype)

        def objective(matrix):
            c = basis @ matrix @ basis.T
            logits, _, _ = pair_scores(u, previous, c)
            return -logits.log_softmax(-1)[b] - .5 * (previous + c[:, b]).log_softmax(-1)[a]

        step = 1e-5
        finite_difference = (objective(contrast + step * direction) - objective(contrast - step * direction)) / (2 * step)
        torch.testing.assert_close(finite_difference, (grad * direction).sum(), atol=1e-9, rtol=0)
        print(json.dumps({"finite_difference_abs": float((finite_difference - (grad * direction).sum()).abs())}))
    print(json.dumps({"dtype": str(dtype), "max_marginal_abs": float(error.max()),
                      "max_marginal_rel": float((error / pi.sum(0)).max()),
                      "chain_abs": float((joint - marginal - conditional).abs())}))


def test_two_class_and_three_point_counterexamples():
    prev = torch.tensor([.9, .1], dtype=torch.float64).log()
    u = torch.tensor([-1., 0.], dtype=torch.float64)
    c = torch.tensor([[1., -1.], [-1., 1.]], dtype=torch.float64)
    z, _, _ = pair_scores(u, prev, c)
    assert u.argmax() == 1 and z.argmax() == 0
    assert float(z[0] - z[1] + 1) == pytest.approx(1.4155, abs=.002)

    def accumulated(points):
        t, a = torch.tensor(points, dtype=torch.float32).T
        factors = {"T": t[None, :, None], "A": a[None, :, None], "V": a[None, :, None]}
        (g, _), _ = change_pairs(factors, torch.ones(1, 3, 3, dtype=torch.bool), torch.tensor([[0, 1, 2]]))
        return g.sum()

    p, q, r = (0, 0), (1, 1), (2, 0)
    assert accumulated((p, q, r)) == 0
    assert accumulated((q, p, r)) == .5
    assert accumulated((p, q, r)) == accumulated((r, q, p))


def test_static_persistence_can_help_joint_while_harming_current_loss():
    previous = np.log([[.89, .10, .0025, .0025, .0025, .0025]])
    u = np.log([[.29, .70, .0025, .0025, .0025, .0025]])
    y = np.array([1])
    direction = np.eye(6) - np.ones((6, 6)) / 6
    zero = np.zeros((1, 6, 6))
    _, pi, *_ = evaluate_pairs(u, previous, zero, y, y)
    main, conditional, combined = persistence_slopes(pi, y, y)[0]
    assert main > 0 and conditional < 0 and combined < 0
    step = 1e-5
    positive = evaluate_pairs(u, previous, zero + step * direction, y, y)
    negative = evaluate_pairs(u, previous, zero - step * direction, y, y)
    np.testing.assert_allclose([(positive[j][0] - negative[j][0]) / (2 * step) for j in (2, 3)],
                               [main, conditional], atol=1e-9, rtol=0)


@pytest.mark.parametrize("speakers,expected", [
    ((0, 1, 0, 1), (0, 0, 1, 2)), ((0, 0, 1, 0), (0, 1, 0, 2)), ((42, 42, 42, 42), (0, 1, 2, 3)),
])
def test_indices_and_segment_isolation(speakers, expected):
    model = make_model(enabled=True).eval()
    batch = inputs(speakers, (7, 7, 7), (9, 10))
    with torch.no_grad():
        o = model(**checked_input(batch, "cpu"))
    assert o.previous.tolist() == [list(expected), [0, 1, 2, 0], [0, 0, 0, 0]]
    assert torch.equal(o.logits_ta[~o.has_previous], o.unary[~o.has_previous])
    assert not o.interactions["d"][~o.has_previous].count_nonzero()
    torch.testing.assert_close(o.logits_ta, o.unary, atol=2e-6, rtol=0)


def test_availability_and_transport_use_two_endpoints_with_one_shared_q():
    batch = inputs((0, 1, 0, 0), (7, 7, 7))
    kw = checked_input(batch, "cpu")
    kw["visual_features"][0, 2] = 0  # A valid all-zero feature vector.
    visual = torch.ones(2, 4, 3, dtype=torch.bool)
    visual[0, 2, 0] = False
    model = make_model(enabled=True).eval()
    q, core, head = [], [], []
    handles = [obj.register_forward_pre_hook(lambda _, args, sink=sink: sink.append(args[0]))
               for obj, sink in ((model.interaction, q), (model.graph_core, core), (model.classifier, head))]
    try:
        with torch.no_grad():
            out = model(**kw, availability=visual)
    finally:
        for h in handles:
            h.remove()
    assert len(q) == 2 and len(core) == len(head) == 1
    assert out.previous[0].tolist() == [0, 0, 1, 3]
    assert out.edge_support[0].tolist() == [[False, False], [False, False], [False, True], [False, True]]
    assert torch.equal(q[0], torch.cat((out.interactions["TA"], out.interactions["TV"]), -1))
    assert torch.equal(q[1], torch.cat((out.interactions["g_TA"], out.interactions["g_TV"]), -1))
    assert torch.equal(core[0][..., -64:], out.interactions["d"])
    assert torch.equal(head[0][..., 320:384], out.interactions["q"])
    assert out.interactions["q"][0, 2].count_nonzero()
    assert torch.equal(out.interactions["d"], model.interaction(q[1]) / SQRT2)
    with torch.no_grad():
        absent = model(**kw, active_modalities="AV")
        model.association.bias[0] = 1.0
        static = model(**kw, availability=torch.zeros_like(visual))
    assert not absent.interactions["d"].count_nonzero() and not absent.interactions["q"].count_nonzero()
    assert not static.edge_support.any() and static.potential[static.has_previous].count_nonzero()


def test_causal_prefix_padding_rename_and_batch_order_with_learned_potential():
    batch = inputs((0, 1, 0, 0), (0, 1, 0), (0, 1))
    kw = checked_input(batch, "cpu")
    model = make_model(enabled=True).eval()
    with torch.no_grad():
        model.association.weight.fill_(.08)
        model.association.bias.copy_(torch.linspace(-.3, .4, 25))
        reference = model(**kw)
        assert (reference.unary[0, 2] - reference.logits_ta[0, 2]).abs().max() > 1e-4
        assert torch.equal(reference.previous_unary[0, 3], reference.unary[0, 2])
        renamed = (kw["speaker_ids_int"].masked_fill(kw["speaker_ids_int"] == 0, 71)
                   .masked_fill(kw["speaker_ids_int"] == 1, 15))
        torch.testing.assert_close(model(**{**kw, "speaker_ids_int": renamed}).logits_ta, reference.logits_ta, atol=0, rtol=0)
        reverse = model(**{k: v.flip(0) for k, v in kw.items()})
        torch.testing.assert_close(reverse.logits_ta.flip(0), reference.logits_ta, atol=2e-6, rtol=0)
        prefix = {k: (v[:1, :3] if v.ndim > 1 else v.new_tensor([3])) for k, v in kw.items()}
        torch.testing.assert_close(model(**prefix).logits_ta[0], reference.logits_ta[0, :3], atol=2e-6, rtol=0)
        changed = {k: v.clone() for k, v in kw.items()}
        for k in ("audio_features", "text_features", "visual_features"):
            changed[k][0, 3] *= -10
        changed["speaker_ids_int"][0, 3] = 1
        got = model(**changed)
        torch.testing.assert_close(got.logits_ta[0, :3], reference.logits_ta[0, :3], atol=0, rtol=0)
        assert not reference.logits_ta[~reference.mask].count_nonzero()
        assert torch.equal(reference.prob_ta[~reference.mask], torch.full((3, 6), 1 / 6))
        targets_changed = {**batch, "labels": (batch["labels"] + 1) % 6}
        torch.testing.assert_close(model(**checked_input(targets_changed, "cpu")).logits_ta,
                                   reference.logits_ta, atol=0, rtol=0)
        assert torch.equal(reference.logits_ta, model.deployment()(**kw).logits_ta)


@pytest.mark.parametrize("problem", ["third", "feature_padding", "speaker_padding", "nonfinite", "length", "parameter"])
def test_invalid_inputs_are_rejected(problem):
    kw = checked_input(inputs((0, 1, 0, 0), (7, 7, 7)), "cpu")
    model = make_model(enabled=True).eval()
    if problem == "third":
        kw["speaker_ids_int"][0, 2] = 2
    if problem == "speaker_padding":
        kw["speaker_ids_int"][1, 3] = 7
    if problem == "feature_padding":
        kw["audio_features"][1, 3, 0] = 1
    if problem == "nonfinite":
        kw["audio_features"][1, 0, 0] = float("nan")
        kw["active_modalities"] = "TV"
    if problem == "length":
        kw["lengths"][0] = 1
    if problem == "parameter":
        with torch.no_grad():
            model.association.bias[0] = float("inf")
    with pytest.raises(ValueError):
        model(**kw)


def test_loss_scaling_empty_edges_and_gradient_routes():
    model = make_model(enabled=True).eval()
    batch = inputs((0, 1, 0, 0), (7, 7, 7))
    kw = checked_input(batch, "cpu")
    out = model(**kw, active_modalities="TV", collect_mechanism=True)
    y = batch["labels"]
    main = F.cross_entropy(out.logits_ta[out.mask], y[out.mask])
    losses, counts = joint_objective(out, y, main)
    conditional, joint = edge_losses(out, y, include_joint=True)
    assert counts == {"hard_ce": 7, "text_ce": 7, "extra_ce": 0, "conditional_ce": 7, "edge_support": 4}
    torch.testing.assert_close(conditional + F.cross_entropy(out.logits_ta[out.has_previous], y[out.has_previous],
                                                              reduction="none"), joint, atol=1e-6, rtol=0)
    torch.testing.assert_close(losses["weighted_conditional_ce"], .5 * conditional.sum() / 7, atol=0, rtol=0)
    w, b, d, u = torch.autograd.grad(losses["conditional_ce"], (model.association.weight, model.association.bias,
                                                             out.interactions["d"], out.unary), retain_graph=True)
    direct, = torch.autograd.grad(out.potential[0, 2, 0, 0], out.interactions["d"], retain_graph=True)
    assert w.count_nonzero() and b.count_nonzero() and not direct.count_nonzero()
    assert d.count_nonzero()  # The same loss reaches d through the previous unary and TrackCore.
    assert u[0, 0].count_nonzero() and not u[0, 3].count_nonzero()
    graph, shared_q = torch.autograd.grad(main, (model.graph_core.readouts[0].weight, model.interaction.weight))
    assert graph.count_nonzero() and shared_q.count_nonzero()
    with torch.no_grad():
        model.association.weight.copy_(torch.randn(25, 64, generator=torch.Generator().manual_seed(100)) * .1)
    kw["audio_features"].requires_grad_()
    active = model(**kw)
    cond, _ = edge_losses(active, y)
    raw, shared_q = torch.autograd.grad(cond[0], (kw["audio_features"], model.interaction.weight))
    assert raw[0, 0].count_nonzero() and raw[0, 2].count_nonzero() and shared_q.count_nonzero()
    assert not raw[0, 3:].count_nonzero() and not raw[1].count_nonzero()
    singles = collate([SyntheticDialogues("train")[0]])
    empty = model(**checked_input(singles, "cpu"), collect_mechanism=True)
    ce = F.cross_entropy(empty.logits_ta[empty.mask], singles["labels"][empty.mask])
    output, counts = joint_objective(empty, singles["labels"], ce)
    gradient = torch.autograd.grad(output["conditional_ce"], model.association.weight)[0]
    assert counts["edge_support"] == 0 and output["conditional_ce"].item() == 0 and not gradient.count_nonzero()


def test_readout_diagonal_and_strict_history_using_native_weights():
    kw = checked_input(inputs((0, 1, 0, 0), (0, 1, 0)), "cpu")
    model = make_model(enabled=True).eval()
    with torch.no_grad():
        out = model(**kw, collect_mechanism=True)
        mask, speakers = out.mask, kw["speaker_ids_int"]
        positions = torch.arange(1, 5, dtype=torch.float32)
        valid = mask[:, None, :] & mask[:, :, None]
        k = valid.tril().float() / positions[None, :, None]
        same = speakers[:, :, None] == speakers[:, None, :]
        propagator = torch.eye(4)
        strict, current = [], []
        for readout in model.graph_core.readouts:
            propagator = k @ propagator + .1 * torch.eye(4)
            below = propagator.tril(-1) * valid
            strict.append(readout(torch.cat(((below * same) @ out.payload, (below * ~same) @ out.payload), dim=-1)))
            diag = propagator.diagonal(dim1=-2, dim2=-1)[:, :, None] * out.payload
            current.append(F.linear(diag, readout.weight[:, :384]))
        torch.testing.assert_close(torch.cat(strict, -1), out.readout_components["strict"], atol=2e-6, rtol=0)
        torch.testing.assert_close(torch.cat(current, -1), out.readout_components["current"], atol=2e-6, rtol=0)


def test_optimizer_binding_rng_and_deployment_identity_without_update():
    kwargs = {"experiment": {"arm": ARM, "enabled": True}, "data_identity": {"synthetic": True},
              "git_head": "synthetic", "synthetic": True}
    d = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    native = CandidateRuntime(PRODUCT, d, **kwargs)
    batch = next(iter(native.loader("train", epoch=1)))
    with torch.random.fork_rng(devices=[]), observe_dropout(native.model.classifier[4]) as original_calls:
        native.forward_batch(batch, split="train")
        original_after = training_rng_identity(torch.device("cpu"))
    runtime = Runtime(d, **kwargs)
    rng = training_rng_identity(runtime.device)
    assert native.audit_sampler(epochs=2) == runtime.audit_sampler(epochs=2)
    assert runtime.initialization["native_all_sha256"] == native.initialization["all_sha256"]
    assert runtime.initialization["all_sha256"] != native.initialization["all_sha256"]
    assert (runtime.parameter_count, runtime.deployment_parameter_count) == PARAMETERS
    assert runtime.model.association.helmert.nbytes == 120
    assert make_model(enabled=False, native=native.model) is native.model
    assert type(make_model(enabled=False)) is DeepIntegrated003
    with torch.random.fork_rng(devices=[]):
        losses, counts, (before, after, calls) = runtime.update_objective(batch)
        losses["objective"].backward()
    assert before == json_identity(rng) and after == json_identity(original_after) and calls == original_calls
    assert counts["hard_ce"] == 20 and counts["edge_support"] == 6
    assert runtime.model.association.weight.grad.count_nonzero() and runtime.model.association.bias.grad.count_nonzero()
    runtime.check_optimizer()
    assert not runtime.optimizer.state and runtime.optimizer_steps == 0
    with pytest.raises(ValueError, match="identity"):
        native.model.load_state_dict(runtime.model.state_dict())
    deploy = runtime.model.deployment()
    deploy.load_state_dict(runtime.model.deployment().state_dict(), strict=True)
    assert not any(k.startswith("auxiliary_heads.") for k in deploy.state_dict())
    assert "association.helmert" in deploy.state_dict()
