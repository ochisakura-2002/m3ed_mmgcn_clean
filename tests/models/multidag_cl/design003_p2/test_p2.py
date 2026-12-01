"""R2 formula contract and frozen-path regression on real Torch autograd."""

from math import sqrt
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from models.experimental.multidag_cl_p2 import (
    ARMS, C, DELTA, K, Q, TAU, P2Model, bounded_weight, extended_gate, normalized, radial,
)
from models.multidag_cl.deep_integrated_003.model import BLOCKS, DeepIntegrated003, PRODUCT
from scripts.analysis.models.multidag_cl.design003_p2_analysis import decision, MAXIMUMS, MINIMUMS
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_design003_p2.history import optional_asset, read_paired
from scripts.runtime.multidag_cl_design003_p2.preflight import regression
from scripts.runtime.multidag_cl_design003_p2.runtime import objectives
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch
from scripts.workflows.benchmarks.run_merc_design003_p2 import parse, recipe


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def rms(x):
    return x.square().mean(-1, keepdim=True).sqrt()


@pytest.mark.parametrize("kind", ["G1", "L1", "ADD", "W", "Q", "RMS"])
def test_float64_formula_and_gradcheck(kind):
    rng = torch.Generator().manual_seed(15)
    x = torch.randn(2, 8, dtype=torch.float64, generator=rng)
    x[0] *= .015
    x[1] *= 5
    x.requires_grad_()
    if kind == "W":
        function = bounded_weight
        expected = x / (x.norm() / K).clamp_min(1)
    elif kind == "L1":
        function = lambda e: normalized(e, DELTA, smooth=False)
        expected = x / rms(x).clamp_min(DELTA)
    elif kind == "ADD":
        function = lambda e: extended_gate(e, normalized(e, TAU, smooth=True))
        t = (rms(x) / DELTA).clamp_max(1)
        expected = rms(x) / (rms(x).square() + TAU**2).sqrt() * t * (2 - t)
    else:
        floor = {"G1": TAU, "Q": Q, "RMS": .01}[kind]
        function = lambda e: normalized(e, floor, smooth=True)
        expected = x / (rms(x).square() + floor**2).sqrt()
    torch.testing.assert_close(function(x), expected, rtol=5e-15, atol=5e-15)
    assert torch.autograd.gradcheck(function, (x,))


@pytest.mark.parametrize("value", [0., 1e-40, 1e-30, 1e30, 3e38])
def test_fp32_extreme_factors_and_backward(value):
    x = torch.full((3, 64), value, requires_grad=True)
    with torch.no_grad():
        x[0, 0] *= -1
        x[1, 1:] = 1e-30
        x[2, 1:] = 0
    u = normalized(x, TAU, smooth=True)
    d = normalized(x, DELTA, smooth=False)
    s = extended_gate(x, u)
    q = normalized(x, Q, smooth=True)
    w = bounded_weight(x)
    assert all(torch.isfinite(tensor).all() for tensor in (u, d, s, q, w))
    assert float(w.detach().norm()) <= K + 2e-6
    assert torch.all(radial(u.detach()) <= 1 + 2e-6) and torch.all(radial(q.detach()) <= 1 + 2e-6)
    (u.sum() + d.sum() + s.sum() + q.sum() + w.sum()).backward()
    assert torch.isfinite(x.grad).all()


def test_analytic_zero_radial_and_boundaries():
    x = torch.zeros(64, dtype=torch.float64, requires_grad=True)
    y = torch.full_like(x, .7)
    u_y = normalized(y, TAU, smooth=True)
    gate_y = extended_gate(y, u_y)
    function = lambda e: C * (gate_y * normalized(e, TAU, smooth=True)
        + extended_gate(e, normalized(e, TAU, smooth=True)) * u_y) / sqrt(2)
    eye = torch.eye(64, dtype=x.dtype)
    torch.testing.assert_close(torch.autograd.functional.jacobian(function, x), C * gate_y / (TAU * sqrt(2)) * eye)
    assert not function(x).count_nonzero()
    for floor, smooth in ((TAU, True), (DELTA, False), (Q, True)):
        jac = torch.autograd.functional.jacobian(lambda e: normalized(e, floor, smooth=smooth), x)
        torch.testing.assert_close(jac, eye / floor)
    torch.testing.assert_close(torch.autograd.functional.jacobian(bounded_weight, x), eye)
    delta = torch.full_like(x, DELTA)
    direction = torch.ones_like(x)
    for f, point, derivs in (
        (lambda e: normalized(e, DELTA, smooth=False), delta, (1 / DELTA, 0)),
        (bounded_weight, torch.full_like(x, K / 8), (1, 0)),
    ):
        h = 1e-7
        a, b = ((f(point) - f(point - h * direction)) / h, (f(point + h * direction) - f(point)) / h)
        torch.testing.assert_close(a, direction * derivs[0], atol=2e-7, rtol=2e-7)
        torch.testing.assert_close(b, direction * derivs[1], atol=2e-7, rtol=2e-7)
        # clamp_min's equality backward takes the input branch. A floating
        # roundoff around the norm boundary can select either finite side.
        _, local = torch.autograd.functional.jvp(f, point, direction)
        assert any(torch.allclose(local, direction * d, atol=2e-7, rtol=2e-7) for d in derivs)
    add_left = (function(delta) - function(delta - 1e-7 * direction)) / 1e-7
    add_right = (function(delta + 1e-7 * direction) - function(delta)) / 1e-7
    torch.testing.assert_close(add_left, add_right, atol=5e-6, rtol=5e-6)
    for floor in (TAU, Q):
        point = .8 * direction
        jac = torch.autograd.functional.jacobian(lambda e: normalized(e, floor, smooth=True), point)
        tangent = eye[0] - eye[1]
        d = sqrt(.8**2 + floor**2)
        torch.testing.assert_close(jac @ direction, direction * floor**2 / d**3)
        torch.testing.assert_close(jac @ tangent, tangent / d)


def test_p2_add_identical_training_auxiliary_gradients_to_p2():
    device = torch.device("cpu")
    batch = synthetic_batch([6, 4])
    inp = checked_input(batch, device)
    available = inp["attention_mask"][..., None].repeat(1, 1, 3)
    available[0, 0, 0] = False
    available[1, 0, 2] = False
    models = [P2Model(arm).eval() for arm in ("P2", "P2-Add")]
    proof = []
    for model in models:
        # Exercise W cap sharing as well as the common almost-uncapped init.
        with torch.no_grad():
            model.interaction.weight.mul_(3)
        output = model(**inp, availability=available, collect_mechanism=True)
        loss, counts = objectives(output, batch["labels"], torch.tensor(0.))
        parameters = dict(model.named_parameters())
        grads = {head: dict(zip(parameters, torch.autograd.grad(loss[head], tuple(parameters.values()),
                    allow_unused=True, retain_graph=head == "text_ce"))) for head in ("text_ce", "extra_ce")}
        proof.append((output, loss, counts, grads))
    (p, lp, cp, gp), (a, la, ca, ga) = proof
    assert cp == ca == {"hard_ce": 10, "text_ce": 9, "extra_ce": 8}
    for key in p.auxiliary:
        torch.testing.assert_close(p.auxiliary[key], a.auxiliary[key], rtol=0, atol=0)
    for key in ("text_ce", "extra_ce"):
        torch.testing.assert_close(lp[key], la[key], rtol=0, atol=0)
        for name, grad in gp[key].items():
            torch.testing.assert_close(grad, ga[key][name], rtol=0, atol=0)
            if name.startswith(("graph_core.", "classifier.")):
                assert grad is None
    assert gp["text_ce"]["interaction.weight"] is None
    assert gp["extra_ce"]["interaction.weight"].count_nonzero()
    for name in BLOCKS:
        assert gp["extra_ce"][f"encoders.{name}.factor.weight"].count_nonzero()
    assert not torch.equal(p.logits_ta, a.logits_ta)


@pytest.mark.parametrize("arm", ARMS)
def test_missing_empty_legal_zero_and_deploy(arm):
    batch = synthetic_batch([6, 4])
    inp = checked_input(batch, torch.device("cpu"))
    inp["text_features"][0, 0] = 0
    model = P2Model(arm).eval()
    valid = inp["attention_mask"]
    visible = valid[..., None].expand(*valid.shape, 3).clone()
    visible[0, 1, 2] = False
    out = model(**inp, availability=visible, collect_mechanism=True)
    assert out.factors["T"][0, 0].count_nonzero()
    assert not out.factors["T"][0, 1].count_nonzero()
    assert not out.interactions["q"][0, 1].count_nonzero()
    assert out.layer_states[1][0, 1, -64:].count_nonzero()
    none = model(**inp, availability=torch.zeros_like(visible), collect_mechanism=True)
    ce, _ = masked_cross_entropy(none.logits_ta, batch["labels"], none.mask)
    loss, counts = objectives(none, batch["labels"], ce)
    assert (counts["text_ce"], counts["extra_ce"]) == (0, 0)
    for name in ("text_ce", "extra_ce"):
        assert loss[name].item() == 0
        grads = torch.autograd.grad(loss[name], tuple(model.parameters()), allow_unused=True, retain_graph=True)
        assert all(g is None or (torch.isfinite(g).all() and not g.count_nonzero()) for g in grads)
    target = model.deployment()
    assert sum(p.numel() for p in model.parameters()) == 2326402
    assert sum(p.numel() for p in target.parameters()) == 2325238
    assert not hasattr(target, "auxiliary_heads")
    torch.testing.assert_close(out.logits_ta, target(**inp, availability=visible).logits_ta, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identity"):
        target.load_state_dict(DeepIntegrated003(PRODUCT, deploy=True).state_dict())


def test_freeze_off_and_config():
    assert set(regression(torch.device("cpu")).values()) == {"EXACT"}
    assert recipe()["total_updates"] == 1050
    with pytest.raises(SystemExit):
        parse(["smoke", "--date", "20261201", "--batch-id", "bad", "--epochs", "30"])
    with pytest.raises(SystemExit):
        parse(["run", "--mode", "test", "--date", "20261201", "--batch-id", "bad"])


def test_history_negative_inputs():
    sandbox = Path("tmp/design003_p2/tests") / uuid4().hex
    sandbox.mkdir(parents=True)
    missing = sandbox / "none.tar.gz"
    assert optional_asset(missing, "a" * 64)["status"] == "ASSET_UNAVAILABLE"
    with pytest.raises(FileNotFoundError):
        read_paired(missing)
    path = sandbox / "fake.tar.gz"
    path.write_bytes(b"damaged archive")
    with pytest.raises(ValueError, match="outer SHA"):
        read_paired(path)


def test_formal_gates_exact_boundaries():
    best = {"weighted_f1": MINIMUMS["best_wf1"], "correct": 694, "macro_f1": MINIMUMS["best_macro_f1"],
            "uar": MINIMUMS["best_uar"], "loss": MAXIMUMS["best_ce"], "valid_target_count": 980}
    e30 = {"weighted_f1": MINIMUMS["e30_wf1"], "loss": MAXIMUMS["e30_ce"], "ece10": MAXIMUMS["e30_ece10"],
           "brier": MAXIMUMS["e30_brier"]}
    fit = {"weighted_f1": .98}
    tail = {"weighted_f1": MINIMUMS["tail_wf1"], "loss": MAXIMUMS["tail_ce"]}
    assert decision(best, e30, fit, tail)["all_hard_lines"]
    assert not decision({**best, "correct": 693}, e30, fit, tail)["all_hard_lines"]
