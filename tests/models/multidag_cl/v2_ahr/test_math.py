from copy import deepcopy
import pytest
import torch
from torch.nn import functional as F

from models.experimental.v2_ahr.model import make_model, paired_readout, current_view
from scripts.runtime.multidag_cl_chain04.checks import new_model
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_ahr.qualification import zero_history, math64, resources


def identical(a, b):
    assert a.keys() == b.keys()
    for key, value in a.items():
        if torch.is_tensor(value):
            assert torch.equal(value, b[key])
        else:
            assert value == b[key]


@pytest.mark.parametrize("seed", [100, 42, 2024, 2026, 3407])
def test_initialization(seed):
    rng = torch.get_rng_state()
    native = new_model(seed)
    expected = torch.empty(6, 384).uniform_(-384**-.5, 384**-.5,
                                            generator=torch.Generator().manual_seed(100000*seed+311))
    for arm in ("OFF", "AHR", "SKIP", "LOCAL"):
        m = make_model(arm, seed=seed)
        assert torch.equal(torch.get_rng_state(), rng)
        base = getattr(m, "base", m)
        assert type(base) is type(native)
        identical(base.state_dict(), native.state_dict())
        if arm == "OFF":
            continue
        torch.testing.assert_close(m.anchor.weight, expected, atol=0, rtol=0)
        assert not m.anchor.bias and m.anchor.weight.count_nonzero()
        assert sum(p.numel() for p in m.parameters()) == 2328706
        assert sum(p.numel() for p in m.deployment().parameters()) == 2327542
        assert set(m.state_dict()) == {"base."+k for k in native.state_dict()} | {"anchor.weight", "_extra_state"}


def test_fp64_analytic_adjoint_and_central_differences():
    rng = torch.Generator().manual_seed(391)
    m = make_model("AHR").double().eval()
    head, anchor = m.classifier, m.anchor
    def draw(d):
        return torch.randn(3, d, generator=rng, dtype=torch.double).requires_grad_()
    x, u, c = draw(384), draw(1920), draw(1920)
    y = torch.tensor([1, 3, 5])
    def forward():
        return F.cross_entropy(paired_readout(head, anchor, x, u, c, "AHR"), y)
    loss = forward()
    loss.backward()
    with torch.no_grad():
        z, d = paired_readout(head, anchor, x, u, c, "AHR", observe=True)
        g = (z.softmax(-1) - F.one_hot(y, 6)) / 3
        h = g @ head[5].weight
        analytic = {x: g @ anchor.weight, anchor.weight: g.T @ x, head[5].bias: g.sum(0),
                    head[5].weight: g.T @ d["difference"]}
        for a, sign in ((u, 1.), (c, -1.)):
            r = head[0](a)
            b = head[2](r.relu())
            assert min(r.abs().min(), b.abs().min()) > 1e-6
            db = sign * h * (b > 0)
            dr = (db @ head[2].weight) * (r > 0)
            analytic[a] = dr @ head[0].weight
            for layer, grad, inp in ((head[2], db, r.relu()), (head[0], dr, a)):
                for param, update in ((layer.weight, grad.T @ inp), (layer.bias, grad.sum(0))):
                    analytic[param] = analytic.get(param, 0) + update
        assert c.grad.norm() > 0
        errors = []
        for param, ref in analytic.items():
            torch.testing.assert_close(param.grad, ref, atol=1e-13, rtol=1e-10)
            for idx in torch.randperm(param.numel(), generator=rng)[:20]:
                v = param.view(-1)
                old = v[idx].item()
                v[idx] = old + 1e-6
                plus = float(forward())
                v[idx] = old - 1e-6
                minus = float(forward())
                v[idx] = old
                target = ref.reshape(-1)[idx].item()
                err = abs((plus - minus) / 2e-6 - target)
                assert err <= 1e-6 + 1e-4 * abs(target)
                errors.append(err)
        print("FD_COUNT", len(errors), "MAX_ERROR", max(errors))


def test_cancel_and_legal_path_gradient():
    m = make_model("AHR").double().eval()
    x = torch.randn(2, 384, dtype=torch.float64, requires_grad=True)
    coeff = x.new_tensor([[1.1, 1.2, 1.3, 1.4], [.6, .4, .3, .25]])
    c = current_view(x, m.base.graph_core.readouts, coeff)
    h = torch.zeros_like(c, requires_grad=True)
    z = paired_readout(m.classifier, m.anchor, x, c + h, c, "AHR")
    assert torch.equal(z, m.anchor(x) + m.classifier[5].bias)
    z.sum().backward()
    assert h.grad.norm() > 0
    torch.testing.assert_close(x.grad, m.anchor.weight.sum(0).expand_as(x), atol=1e-14, rtol=0)
    for p in (*m.classifier[:4].parameters(), m.classifier[5].weight, *m.base.graph_core.parameters()):
        assert p.grad.count_nonzero() == 0
    assert torch.equal(m.classifier[5].bias.grad, torch.full_like(m.classifier[5].bias, 2))


@pytest.mark.parametrize("arm", ["AHR", "SKIP", "LOCAL"])
def test_graph_backward_wiring_and_loss(arm):
    m = make_model(arm)
    inp, labels = fixture("cpu", lengths=(17, 3, 1))
    out = m(**inp, collect_mechanism=True)
    d = out.readout_components
    ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
    losses, counts = objectives(out, labels, ce)
    assert counts["hard_ce"] == 21 and counts["text_ce"] > 0 and counts["extra_ce"] > 0
    torch.testing.assert_close(losses["objective"], ce + .1*losses["text_ce"] + .1*losses["extra_ce"])
    gu, gc = torch.autograd.grad(ce, (d["U"], d["C"]), retain_graph=True)
    assert bool(gc.norm()) == (arm == "AHR") and bool(gu.norm()) == (arm != "LOCAL")
    layers = list(m.base.graph_core.readouts)
    actual = torch.autograd.grad(ce, [layer.weight for layer in layers], retain_graph=True)
    rows = out.mask
    slot = inp["speaker_ids_int"][..., None] == inp["speaker_ids_int"][:, None, :]
    x = out.layer_states[0]
    eye = torch.eye(17)
    k = eye.new_ones(17, 17).tril() / torch.arange(1, 18)[:, None]
    power = eye
    for i, grad in enumerate(actual, 1):
        power = k @ power + .1*eye
        u = torch.cat([(power * mask) @ x for mask in (slot, ~slot)], -1)
        c = torch.cat([power.diagonal()[None, :, None] * x, torch.zeros_like(x)], -1)
        block = slice(384*i, 384*(i+1))
        ref = gu[..., block][rows].T @ u[rows] + gc[..., block][rows].T @ c[rows]
        torch.testing.assert_close(grad, ref, atol=1e-6, rtol=1e-4)
    losses["objective"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.anchor.weight.grad.norm() > 0


def test_fp64_decomposition_zero_history_and_fold():
    assert max(max(v.values()) for v in math64().values()) < 1e-12
    for dtype, positions in zero_history().items():
        assert max(max(v.values()) for v in positions.values()) < (1e-12 if dtype == "fp64" else 1e-6)
    r = resources()
    assert [r[k] for k in ("mac", "folded_params", "folded_mac", "state_bytes")] == [3580392,1608694,2156520,12288]


def test_strict_schema_fail_closed():
    m = make_model("AHR")
    state = deepcopy(m.state_dict())
    assert not any("auxiliary_heads" in k for k in m.deployment().state_dict())
    for bad in (dict(state, surprise=1), {k: v for k, v in state.items() if k != "anchor.weight"},
                make_model("SKIP").state_dict(), make_model("AHR", seed=42).state_dict(),
                m.deployment().state_dict(), dict(state, _extra_state={}),
                dict(state, **{"base._extra_state": {}}),
                *[dict(state, **{"anchor.weight": v}) for v in (m.anchor.weight[1:], m.anchor.weight.double(),
                                                                  m.anchor.weight * float("nan"))]):
        with pytest.raises(ValueError):
            m.load_state_dict(bad)
    with pytest.raises(ValueError):
        m.load_state_dict(state, strict=False)
    identical(m.state_dict(), state)
