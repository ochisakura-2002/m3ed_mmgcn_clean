import pytest
import torch

from models.experimental.multidag_cl_design006_pair_moment import (
    ALPHA, BLOCKS, CURRENT, DEPTH, GRID, JOINT, PARAMETERS, PAYLOAD, PAIRS, PRIVATE_SEED, PRODUCT, SHARED,
    DeepIntegrated003, PairMoment, strict_scan,
)
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_design006_pair_moment.preflight import step_inputs
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def inputs(lengths):
    batch = synthetic_batch(lengths)
    return checked_input(batch, "cpu"), batch["labels"]


def mixed_availability(mask):
    rng = torch.Generator().manual_seed(612)
    visible = (torch.rand((*mask.shape, 3), generator=rng) > .35) & mask.bool()[..., None]
    visible[:, 0] = True
    visible[:, 2] = False  # A valid time index with no write.
    return visible


def test_strict_scan_and_centered_pair_moments():
    model = PairMoment().eval()
    data, _ = inputs([128, 93, 11])
    valid = data["attention_mask"].bool()
    data["speaker_ids_int"][2, :11] = 14
    available = mixed_availability(valid)
    first = data["speaker_ids_int"] == data["speaker_ids_int"][:, :1]
    with torch.no_grad():
        current, payload, _, factors, _, _ = model._current(
            dict(zip(BLOCKS, (data["audio_features"], data["visual_features"], data["text_features"]))), available)
        output = model(**data, availability=available, collect_mechanism=True)
    assert current.shape[-1] == CURRENT and payload.shape[-1] == PAYLOAD and output.h_ta.shape[-1] == JOINT
    assert output.history["cells"].shape[-3:] == (2, 4, GRID)
    slots = torch.stack((valid & first, valid & ~first), dim=-1)
    initial = payload.unsqueeze(2).double() * slots[..., None]
    length = valid.size(1)
    position = torch.arange(1, length + 1, dtype=torch.float64)
    operator = torch.ones(length, length, dtype=torch.float64).tril() / position[:, None]
    operator = operator * valid[:, :, None] * valid[:, None, :]
    coeff = torch.eye(length, dtype=torch.float64).expand(len(valid), -1, -1) * valid[:, :, None]
    scan = strict_scan(initial, valid)
    max_cov_error, max_delta_error = 0., 0.
    has_negative = False
    for depth in range(DEPTH):
        coeff = operator @ coeff + ALPHA * torch.diag_embed(valid.double())
        strict = coeff.tril(-1)
        expected = (strict @ initial.flatten(-2)).unflatten(-1, (2, PAYLOAD))
        torch.testing.assert_close(scan[:, :, :, depth], expected, rtol=2e-13, atol=2e-14)
        for relation in range(2):
            same = first[:, :, None] == first[:, None, :]
            weights = strict * (same if relation == 0 else ~same)
            for pair in PAIRS:
                visible = available[..., 2] & available[..., BLOCKS.index(pair[1])]
                w = weights * visible[:, None, :]
                mass = w.sum(-1, keepdim=True)
                p = w / torch.where(mass > 0, mass, 1.)
                u, v = (factors[k].double() for k in pair)
                mu, mv = p @ u, p @ v
                direct = (p[..., None] * (u[:, None] - mu[:, :, None])
                          * (v[:, None] - mv[:, :, None])).sum(2)
                delta = ((u - mu) * (v - mv) - direct).masked_fill(~(visible[..., None] & (mass > 0)), 0.)
                stats = output.history[pair]
                observed = stats["covariance"][:, :, relation, depth].double()
                observed_delta = stats["current_delta"][:, :, relation, depth].double()
                has_negative |= bool((observed < -1e-4).any())
                max_cov_error = max(max_cov_error, float((observed - direct).abs().max()))
                max_delta_error = max(max_delta_error, float((observed_delta - delta).abs().max()))
                torch.testing.assert_close(stats["mass"][:, :, relation, depth].double(), mass, atol=3e-7, rtol=2e-6)
                torch.testing.assert_close(stats["mean"][:, :, relation, depth].double(),
                                           torch.cat((mu, mv), -1), atol=1e-6, rtol=2e-6)
    print(f"FP64-centered reference max abs covariance={max_cov_error:.9g} excess={max_delta_error:.9g}")
    assert max_cov_error < 1e-6 and max_delta_error < 2e-6 and has_negative
    assert not output.history["cells"][:, 0].count_nonzero()
    assert not output.history["cells"][2, :, 1].count_nonzero()
    assert not output.logits_ta[~valid].count_nonzero()
    assert torch.isfinite(output.h_ta).all()

    # Zero-valued TA endpoints still carry mass when they are jointly visible.
    two, _ = inputs([2])
    with torch.no_grad():
        for encoder in model.encoders.values():
            encoder.factor.weight.zero_()
        zero = model(**two, collect_mechanism=True)
    assert not zero.interactions["TA"].count_nonzero()
    assert zero.history["TA"]["mass"][0, 1, 1, 0].item() == .5
    assert not zero.history["TA"]["covariance"].count_nonzero()
    assert not zero.history["TA"]["current_delta"].count_nonzero()


def test_initialization_l0_and_causality_after_update():
    rng = torch.get_rng_state().clone()
    reference = DeepIntegrated003(PRODUCT)
    model = PairMoment()
    assert torch.equal(rng, torch.get_rng_state())
    shared = {name: t for name, t in reference.named_parameters() if name.startswith(SHARED)}
    assert all(torch.equal(t, shared[name]) for name, t in model.named_parameters() if name.startswith(SHARED))
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS[0]
    deployed = model.deployment()
    assert sum(p.numel() for p in deployed.parameters()) == PARAMETERS[1]
    assert set(model.state_dict()) - set(deployed.state_dict()) == {
        k for k in model.state_dict() if k.startswith("auxiliary_heads.")}
    assert torch.equal(rng, torch.get_rng_state())
    assert not hasattr(model, "interaction") and not hasattr(model, "graph_core")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(PRIVATE_SEED)
        actual = (*model.stems.values(), model.mixer, model.classifier[0], model.classifier[2], model.classifier[5])
        shapes = ((194, 64), (130, 48), (322, 96), (258, 64), (258, 64), (336, 128),
                  (1477, 768), (768, 512), (512, 6))
        for layer, shape in zip(actual, shapes):
            expected = torch.nn.Linear(*shape)
            assert torch.equal(layer.weight, expected.weight) and torch.equal(layer.bias, expected.bias)

    data, labels = inputs([7, 4])
    avail = mixed_availability(data["attention_mask"])
    avail[1] = False
    output = model(**data, availability=avail)
    ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
    loss, counts = objectives(output, labels, ce)
    assert counts == {"hard_ce": 11, "text_ce": int(avail[..., 2].sum()), "extra_ce": int(avail[..., :2].all(-1).sum())}
    params = tuple(model.named_parameters())
    for term, permitted in (("text_ce", ("encoders.T.", "auxiliary_heads.T.")),
                            ("extra_ce", ("encoders.A.", "encoders.V.", "auxiliary_heads.AV."))):
        grads = torch.autograd.grad(loss[term], [p for _, p in params], retain_graph=True, allow_unused=True)
        assert any(g is not None and g.count_nonzero() for g in grads)
        assert all(g is None for (name, _), g in zip(params, grads) if not name.startswith(permitted))
    loss["objective"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in params)
    assert all(layer.weight.grad.count_nonzero() for layer in model.stems.values())
    torch.optim.AdamW(model.parameters(), lr=.0005, eps=1e-6, weight_decay=0., foreach=False).step()
    model.eval()
    source = data["text_features"].requires_grad_()
    out = model(**data, availability=avail, collect_mechanism=True)
    assert out.history["cells"][0, 1:4].count_nonzero()
    grads, = torch.autograd.grad(out.logits_ta[0, 3, 1], source)
    assert grads[0, :3].count_nonzero() and not grads[0, 4:].count_nonzero() and not grads[1].count_nonzero()

    with torch.no_grad():
        changed = {k: v.clone() for k, v in data.items()}
        for k in ("text_features", "visual_features", "audio_features"):
            changed[k][0, 4:] *= -2
        changed["speaker_ids_int"][0, 4:] ^= 1
        modified = avail.clone()
        modified[0, 4:] = ~modified[0, 4:]
        prefix = {k: v[:1, :4] for k, v in data.items() if k != "lengths"}
        prefix["lengths"] = torch.tensor([4])
        torch.testing.assert_close(out.logits_ta[0, :4], model(**changed, availability=modified).logits_ta[0, :4])
        torch.testing.assert_close(out.logits_ta[0, :4], model(**prefix, availability=avail[:1, :4]).logits_ta[0])
        renamed = {**data, "speaker_ids_int": data["speaker_ids_int"] * 19 + 6}
        torch.testing.assert_close(out.logits_ta, model(**renamed, availability=avail).logits_ta)
        torch.testing.assert_close(out.logits_ta, model.deployment()(**data, availability=avail).logits_ta, atol=0, rtol=0)


def test_stream_and_input_contracts():
    model = PairMoment(deploy=True).eval()
    data, labels = inputs([128, 6])
    valid = data["attention_mask"].bool()
    avail = mixed_availability(valid)
    with torch.no_grad():
        expected = model(**data, availability=avail).logits_ta
    states, maximum = [model.initial_state(), model.initial_state()], 0.
    for index in range(128):
        for dialogue, length in enumerate((128, 6)):
            if index < length:
                row = step_inputs(data, index, dialogue=dialogue, available=avail[dialogue, index])
                logits, states[dialogue] = model.step(states[dialogue], **row)
                maximum = max(maximum, float((logits - expected[dialogue, index]).abs().max()))
    print(f"interleaved stream L128 max abs logits={maximum:.9g}")
    assert maximum < 2e-6
    assert states[0].sums.numel() == 5672 and torch.isfinite(states[0].sums).all()
    assert states[0].count == 128 and states[1].count == 6
    first = step_inputs(data, 0, available=avail[0, 0])
    original = model.initial_state()
    restarted, _ = model.step(original, **first)
    torch.testing.assert_close(restarted, expected[0, 0])
    assert original.count == 0 and not original.sums.count_nonzero()
    with pytest.raises(ValueError, match="at most two"):
        model.step(states[0], **{**first, "speaker_id": 3})
    ids = data["speaker_ids_int"].clone()
    ids[0, 3] = 3
    with pytest.raises(ValueError, match="at most two"):
        model(**{**data, "speaker_ids_int": ids})
    invalid = valid.clone()
    invalid[0, 1] = False
    with pytest.raises(ValueError, match="contiguous"):
        model(**{**data, "attention_mask": invalid})
    with pytest.raises(ValueError, match="lengths"):
        model(**{**data, "lengths": data["lengths"].float()})
    with pytest.raises(TypeError, match="features must be float32"):
        model(**{**data, "audio_features": data["audio_features"].double()})
    nonzero_pad = data["audio_features"].clone()
    nonzero_pad[1, 8, 0] = 1.
    with pytest.raises(ValueError, match="zero padding"):
        model(**{**data, "audio_features": nonzero_pad})

    trained = PairMoment().train()
    out = trained(**data, availability=torch.zeros_like(avail), collect_mechanism=True)
    ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
    loss, counts = objectives(out, labels, ce)
    assert counts == {"hard_ce": 134, "text_ce": 0, "extra_ce": 0}
    assert not out.h_ta.count_nonzero() and torch.isfinite(out.logits_ta).all()
    assert loss["text_ce"].requires_grad and float(loss["text_ce"]) == 0.
    loss["objective"].backward()
