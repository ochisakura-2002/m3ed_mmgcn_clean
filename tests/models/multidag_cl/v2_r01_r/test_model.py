import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import BLOCKS, PRODUCT, RAW, DeepIntegrated003
from models.experimental.v2_r01_r.history import BANDS, WIDTH, history_rows, speaker_slots
from models.experimental.v2_r01_r.model import PARAMETERS, V2R01R, condition, helmert
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import MODEL_INPUTS
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


def inputs(*lengths):
    return {k: v for k, v in synthetic_batch(list(lengths)).items() if k in MODEL_INPUTS}


def step_at(model, state, data, b, t):
    return model.step(state, speaker_id=int(data["speaker_ids_int"][b, t]),
                      **{name: data[name][b, t] for name in
                         ("audio_features", "visual_features", "text_features", "availability") if name in data})


def test_helmert_simplex_and_order():
    matrix = helmert()
    assert matrix.shape == (5, 6)
    torch.testing.assert_close(matrix @ matrix.T, torch.eye(5), atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(matrix @ torch.ones(6), torch.zeros(5), atol=1e-7, rtol=0)
    p, q = torch.tensor([.6, .4, 0, 0, 0, 0]), torch.tensor([0., .2, .4, .1, .1, .2])
    consensus, difference = condition(p, q, matrix).chunk(2)
    mean = matrix.T @ consensus + 1 / 6
    delta = matrix.T @ difference
    torch.testing.assert_close(mean + .5 * delta, p)
    torch.testing.assert_close(mean - .5 * delta, q)
    torch.testing.assert_close(condition(q, p, matrix), torch.cat((consensus, -difference)))


def test_v1_source_tensor_identity_and_parameter_count():
    rng = torch.get_rng_state()
    v1, model = DeepIntegrated003(PRODUCT), V2R01R()
    assert torch.equal(rng, torch.get_rng_state())
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS == 1625036
    assert model.initial_state().payload_bytes == 74168
    for key, expected in v1.encoders.state_dict().items():
        assert torch.equal(expected, model.encoders.state_dict()[key])
    for old, new in ((v1.classifier[2], model.hidden), (v1.classifier[5], model.head)):
        assert torch.equal(old.weight, new.weight) and torch.equal(old.bias, new.bias)
    assert torch.equal(model.current_readout.weight[:, :WIDTH], v1.classifier[0].weight[:, :WIDTH])
    assert torch.equal(model.current_readout.bias, v1.classifier[0].bias)
    assert not model.current_readout.weight[:, WIDTH:].count_nonzero()
    for i, pair in enumerate(("TA", "TV")):
        assert torch.equal(model.pair_projections[pair].weight, v1.interaction.weight[:, i * 64:(i + 1) * 64])
    assert not model.pair_projections["AV"].weight.count_nonzero()
    assert all(not p.count_nonzero() for p in model.gates.parameters())
    data = inputs(3, 5)
    original = v1.eval()(**data)
    output = model.eval()(**data)
    torch.testing.assert_close(output.current.values, original.layer_states[0], atol=1e-6, rtol=1e-5)
    assert all(torch.equal(gate, torch.ones_like(gate)) for gate in output.current.gates.values())
    with torch.random.fork_rng(devices=[]):
        v1.train()(**data)
        frozen_rng = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        model.train()(**data)
        assert torch.equal(frozen_rng, torch.get_rng_state())
    with pytest.raises(ValueError, match="identity"):
        model.load_state_dict(v1.state_dict())
    malformed = model.state_dict()
    malformed["head.weight"] = malformed["head.weight"].double()
    with pytest.raises(ValueError, match="dtypes"):
        model.load_state_dict(malformed)


def test_coobserved_pairs_and_missing_values():
    availability = torch.tensor([[[bool(i & bit) for bit in (1, 2, 4)] for i in range(8)]])
    model, data = V2R01R().eval(), inputs(8)
    with torch.no_grad():
        for gate in model.gates.values():
            gate.bias.copy_(torch.linspace(-3, 3, 64))
        out = model(**data, availability=availability)
        for pair, (left, right) in {"TA": (2, 0), "TV": (2, 1), "AV": (0, 1)}.items():
            visible = availability[..., left] & availability[..., right]
            products = out.current.products[pair]
            assert not products[~visible].count_nonzero()
            assert (out.current.gates[pair] > .5).all() and (out.current.gates[pair] < 1.5).all()
            assert products[visible].count_nonzero()
        assert torch.equal(out.current.support[..., 3], availability.sum(-1) >= 2)
        changed = dict(data)
        for index, feature in enumerate(("audio_features", "visual_features", "text_features")):
            changed[feature] = data[feature] + (~availability[..., index, None]) * 100
        exact = model(**changed, availability=availability)
        torch.testing.assert_close(exact.logits_ta, out.logits_ta, atol=0, rtol=0)
        chosen = model(**data, availability=availability, active_modalities="AV")
        assert not chosen.current.availability[..., 2].any() and not chosen.current.products["TA"].count_nonzero()


@pytest.mark.parametrize("ids", [[9] * 38, [9] * 7 + [12] * 15 + [9, 12] * 8, [9, 12] * 19])
def test_exact_band_support_against_direct_sum(ids):
    time = len(ids)
    valid = torch.ones((1, time), dtype=torch.bool)
    ids = torch.tensor([ids])
    slots = speaker_slots(ids, valid)
    evidence = torch.arange(1, time + 1, dtype=torch.float32).view(1, time, 1).expand(-1, -1, WIDTH).clone()
    evidence[:, 2] = 0
    support = torch.ones((1, time, 4), dtype=torch.bool)
    support[:, 2] = False
    observed = history_rows(evidence, support, slots, valid)[0]
    assert not observed[0].count_nonzero()
    for t in range(time):
        for k, (left, right) in enumerate(BANDS):
            legal = [j for j in range(t) if left <= t - j and (right is None or t - j <= right)]
            for relation in (0, 1):
                same = [j for j in legal if int(slots[0, j] != slots[0, t]) == relation]
                total = evidence[0, same].sum(0) / max(1, len(legal))
                count = support[0, same].sum(0) / max(1, len(legal))
                start = relation * 388
                torch.testing.assert_close(observed[t, k, start:start+384], total, rtol=0, atol=0)
                torch.testing.assert_close(observed[t, k, start+384:start+388], count, rtol=0, atol=0)


def test_streaming_independent_states_padding_and_prefix():
    model, data = V2R01R().eval(), inputs(40, 33)
    valid = data["attention_mask"].bool()
    data["availability"] = valid[..., None].expand(*valid.shape, 3).clone()
    data["availability"][:, 4] = False
    data["availability"][:, 7, 1] = False
    observed = model(**data)
    assert not observed.current.values[:, 4].count_nonzero()
    assert not observed.logits_ta[~valid].count_nonzero()
    assert not observed.relations[~valid].count_nonzero()
    assert observed.relations[:, 4].count_nonzero()
    states = [model.initial_state(), model.initial_state()]
    for t in range(40):
        for b, length in enumerate((40, 33)):
            if t < length:
                old = states[b]
                relation = old.read(old.bind(int(data["speaker_ids_int"][b, t]))[0])
                torch.testing.assert_close(relation, observed.relations[b, t], atol=1e-6, rtol=1e-5)
                actual, states[b] = step_at(model, old, data, b, t)
                assert old.turns == t and states[b].turns == t + 1
                torch.testing.assert_close(actual, observed.logits_ta[b, t], atol=1e-6, rtol=1e-5)
    assert tuple(state.turns for state in states) == (40, 33)
    swapped = data["speaker_ids_int"].masked_fill(~valid, -999)
    swapped = torch.where(valid, 101 - swapped * 10, swapped)
    torch.testing.assert_close(model(**dict(data, speaker_ids_int=swapped)).logits_ta,
                               observed.logits_ta, rtol=0, atol=0)
    prefix = {k: v[:, :32] if v.ndim > 1 else v.clamp_max(32) for k, v in data.items()}
    torch.testing.assert_close(model(**prefix).logits_ta, observed.logits_ta[:, :32], atol=1e-6, rtol=1e-5)
    changed = dict(data, text_features=data["text_features"].clone())
    changed["text_features"][:, 32:] -= 300 * valid[:, 32:, None]
    torch.testing.assert_close(model(**changed).logits_ta[:, :32], observed.logits_ta[:, :32], rtol=0, atol=0)


def test_bad_inputs_and_stream_rejection_leave_state():
    model, data = V2R01R().eval(), inputs(4, 2)
    data["speaker_ids_int"][0, 2] = 98
    with pytest.raises(ValueError, match="two"):
        model(**data)
    state = model.initial_state()
    _, state = step_at(model, state, data, 0, 0)
    _, state = step_at(model, state, data, 0, 1)
    with pytest.raises(ValueError, match="two"):
        step_at(model, state, data, 0, 2)
    assert state.turns == 2 and state.speaker_ids == (0, 1)
    data["speaker_ids_int"][0, 2] = 0
    data["visual_features"][1, 3, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        model(**data)
    single = {name: torch.zeros(RAW[m]) for name, m in zip(
        ("audio_features", "visual_features", "text_features"), BLOCKS)}
    single["audio_features"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model.step(state, speaker_id=0, **single)
    assert state.turns == 2
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="FP32"):
        model(**inputs(2))
