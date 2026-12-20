"""Independent multiparty expansion, dyadic parity and MELD input checks."""

from itertools import groupby
import json

import pytest
import torch

from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_parallel_study.meld_model import (
    MODES, MeldModel, MultipartyTrack, _synthetic, probe,
)
from scripts.runtime.multidag_cl_turn_graph.model import turn_operator


def _direct_kernel(ids, mode, x):
    # Independent row construction using no speaker beyond the strict prefix.
    matrix = x.new_zeros((len(ids), len(ids)))
    for i, speaker in enumerate(ids):
        if speaker < 0:
            break
        matrix[i, i] = 1 / (i + 1)
        lengths = [len(list(group)) for _, group in groupby(ids[:i])] if mode == "turn" else [1] * i
        j = 0
        for length in lengths:
            matrix[i, j:j+length] = i / ((i + 1) * length * len(lengths))
            j += length
    return matrix


def _separate_tracks(core, x, speakers):
    # Maintain an explicit feature trajectory per speaker, including times
    # when that speaker is silent. Sum the other speakers only at readout.
    batches = []
    for ids, features in zip(speakers, x):
        kernel = _direct_kernel(ids.tolist(), core.mode, features)
        people = ids[ids >= 0].unique()
        writes = ids[None, :, None] == people[:, None, None]
        initial = features[None] * writes
        messages = initial
        states = []
        for readout in core.readouts:
            messages = kernel @ messages + 0.1 * initial
            own = (messages * writes).sum(0)
            others = (messages * ~writes).sum(0)
            states.append(readout(torch.cat((own, others), dim=-1)))
        batches.append(torch.stack(states))
    return torch.stack(batches, dim=1)


def _input(ids, width=8):
    x = torch.randn(*ids.shape, width, generator=torch.Generator().manual_seed(51))
    return (x * ids.ge(0)[..., None]).requires_grad_()


def _compare_with_gradients(actual, reference, core, x):
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    params = (x, *core.parameters())
    got = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    expected = torch.autograd.grad(reference.square().sum(), params)
    for a, b in zip(got, expected):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        assert torch.isfinite(a).all() and torch.count_nonzero(a)


@pytest.mark.parametrize("mode", MODES)
def test_one_to_nine_speakers_with_unequal_runs_and_silences(mode):
    ids = torch.tensor([[8, 8, 1, 2, 3, 3, 4, 5, 6, 7, 0, 1, 8],
                        [0, 0, 1, 0, 4, 4, 4, 8, 0, -1, -1, -1, -1],
                        [7, 7, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]])
    x = _input(ids)
    model = MultipartyTrack(mode, x.shape[-1])
    out = torch.stack(model(x, ids, ids.ge(0)))
    oracle = _separate_tracks(model, x, ids)
    _compare_with_gradients(out, oracle, model, x)
    assert not torch.count_nonzero(out[:, ids.lt(0)])


@pytest.mark.parametrize("mode", MODES)
def test_dyadic_equivalence_with_frozen_track_and_gradients(mode):
    ids = torch.tensor([[4, 4, 4, 1, 4, 1, 1], [8, 3, 8, 8, 3, -1, -1], [1, -1, -1, -1, -1, -1, -1]])
    mask = ids.ge(0)
    x = _input(ids)
    core = MultipartyTrack(mode, x.shape[-1])
    actual = torch.stack(core(x, ids, mask))
    relations = SpeakerRelationBuilder.build(ids, mask)
    adjacency = (mask[:, :, None] & mask[:, None, :]).tril(diagonal=-1)
    rule = turn_operator if mode == "turn" else None
    # Use exactly the same readout tensors in the original two-track implementation.
    expected = torch.stack(TrackCore.forward(core, x, adjacency, relations, mask, history_attenuation=rule))
    _compare_with_gradients(actual, expected, core, x)


def test_missing_modalities_close_only_the_corresponding_paths():
    net = MeldModel("speaker").eval()
    text, audio, visual, speakers, mask = _synthetic(77, "cpu")
    text[0, 0].zero_()
    audio[0, 0].zero_()
    visual[0, 0].zero_()
    text.requires_grad_()
    audio.requires_grad_()
    visual.requires_grad_()
    h, t, av = net._encode(text, audio, visual, mask)
    # First row has both missing. Next rows miss only audio or only vision.
    assert not torch.count_nonzero(h[0, 0, :160])
    assert not torch.count_nonzero(h[0, 0, 320:])
    assert not torch.count_nonzero(av[0, 0])
    assert torch.count_nonzero(t[0, 0]) and torch.count_nonzero(h[0, 0, 160:320])
    assert not torch.count_nonzero(h[0, 1, :96])
    assert not torch.count_nonzero(h[0, 2, 96:160])
    assert not torch.count_nonzero(av[0, 1, :64])
    assert not torch.count_nonzero(av[0, 2, 64:])
    assert torch.count_nonzero(av[0, 1, 64:]) and torch.count_nonzero(av[0, 2, :64])
    product = torch.cat((t * av[..., :64], t * av[..., 64:]), dim=-1)
    torch.testing.assert_close(h[..., 320:], net.interaction(product) / (2 ** 0.5))
    assert not torch.count_nonzero(h[~mask])
    scores = net(text, audio, visual, speakers, mask)
    objective = sum(v.square().sum() for v in scores.values())
    objective.backward()
    for values in (audio, visual):
        assert not torch.count_nonzero(values.grad[values.eq(0).all(-1)])
        assert torch.count_nonzero(values.grad)
    assert torch.count_nonzero(text.grad[0, 0])


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_prefix_and_dialogue_isolation(mode):
    values = _synthetic(7, "cpu")
    net = MeldModel(mode).eval()
    outputs = net(*values)
    assert set(outputs) == {"logits", "av_logits", "text_logits"}
    for b, length in enumerate(values[-1].sum(1).tolist()):
        for t in range(1, length + 1):
            prefix = net(*(v[b:b+1, :t] for v in values))
            for key in outputs:
                torch.testing.assert_close(prefix[key], outputs[key][b:b+1, :t], atol=2e-5, rtol=2e-5)


def test_probe_pairing_parameter_counts_and_training_gradients():
    initial = torch.get_rng_state()
    report = json.loads(json.dumps(probe("cpu")))
    assert torch.equal(initial, torch.get_rng_state())
    assert report == {"status": "PASS", "modes": ["speaker", "turn"], "synthetic_only": True,
                      "training_parameters": 2135985, "deployment_parameters": 2134627}
    inputs = _synthetic(20, "cpu")
    original, candidate = [MeldModel(mode, seed=22) for mode in MODES]
    assert torch.equal(initial, torch.get_rng_state())
    for key, p in original.state_dict().items():
        assert torch.equal(p, candidate.state_dict()[key])
    assert not torch.equal(original.interaction.weight, MeldModel("speaker", seed=23).interaction.weight)
    with torch.random.fork_rng(devices=[]):
        for model in (original, candidate):
            torch.set_rng_state(initial)
            scores = model(*inputs)
            loss = sum(t.square().sum() for t in scores.values())
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            if model is original:
                end = torch.get_rng_state()
                expected = scores
            else:
                assert torch.equal(end, torch.get_rng_state())
                assert not torch.allclose(scores["logits"], expected["logits"])
                for key in ("text_logits", "av_logits"):
                    assert torch.equal(scores[key], expected[key])


def test_invalid_inputs_and_speaker_range():
    for mode, seed in (("original", 2026), ("speaker", False), ("speaker", -1)):
        with pytest.raises(ValueError):
            MeldModel(mode, seed)
    model = MeldModel("speaker")
    text, audio, visual, speakers, mask = _synthetic(5, "cpu")
    with pytest.raises(TypeError):
        model(text.double(), audio, visual, speakers, mask)
    with pytest.raises(TypeError):
        model(text, audio[..., :-1], visual, speakers, mask)
    with pytest.raises(TypeError):
        model(text, audio, visual, speakers.int(), mask)
    with pytest.raises(TypeError):
        model(text, audio, visual, speakers, mask.long())
    for b, i, value in ((0, 0, -1), (0, 3, 9), (2, 3, 0)):
        bad = speakers.clone()
        bad[b, i] = value
        with pytest.raises(ValueError, match="speaker"):
            model(text, audio, visual, bad, mask)
    hole = mask.clone()
    hole[0, 2] = False
    with pytest.raises(ValueError, match="prefix"):
        model(text, audio, visual, speakers, hole)
    for b, i, value in ((2, 3, 1.0), (0, 2, float("nan"))):
        bad = visual.clone()
        bad[b, i, 0] = value
        with pytest.raises(ValueError, match="finite"):
            model(text, audio, bad, speakers, mask)
