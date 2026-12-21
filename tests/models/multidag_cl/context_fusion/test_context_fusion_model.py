"""Synthetic contracts for the paired receiver-only context fusion models."""

import json

import pytest
import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import FACTOR, interaction_pairs
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.runtime.multidag_cl_context_fusion import model as fusion
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_source_mass import model as source


def _exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def _model(mode, meld):
    return fusion.meld_model(mode) if meld else fusion.candidate(2026, mode)


def _inputs(meld):
    if meld:
        return dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(142, "cpu")))
    return _synthetic_inputs(142, "cpu")


@torch.no_grad()
def _open_gates(context):
    # Exercise dependence on every gate input, including the two presence bits.
    generator = torch.Generator().manual_seed(667)
    for gate in (context.gate, context.expert):
        if gate is not None:
            gate[-1].weight.normal_(std=0.15, generator=generator)
            gate[-1].bias.normal_(std=0.1, generator=generator)


def test_controls_and_probe_counts_rng_and_json():
    state = torch.get_rng_state()
    for mode, original in (("speaker", "speaker"), ("prototype", "mass")):
        iemo, meld = _model(mode, False), _model(mode, True)
        assert type(iemo) is source.Candidate and type(meld) is source.MeldModel
        assert iemo.mode == meld.mode == original
    report = json.loads(json.dumps(fusion.probe(2026, "cpu")))
    _exact(state, torch.get_rng_state())
    assert report["status"] == "PASS" and report["synthetic_only"]
    extra = dict(speaker=0, prototype=0, local=22209, single=12576, full=22209, stable=22209)
    for dataset, train, deploy in (("iemocap", 2326402, 2325238), ("meld", 2135985, 2134627)):
        assert report[dataset] == {
            "modes": list(extra),
            "training_parameters": {mode: train + n for mode, n in extra.items()},
            "deployment_parameters": {mode: deploy + n for mode, n in extra.items()},
        }


@pytest.mark.parametrize("meld", [False, True])
def test_paired_initialization_raw_local_node_and_one_dropout(meld):
    data = _inputs(meld)
    mask = data["mask" if meld else "attention_mask"]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        initial = torch.get_rng_state()
        base, full = _model("prototype", meld), _model("full", meld)
        original, paired = dict(base.named_parameters()), dict(full.named_parameters())
        calls = []
        base.classifier[0].register_forward_pre_hook(lambda m, args: calls.append(args[0]))
        if meld:
            baseline = base(**data, return_current=True)
            current = baseline["current"]
        else:
            baseline = base(**data)
            current = baseline.layer_states[0]
        after = torch.get_rng_state()
        combined = base.classifier[:4](calls[0])
        local = base.classifier[:4](F.pad(current, (0, 4 * 384)))
        for mode in fusion.STRUCTURES:
            torch.set_rng_state(initial)
            model = _model(mode, meld)
            _exact(initial, torch.get_rng_state())
            actual = dict(model.named_parameters())
            assert list(actual)[:len(original)] == list(original)
            assert all(k.startswith("context.") for k in list(actual)[len(original):])
            for key, p in actual.items():
                _exact(p, paired[key])
            assert (model.context.expert is None) == (mode == "single")
            dropped = []
            model.classifier[4].register_forward_pre_hook(lambda m, args: dropped.append(args[0]))
            if meld:
                details = model(**data, return_current=True)
                for key in ("text_logits", "av_logits"):
                    _exact(details[key], baseline[key])
                if mode == "single":
                    _exact(details["logits"], baseline["logits"])
            else:
                out = model(**data)
                _exact(out.h_ta, baseline.h_ta)
                for key in baseline.auxiliary:
                    _exact(out.auxiliary[key], baseline.auxiliary[key])
                if mode == "single":
                    _exact(out.logits_ta, baseline.logits_ta)
                details = out.interactions
            _exact(after, torch.get_rng_state())
            assert len(dropped) == 1
            _exact(dropped[0], details["hidden"])
            _exact(details["current"], current)
            expected = combined if mode == "single" else 0.5 * local + 0.5 * combined
            _exact(details["hidden"], expected * mask[..., None])
            assert ("local_logits" in details) == (mode != "single")
            if mode != "single":
                _exact(details["local_logits"], base.classifier[5](local) * mask[..., None])


def _slow_pair(gate, text, other, ids, valid):
    """Explicitly enumerate eligible earlier observations for each speaker role."""
    batches = []
    for t, m, speakers, present in zip(text, other, ids.tolist(), valid.tolist()):
        rows = []
        for i, speaker in enumerate(speakers):
            product = t[i] * m[i]
            if not present[i]:
                rows.append(torch.zeros_like(product))
                continue
            delta, flags = [], []
            for same in (True, False):
                js = [j for j in range(i) if present[j] and (speaker == speakers[j]) == same]
                flags.append(float(bool(js)))
                if not js:
                    delta.append(torch.zeros_like(product))
                    continue
                scores = [(F.cosine_similarity(t[i], t[j], dim=0)
                           + F.cosine_similarity(m[i], m[j], dim=0)) / 2 for j in js]
                weight = torch.stack(scores).softmax(0)
                delta.append(sum(w * (t[j] * m[i] - t[i] * m[j]) for w, j in zip(weight, js)))
            gates = gate(torch.cat((product, *delta, product.new_tensor(flags)))).tanh().chunk(3)
            rows.append(product + 0.5 * sum(g * v for g, v in zip(gates, [product, *delta])))
        batches.append(torch.stack(rows))
    return torch.stack(batches)


def test_retrieval_values_and_gradients_against_per_sentence_oracle():
    ids = torch.tensor([[0, 1, 1, 2, 0, 0, 1, 0], [2, 2, 0, -1, -1, -1, -1, -1]])
    visible = ids.ge(0)[..., None].expand(-1, -1, 3).clone()
    visible[0, 1, 0] = visible[0, 2, 1] = visible[0, 4, 2] = False
    relations = SpeakerRelationBuilder.build(ids, ids.ge(0))
    rng = torch.Generator().manual_seed(99)
    factors = {m: torch.randn(*ids.shape, FACTOR, generator=rng, dtype=torch.double, requires_grad=True)
               for m in ("A", "V", "T")}
    products = interaction_pairs(factors, visible, additive=False)
    context = fusion.ContextFusion(2026, "full").double()
    _open_gates(context)
    actual = context(products, factors, visible, relations)
    expected = {}
    for i, m in enumerate(("A", "V")):
        valid = visible[..., 2] & visible[..., i]
        expected["T" + m] = _slow_pair(context.gate, factors["T"], factors[m], ids, valid)
        torch.testing.assert_close(actual["T" + m], expected["T" + m], rtol=1e-10, atol=1e-10)
    parameters = (*factors.values(), *context.gate.parameters())
    got = torch.autograd.grad(sum(x.square().sum() for x in actual.values()), parameters)
    want = torch.autograd.grad(sum(x.square().sum() for x in expected.values()), parameters)
    for i, (a, b) in enumerate(zip(got, want)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        assert torch.count_nonzero(a) and torch.isfinite(a).all()
        if i < 3:
            assert not torch.count_nonzero(a[~visible[..., i]])


@pytest.mark.parametrize("meld", [False, True])
def test_only_the_receiver_changes_in_all_four_readouts_and_gradients(meld):
    model = _model("full", meld).eval()
    _open_gates(model.context)
    data = _inputs(meld)
    seen = []
    model.classifier[0].register_forward_pre_hook(lambda m, args: seen.append(args[0]))
    if meld:
        out = model(**data, return_current=True)
        h0 = out["current"]
        graph_args = (data["speakers"], data["mask"])
    else:
        out = model(**data, collect_mechanism=True)
        h0 = out.interactions["current"]
        relations = SpeakerRelationBuilder.build(data["speaker_ids_int"], out.mask)
        graph_args = (out.adjacency, relations, out.mask)
        for i, layer in enumerate(out.layer_states[1:], 1):
            parts = out.readout_components
            torch.testing.assert_close(parts[f"track_p_depth_{i}"] + parts[f"track_q_depth_{i}"],
                                       layer, atol=2e-5, rtol=2e-5)
    integrated, local = seen
    _exact(local, F.pad(h0, (0, 4 * 384)))
    star, actual = integrated[..., :384], integrated[..., 384:]
    _exact(star[..., :-FACTOR], h0[..., :-FACTOR])
    assert not torch.allclose(star, h0)
    # Re-evaluate the unmodified graph once per target, changing that row alone.
    expected = []
    for t in range(h0.size(1)):
        nodes = torch.cat((h0[:, :t], star[:, t:t+1], h0[:, t+1:]), dim=1)
        layers = model.graph_core(nodes, *graph_args)
        expected.append(torch.cat([layer[:, t] for layer in layers], dim=-1))
    expected = torch.stack(expected, dim=1)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    params = (model.interaction.weight, model.context.gate[-1].weight, *model.graph_core.parameters())
    a = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), params)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
        assert torch.count_nonzero(x) and torch.isfinite(x).all()


@pytest.mark.parametrize("meld", [False, True])
@pytest.mark.parametrize("mode", ["full", "local", "single"])
def test_local_supervision_bypasses_graph_and_main_loss_trains_new_parameters(meld, mode):
    model = _model(mode, meld).eval()
    _open_gates(model.context)
    data = _inputs(meld)
    if meld:
        details = model(**data, return_current=True)
        logits = details["logits"]
        auxiliaries = (details["text_logits"], details["av_logits"])
    else:
        out = model(**data, collect_mechanism=True)
        logits, details = out.logits_ta, out.interactions
        auxiliaries = tuple(out.auxiliary.values())
    independent = [details["current"], *auxiliaries]
    if mode != "single":
        independent.append(details["local_logits"])
    later = (*model.context.parameters(), *model.graph_core.parameters())
    unreachable = torch.autograd.grad(sum(v.square().sum() for v in independent), later,
                                      allow_unused=True, retain_graph=True)
    assert all(g is None for g in unreachable)
    loss = logits.square().sum() + sum(v.square().sum() for v in auxiliaries)
    grads = torch.autograd.grad(loss, tuple(model.parameters()))
    assert all(torch.isfinite(g).all() and torch.count_nonzero(g) for g in grads)
    by_name = dict(zip(dict(model.named_parameters()), grads))
    # The local control shares all parameters, with the two history terms inactive.
    for history in (by_name["context.gate.0.weight"][:, FACTOR:],
                    by_name["context.gate.2.weight"][FACTOR:]):
        assert bool(history.count_nonzero()) == (mode != "local")


@pytest.mark.parametrize("meld", [False, True])
@torch.no_grad()
def test_nonzero_gate_prefix_relabelling_and_structural_ablations(meld):
    data = _inputs(meld)
    speaker_field = "speakers" if meld else "speaker_ids_int"
    mask = data["mask" if meld else "attention_mask"]
    renamed = dict(data)
    renamed[speaker_field] = torch.where(mask, (8 if meld else 19) - data[speaker_field], -1)
    prefix = {k: v[:, :3] for k, v in data.items() if k != "lengths"}
    if not meld:
        prefix["lengths"] = prefix["attention_mask"].sum(-1)

    def run(net, batch):
        if meld:
            result = net(**batch, return_current=True)
            return result["logits"], result
        result = net(**batch)
        return result.logits_ta, result.interactions

    results = {}
    for mode in fusion.STRUCTURES:
        net = _model(mode, meld).eval()
        _open_gates(net.context)
        logits, details = run(net, data)
        _exact(logits, run(net, renamed)[0])
        torch.testing.assert_close(logits[:, :3], run(net, prefix)[0], rtol=2e-5, atol=2e-5)
        restored = net.deployment()
        _exact(logits, run(restored, data)[0])
        assert not torch.count_nonzero(logits[~mask])
        assert all(not torch.count_nonzero(v[~mask]) for v in details.values())
        results[mode] = logits, details
    full, details = results["full"]
    _exact(full, results["stable"][0])
    _exact(full[:, 0], results["local"][0][:, 0])
    assert not torch.allclose(full, results["local"][0])
    assert not torch.allclose(full, results["single"][0])
    for _, part in results.values():
        _exact(part["current"], details["current"])
        if "local_logits" in part:
            _exact(part["local_logits"], details["local_logits"])


@torch.no_grad()
def test_missing_features_cannot_supply_current_or_past_evidence():
    data = _inputs(False)
    model = _model("full", False).eval()
    _open_gates(model.context)
    valid = data["attention_mask"][..., None].expand(-1, -1, 3).clone()
    valid[0, 0, 0] = valid[0, 1, 1] = valid[0, 2, 2] = False
    out = model(**data, availability=valid)
    altered = {k: v.clone() for k, v in data.items()}
    for i, key in enumerate(("audio_features", "visual_features", "text_features")):
        altered[key][0, i].fill_(10)
    _exact(out.logits_ta, model(**altered, availability=valid).logits_ta)
    for i, pair in enumerate(("TA", "TV")):
        assert not out.interactions[pair][~(valid[..., i] & valid[..., 2])].count_nonzero()
    for selector in ("A", "V", "T", "AV"):
        missing = model(**data, active_modalities=selector)
        assert not missing.interactions["q"].count_nonzero()
        _exact(missing.layer_states[0], missing.interactions["current"])

    # All-zero MELD audio/visual rows are unavailable, independently of text.
    meld = _model("full", True).eval()
    _open_gates(meld.context)
    data = _inputs(True)
    data["visual"].zero_()
    data["audio"].zero_()
    output = meld(**data, return_current=True)
    assert not output["current"][..., -64:].count_nonzero()
    assert torch.isfinite(output["logits"]).all()
    data["audio"][1, -1, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        meld(**data)


def test_checkpoint_identity_and_input_rejection():
    model = _model("full", False)
    state = model.state_dict()
    _model("full", False).load_state_dict(state, strict=True)
    for wrong in (_model("stable", False), fusion.candidate(42, "full"), model.deployment()):
        with pytest.raises(ValueError, match="identity"):
            wrong.load_state_dict(state)
    with pytest.raises(ValueError, match="mode"):
        _model("other", True)
    with pytest.raises(ValueError, match="mode"):
        _model("other", False)
    data = _inputs(False)
    data["speaker_ids_int"][0, 1] = 19
    with pytest.raises(ValueError, match="two speaker"):
        model(**data)
    data = _inputs(False)
    data["text_features"][-1, -1, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        model(**data)
