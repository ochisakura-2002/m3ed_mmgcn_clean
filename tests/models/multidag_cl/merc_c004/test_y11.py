"""C004's graph separation, shared gradients and native update invariants."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import collate
from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.experimental.merc_c004.model import ARM, C004, four_corners, make_model, strict_history
from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.analysis.models.multidag_cl.merc_c004 import screen
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_merc_c004.runtime import Runtime, joint_objective, signature
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def graph_views(x, speakers, mask, core):
    adjacency = build_causal_utterance_adjacency(mask, mask.sum(1), self_loop=False)
    relations = SpeakerRelationBuilder.build(speakers, mask)
    readouts = core(x, adjacency, relations, mask)
    return torch.cat((x, *readouts), dim=-1)


def abstract_double_graph(x, speakers, mask, core):
    # TrackCore's public validator is FP32-only. Exercise the recurrence in FP64
    # without weakening it, then exercise the actual core in the FP32 case.
    first = (speakers == speakers[:, :1]) & mask
    tracks = torch.stack((first, mask & ~first), dim=1)
    initial = x[:, None] * tracks[..., None]
    valid = mask[:, :, None] & mask[:, None, :]
    k = valid.tril().to(x.dtype) / torch.arange(1, x.size(1) + 1, dtype=x.dtype)[None, :, None]
    messages, states = initial, [x]
    for readout in core.readouts:
        messages = torch.einsum("bij,bkjh->bkih", k, messages) + .1 * initial
        a, b = messages.unbind(1)
        same = torch.where(first[..., None], a, b)
        other = torch.where(first[..., None], b, a)
        states.append(readout(torch.cat((same, other), dim=-1)))
    return torch.cat(states, dim=-1)


def lower_triangle_reference(x, speakers, mask, core):
    n = x.size(1)
    lower = torch.ones((n, n), dtype=x.dtype).tril()
    k = lower / torch.arange(1, n + 1, dtype=x.dtype)[:, None]
    eye = torch.eye(n, dtype=x.dtype)
    same = speakers[:, :, None] == speakers[:, None, :]
    valid = mask[:, :, None] & mask[:, None, :]
    operator = eye
    result = []
    for readout in core.readouts:
        operator = k @ operator + .1 * eye
        strict = operator.tril(-1)[None, :, :] * valid
        self_past, other_past = torch.bmm(strict * same, x), torch.bmm(strict * ~same, x)
        result.append(readout(torch.cat((self_past, other_past), dim=-1)))
    return torch.cat(result, dim=-1)


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 8e-15), (torch.float32, 2e-6)])
def test_strict_track_values_derivatives_and_long_cancellation(dtype, atol):
    generator = torch.Generator().manual_seed(191)
    n, width = 83, 384
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(539)
        core = TrackCore(width).to(dtype)
    mask = torch.arange(n)[None, :] < torch.tensor([[n], [31]])
    speakers = torch.stack((torch.arange(n) % 2, torch.zeros(n, dtype=torch.long))).masked_fill(~mask, -1)
    raw = torch.randn(2, n, width, dtype=dtype, generator=generator)
    raw[:, :55] *= 1e-3
    raw[:, 55:] *= 6
    x = (raw * mask[..., None]).requires_grad_()
    graph = graph_views if dtype == torch.float32 else abstract_double_graph
    u = graph(x, speakers, mask, core)
    got = strict_history(u, core)
    expected = lower_triangle_reference(x, speakers, mask, core)
    error = (got - expected).abs()
    index = torch.unravel_index(error.argmax(), error.shape)
    current = torch.autograd.grad(got[0, 58].sum(), x, retain_graph=True)[0]
    ref = torch.autograd.grad(expected[0, 58].sum(), x)[0]
    stats = {"dtype": str(dtype), "max_abs": float(error.max()), "argmax_error_index": [int(i) for i in index],
             "reference_at_max_error": float(expected[index]), "observed_at_max_error": float(got[index]),
             "max_relative_nonzero": float((error[expected != 0] / expected[expected != 0].abs()).max()),
             "current_grad_max_abs": float(current[0, 58].abs().max()),
             "reference_grad_max_abs_error": float((current - ref).abs().max())}
    print(json.dumps(stats))
    torch.testing.assert_close(got, expected, atol=atol, rtol=0)
    torch.testing.assert_close(current, ref, atol=atol, rtol=0)
    assert not got[:, 0].count_nonzero() and not got[~mask].count_nonzero()
    assert not ref[0, 58:].count_nonzero() and not ref[1].count_nonzero()
    changed = x.detach().clone()
    changed[0, 58].neg_()
    shifted = strict_history(graph(changed, speakers, mask, core), core)
    torch.testing.assert_close(shifted[0, :59], got[0, :59], atol=atol, rtol=0)
    assert torch.equal(shifted[1], got[1])


def test_four_corners_axis_and_nonfold_directional_derivative():
    head = nn.Sequential(nn.Linear(2, 1), nn.ReLU(), nn.Linear(1, 1), nn.ReLU()).double()
    with torch.no_grad():
        head[0].bias.fill_(.2)
        head[2].weight.fill_(1.7)
        head[2].bias.fill_(.4)
    c = torch.tensor([[[2.], [-.8]]], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([[[-1.], [1.4]]], dtype=torch.float64, requires_grad=True)
    zero = torch.zeros_like(c)
    assert torch.equal(four_corners(head, c, zero, c)[2], zero)
    assert torch.equal(four_corners(head, zero, d, d)[2], zero)
    delta = torch.tensor([[[.21], [-.33]]], dtype=torch.float64)

    def function(u, v):
        return (four_corners(head, u, v, u + v)[2].square()).sum()

    gradient = torch.autograd.grad(function(c, d), (c, d, head[2].weight))
    direct = (function(c + 1e-6 * delta, d - 1e-6 * delta)
              - function(c - 1e-6 * delta, d + 1e-6 * delta)) / 2e-6
    torch.testing.assert_close(direct, ((gradient[0] - gradient[1]) * delta).sum(), rtol=1e-8, atol=1e-9)
    assert gradient[2].abs().item() > 0


def test_model_contract_and_private_gradient():
    data = SyntheticDialogues("train")
    batch = collate([data[0], data[1]])
    inputs = checked_input(batch, "cpu")
    native = DeepIntegrated003(PRODUCT)
    configuration = yaml.safe_load(Path("configs/multidag_cl/merc_c004/seed100.yaml").read_bytes())
    configuration["enabled"] = False
    off = make_model(enabled=configuration["enabled"])
    rng = training_rng_identity(torch.device("cpu"))
    original_parameters = [(k, id(v)) for k, v in native.named_parameters()]
    model = C004(native)
    assert rng == training_rng_identity(torch.device("cpu"))
    assert original_parameters == [(k, id(v)) for k, v in model.named_parameters()]
    assert (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.deployment().parameters())) == (2326402, 2325238)
    assert (state_digest({k: v.detach() for k, v in native.named_parameters()})
            == state_digest({k: v.detach() for k, v in off.named_parameters()}))
    with torch.random.fork_rng(devices=[]):
        first = native(**inputs)
    with torch.random.fork_rng(devices=[]):
        frozen = off(**inputs)
    with torch.random.fork_rng(devices=[]):
        out = model(**inputs, collect_mechanism=True)
    assert torch.equal(first.logits_ta, frozen.logits_ta)
    off_grad = torch.autograd.grad(frozen.logits_ta.square().sum(), tuple(off.parameters()), allow_unused=True)
    old_grad = torch.autograd.grad(first.logits_ta.square().sum(), tuple(native.parameters()), allow_unused=True)
    assert all(a is b is None or torch.equal(a, b) for a, b in zip(old_grad, off_grad))
    assert torch.equal(out.h_ta, first.h_ta)
    for a, b in zip(out.layer_states, first.layer_states):
        assert torch.equal(a, b)
    main, _ = masked_cross_entropy(out.logits_ta, batch["labels"], out.mask)
    losses, denominators = joint_objective(out, batch["labels"], main)
    params = dict(model.named_parameters())
    grad = dict(zip(params, torch.autograd.grad(losses["private_ce"], tuple(params.values()),
                                                retain_graph=True, allow_unused=True)))
    assert set(denominators.values()) == {5}
    assert grad["classifier.0.bias"] is None and grad["classifier.2.weight"] is None
    assert grad["classifier.0.weight"][:, :320].count_nonzero()
    assert not grad["classifier.0.weight"][:, 320:].count_nonzero()
    assert grad["classifier.5.weight"].count_nonzero() and grad["classifier.5.bias"].count_nonzero()
    assert all(grad[f"encoders.{m}.input.weight"].count_nonzero() for m in ("A", "V", "T"))
    assert all(v is None or not v.count_nonzero()
               for k, v in grad.items() if ".factor." in k or k.startswith(("interaction.", "graph_core.")))
    assert torch.isfinite(losses["objective"])
    with pytest.raises(ValueError, match="identity"):
        model.load_state_dict(native.state_dict())
    with pytest.raises(ValueError, match="identity"):
        off.load_state_dict(model.state_dict())
    with pytest.raises(ValueError, match="identity"):
        model.deployment().load_state_dict(model.state_dict())
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(**inputs).logits_ta, model.deployment()(**inputs).logits_ta)


def test_prefix_rename_padding_and_modality_denominators():
    dialogues = SyntheticDialogues("train")
    one, two = dialogues[2], dialogues[0]
    inputs = checked_input(collate([one, two]), "cpu")
    model = make_model(enabled=True).eval()
    before = model(**inputs, collect_mechanism=True)
    assert not before.logits_ta[1, 2:].count_nonzero()
    assert torch.equal(before.prob_ta[1, 2:], torch.full((2, 6), 1 / 6))
    renamed = inputs["speaker_ids_int"].masked_fill(inputs["speaker_ids_int"] == 0, 61)
    renamed = renamed.masked_fill(renamed == 1, 44)
    after = model(**{**inputs, "speaker_ids_int": renamed})
    assert torch.equal(before.logits_ta, after.logits_ta)
    prefix = {**one, "utterance_ids": one["utterance_ids"][:2],
              **{k: v[:2] for k, v in one.items() if isinstance(v, torch.Tensor)}}
    other = model(**checked_input(collate([prefix]), "cpu"))
    torch.testing.assert_close(other.logits_ta[0], before.logits_ta[0, :2], rtol=0, atol=2e-6)
    changed = {**inputs, "audio_features": inputs["audio_features"].detach().clone().requires_grad_()}
    new = model(**changed)
    derivative = torch.autograd.grad(new.logits_ta[0, 1].sum(), changed["audio_features"])[0]
    assert not derivative[0, 2:].count_nonzero() and not derivative[1].count_nonzero()
    for active, expected in (("AV", (0, 6, 0)), ("T", (6, 0, 0)), ("TV", (6, 0, 0)), ("TAV", (6, 6, 6))):
        out = model(**inputs, active_modalities=active, collect_mechanism=True)
        batch = collate([one, two])
        loss, _ = masked_cross_entropy(out.logits_ta, batch["labels"], out.mask)
        losses, count = joint_objective(out, batch["labels"], loss)
        assert (count["text_ce"], count["extra_ce"], count["private_ce"]) == expected
        if active in ("AV", "T"):
            assert not out.interactions["q"].count_nonzero()
        if active == "TV":
            assert not out.interactions["TA"].count_nonzero() and out.interactions["TV"].count_nonzero()
        assert torch.isfinite(losses["objective"])
    missing = torch.zeros((*before.mask.shape, 3), dtype=torch.bool)
    out = model(**inputs, availability=missing, collect_mechanism=True)
    assert torch.equal(out.logits_ta[out.mask], model.classifier[5].bias.expand(6, -1))
    invalid = inputs["audio_features"].clone()
    invalid[1, 2, 0] = 1
    with pytest.raises(ValueError, match="zero padding"):
        model(**{**inputs, "audio_features": invalid})
    third = inputs["speaker_ids_int"].clone()
    third[0, 2] = 2
    with pytest.raises(ValueError, match="two speaker"):
        model(**{**inputs, "speaker_ids_int": third})


def test_native_update_dropout_tape_optimizer_and_diagnostics():
    datasets = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    params = dict(experiment={"arm": ARM, "enabled": True}, data_identity={"synthetic": True},
                  git_head="synthetic", synthetic=True)
    original = CandidateRuntime(PRODUCT, datasets, **params)
    baseline_tape = original.audit_sampler(epochs=2)
    native_batch = next(iter(original.loader("train", epoch=1)))
    native_row = original.train_step(native_batch)
    runtime = Runtime(datasets, **params)
    assert baseline_tape == runtime.audit_sampler(epochs=2)
    assert original.initialization == runtime.initialization
    graph_calls, optimizer_calls, gradient_calls = [], [], []
    graph = runtime.model.graph_core.register_forward_hook(lambda *args: graph_calls.append(1))
    optimizer = runtime.optimizer.register_step_post_hook(lambda *args: optimizer_calls.append(1))
    gradient = next(runtime.model.parameters()).register_hook(lambda grad: gradient_calls.append(1))
    try:
        # Independent diagnostics are enabled for the actual first update. Count the
        # single training graph and backward separately from its diagnostic forward.
        with observe_dropout(runtime.model.classifier[4]) as dropout:
            row = runtime.train_step(native_batch)
    finally:
        graph.remove()
        optimizer.remove()
        gradient.remove()
    assert len(graph_calls) == 2
    assert len(gradient_calls) == 4  # diagnostic main, AV and P, plus the training total
    assert len(optimizer_calls) == 1 and len(runtime.optimizer.state) == len(list(runtime.model.parameters()))
    assert [call["training"] for call in dropout] == [False, True]
    assert signature(row) == signature(native_row)
    assert row["denominators"]["private_ce"] == 20
    assert set(runtime.initial_diagnostics["gradient"]) == {
        "hard_ce", "weighted_text_ce", "weighted_extra_ce", "weighted_private_ce"}


@pytest.mark.parametrize("correct,wf,synthetic,decision", [
    (700, .72, False, "PERFORMANCE_STOP"),
    (701, .7109162689688827, False, "PERFORMANCE_STOP"),
    (701, .7109162689688828, False, "GO_TO_CONFIRM"),
    (706, .72, True, "SYNTHETIC_ONLY"),
])
def test_same_best_gate(correct, wf, synthetic, decision):
    rows = [{"true_label": 1, "predicted_label": int(i < correct)} for i in range(980)]
    assert screen(rows, {"weighted_f1": wf}, synthetic=synthetic)["decision"] == decision
