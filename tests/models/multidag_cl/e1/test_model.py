from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from models.multidag_cl.e1 import E1FusionTAV
from models.multidag_cl.e1.model import _change_track_readouts, _speaker_ema
from models.multidag_cl.fusion.model import FusionTAV
from models.multidag_cl.graph_core_variants.common import row_operator
from scripts.runtime.multidag_cl_fusion.runtime import paired_model
from scripts.runtime.multidag_cl_fusion.spec import make_final_config


ARMS = ("A0", "A", "B0", "B")
CPU_TOLERANCE = {"atol": 1e-6, "rtol": 1e-5}


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inputs():
    generator = torch.Generator().manual_seed(73)
    lengths = torch.tensor([6, 4, 2])
    mask = torch.arange(6)[None] < lengths[:, None]
    return {
        "text_features": torch.randn(3, 6, 1024, generator=generator) * mask[..., None],
        "audio_features": torch.randn(3, 6, 1582, generator=generator) * mask[..., None],
        "visual_features": torch.randn(3, 6, 342, generator=generator) * mask[..., None],
        "speaker_ids_int": torch.tensor([[19, 19, 4, 19, 4, 4], [8, 3, 8, 3, -1, -1], [4, 4, -1, -1, -1, -1]]),
        "attention_mask": mask,
        "lengths": lengths,
    }


def model(arm):
    torch.manual_seed(100)
    return E1FusionTAV(make_final_config("F0", 100), arm, seed=100)


def labels(mask):
    return torch.arange(int(mask.sum())) % 6


@pytest.mark.parametrize("arm", ARMS)
def test_shared_initialization_main_and_rng_are_exact(arm):
    f0, reference, _ = paired_model(make_final_config("F0", 100), device="cpu")
    candidate = model(arm)
    assert torch.equal(torch.get_rng_state(), reference.rng)
    assert all(torch.equal(candidate.state_dict()[name], value) for name, value in reference.shared.items())
    twin_arm = {"A": "A0", "A0": "A", "B": "B0", "B0": "B"}[arm]
    twin = model(twin_arm)
    assert candidate.e1.state_dict().keys() == twin.e1.state_dict().keys()
    assert all(torch.equal(value, twin.e1.state_dict()[name]) for name, value in candidate.e1.state_dict().items())
    with pytest.raises(ValueError, match="identity"):
        candidate.load_state_dict(twin.state_dict(), strict=True)
    count = sum(parameter.numel() for parameter in candidate.parameters())
    assert count == (1_660_578 if arm.startswith("A") else 1_666_896)

    observed = {}
    hooks = [candidate.paper_encoder.register_forward_hook(
        lambda _module, _args, _out: observed.setdefault("encodings", []).append(True))]
    hooks.append(candidate.classifier[-2].register_forward_hook(
        lambda _module, _args, out: observed.setdefault("dropout", []).append(out)))
    hooks.append(candidate.classifier[-1].register_forward_pre_hook(
        lambda _module, args: observed.setdefault("final", []).append(args[0])))
    if arm.startswith("A"):
        hooks.append(candidate.e1["main_condition"].register_forward_pre_hook(
            lambda _module, args: observed.setdefault("condition", []).append(args[0])))

    batch = inputs()
    torch.set_rng_state(reference.rng)
    original_output = f0(**batch)
    after_f0 = torch.get_rng_state()
    torch.set_rng_state(reference.rng)
    candidate_output = candidate(**batch)
    for hook in hooks:
        hook.remove()
    assert torch.equal(after_f0, torch.get_rng_state())
    assert len(observed["dropout"]) == len(observed["encodings"]) == len(observed["final"]) == 1
    assert observed["dropout"][0] is observed["final"][0]
    if arm.startswith("A"):
        assert observed["condition"][0] is observed["final"][0]
    for field in ("h_ta", "logits_ta", "prob_ta", "mask", "adjacency"):
        assert torch.equal(getattr(candidate_output, field), getattr(original_output, field))
    assert all(torch.equal(actual, expected) for actual, expected in
               zip(candidate_output.layer_states, original_output.layer_states))
    gold = labels(original_output.mask)
    assert torch.equal(F.cross_entropy(candidate_output.logits_ta[candidate_output.mask], gold),
                       F.cross_entropy(original_output.logits_ta[original_output.mask], gold))


def test_ema_history_mask_and_autograd_against_hand_computation():
    projected = torch.tensor([[[2, 10], [6, 110], [99, 20], [8, 14], [5, 0], [0, 4]],
                              [[9, 3], [7, 7], [100, 100], [100, 100], [100, 100], [100, 100]]],
                             dtype=torch.float32).unsqueeze(-1).requires_grad_()
    first = torch.tensor([[1, 1, 0, 1, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    available = torch.tensor([[[1, 1], [1, 0], [0, 1], [1, 1], [1, 1], [1, 0]],
                              [[1, 1], [1, 1], [0, 0], [0, 0], [0, 0], [0, 0]]], dtype=torch.bool)
    relative, a_history = _speaker_ema(projected, first, available, relative=True, collect_mechanism=True)
    absolute, a0_history = _speaker_ema(projected, first, available, relative=False, collect_mechanism=True)
    assert torch.equal(relative[0, ..., 0], torch.tensor([[0, 0], [4, 0], [0, 0], [5, 4], [0, -20], [-5, 0]]))
    assert torch.equal(absolute[0, ..., 0], torch.tensor([[0, 0], [6, 0], [0, 0], [8, 14], [0, 0], [0, 0]]))
    assert not relative[1].count_nonzero() and not absolute[1].count_nonzero()
    assert all(torch.equal(a, b) for a, b in zip(a_history, a0_history))
    reference_norm, seen = a_history
    assert torch.equal(reference_norm[0], torch.tensor([[0, 0], [2, 10], [0, 0], [3, 10], [0, 20], [5, 15]]))
    assert torch.equal(seen[0], torch.tensor([[0, 0], [1, 1], [0, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool))
    relative_grad, = torch.autograd.grad(relative[0, 3, 0, 0], projected)
    expected_grad = torch.zeros_like(projected)
    expected_grad[0, 0, 0, 0] = -0.75
    expected_grad[0, 1, 0, 0] = -0.25
    expected_grad[0, 3, 0, 0] = 1
    assert torch.equal(relative_grad, expected_grad)


def test_change_readouts_use_f0_dense_operator_and_match_prefix_sum_reference(monkeypatch):
    from models.multidag_cl.e1 import model as candidate_module
    from models.multidag_cl.graph_core_variants import track as track_module

    operators = []

    def remember_operator(*args, **kwargs):
        operator = row_operator(*args, **kwargs)
        operators.append(operator)
        return operator

    def inspect_readouts(changes, operator, mask, first, residual):
        assert operator is operators[-1]
        actual = _change_track_readouts(changes, operator, mask, first, residual)
        origin = torch.stack((first, mask & ~first), dim=1)
        initial = changes[:, None] * origin[..., None]
        state = initial
        expected = []
        for depth in range(1, 5):
            state = (state.cumsum(dim=-2) / torch.arange(1, mask.shape[-1] + 1)[None, None, :, None]
                     + residual * initial) * mask[:, None, :, None]
            if depth in (2, 4):
                expected.extend((torch.where(first[..., None], state[:, 0], state[:, 1]) * mask[..., None],
                                 torch.where(first[..., None], state[:, 1], state[:, 0]) * mask[..., None]))
        for actual_value, expected_value in zip(actual, expected):
            torch.testing.assert_close(actual_value, expected_value, **CPU_TOLERANCE)
        # The first valid change is generated by speaker one at t=1 and propagated
        # to the second speaker's first observation at t=2.
        assert not actual[0][0, 2].count_nonzero()
        assert actual[1][0, 2].count_nonzero()
        return actual

    monkeypatch.setattr(track_module, "row_operator", remember_operator)
    monkeypatch.setattr(candidate_module, "_change_track_readouts", inspect_readouts)
    candidate = model("A").eval()
    with torch.no_grad():
        candidate.e1["change_output"].weight.fill_(0.01)
        out = candidate(**inputs(), collect_mechanism=True)
    assert len(operators) == 1
    assert out.mechanism["audio_first_observation"][0, 2]
    assert out.mechanism["visual_first_observation"][0, 2]
    assert out.mechanism["residual_norm"][0, 2] > 0
    assert not out.mechanism["residual_norm"][:, 0].count_nonzero()
    assert not out.mechanism["residual_norm"][~out.mask].count_nonzero()


@pytest.mark.parametrize("arm", ARMS)
def test_nonzero_candidates_are_causal_and_dialogue_local(arm):
    candidate = model(arm).eval()
    head = "change_output" if arm.startswith("A") else "extra_output"
    with torch.no_grad():
        candidate.e1[head].weight.normal_(std=0.08)
    batch = inputs()
    availability = batch["attention_mask"][..., None].expand(-1, -1, 3).clone()
    availability[0, 3, :2] = False
    batch["availability"] = availability
    changed = deepcopy(batch)
    for feature in ("text_features", "audio_features", "visual_features"):
        changed[feature][0, 3:] += 30
        changed[feature][1:] *= -5
    changed["speaker_ids_int"][0, 3:] = 4
    changed["availability"][0, 4:, :] = False
    single = {name: value[:1] for name, value in batch.items()}
    with torch.no_grad():
        full, altered, alone = [candidate(**item, collect_mechanism=True) for item in (batch, changed, single)]
        truncated = []
        for length in range(1, batch["attention_mask"].shape[-1]):
            prefix = {name: value[:, :length] if value.ndim > 1 else value.clamp_max(length)
                      for name, value in batch.items()}
            truncated.append(candidate(**prefix, collect_mechanism=True))
    assert not full.logits_ta[~full.mask].count_nonzero()
    fields = [(value, getattr(altered, name), [getattr(item, name) for item in truncated], getattr(alone, name))
              for name, value in (("logits_ta", full.logits_ta), ("h_ta", full.h_ta))]
    if arm.startswith("B"):
        fields.extend((getattr(full.auxiliary, name), getattr(altered.auxiliary, name),
                       [getattr(item.auxiliary, name) for item in truncated], getattr(alone.auxiliary, name))
                      for name in ("text_logits", "extra_logits"))
    fields.extend((value, altered.mechanism[key], [item.mechanism[key] for item in truncated], alone.mechanism[key])
                  for key, value in full.mechanism.items())
    for original, future, prefixes, isolated in fields:
        torch.testing.assert_close(original[0, :3], future[0, :3], **CPU_TOLERANCE)
        for length, prefix in enumerate(prefixes, start=1):
            torch.testing.assert_close(original[0, :length], prefix[0], **CPU_TOLERANCE)
        torch.testing.assert_close(original[0], isolated[0], **CPU_TOLERANCE)
    if arm.startswith("A"):
        assert full.mechanism["audio_missing"][0, 3]
        assert full.mechanism["visual_missing"][0, 3]
        assert full.mechanism["audio_change_norm"][0, 3] == full.mechanism["visual_change_norm"][0, 3] == 0
        assert full.mechanism["residual_norm"][0, 3] > 0


@pytest.mark.parametrize("arm", ("A0", "A"))
def test_a_zero_head_then_projection_gradients(arm):
    candidate = model(arm)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=5e-4, eps=1e-6, weight_decay=0, foreach=False)
    remaining = [parameter for name, parameter in candidate.e1.named_parameters() if name != "change_output.weight"]
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        output = candidate(**inputs())
        F.cross_entropy(output.logits_ta[output.mask], labels(output.mask)).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in candidate.parameters())
        assert candidate.e1["change_output"].weight.grad.count_nonzero()
        assert all(bool(p.grad.count_nonzero()) == bool(step) for p in remaining)
        before = candidate.e1["change_output"].weight.detach().clone()
        optimizer.step()
        assert not torch.equal(before, candidate.e1["change_output"].weight)


@pytest.mark.parametrize("arm", ("B0", "B"))
def test_b_encoded_views_gradient_routing_and_strict_deployment(arm):
    candidate = model(arm)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=5e-4, eps=1e-6, weight_decay=0, foreach=False)
    batch = inputs()
    views, incoming_conditions, graph_outputs, graph_weight_grad_flags = [], [], [], []
    hooks = [candidate.graph_core.register_forward_pre_hook(lambda _module, args: views.append(args[0])),
             candidate.graph_core.register_forward_hook(lambda _module, _args, out: graph_outputs.append(out)),
             candidate.graph_core.readouts[0].register_forward_pre_hook(
                 lambda layer, _args: graph_weight_grad_flags.append(layer.weight.requires_grad)),
             candidate.e1["text_condition"].register_forward_pre_hook(
                 lambda _module, args: incoming_conditions.append(args[0]))]
    prefixes = {
        "main": ("paper_encoder.", "graph_core.", "classifier."),
        "text": ("paper_encoder.text_", "e1.text_output."),
        "extra": ("paper_encoder.audio_", "paper_encoder.visual_", "e1.av_readout.",
                  "e1.text_condition.", "e1.extra_output."),
    }
    named = list(candidate.named_parameters())
    for step in range(2):
        views.clear()
        incoming_conditions.clear()
        graph_outputs.clear()
        graph_weight_grad_flags.clear()
        optimizer.zero_grad(set_to_none=True)
        output = candidate(**batch, collect_mechanism=True)
        assert len(views) == 3 and views[0] is output.layer_states[0]
        assert graph_weight_grad_flags == [True, False, False]
        assert not views[1][..., :200].count_nonzero()
        assert torch.equal(views[1][..., 200:], output.encoded_modalities["T"])
        assert not views[2][..., 200:].count_nonzero()
        assert torch.equal(views[2][..., :100], output.encoded_modalities["A"])
        assert torch.equal(views[2][..., 100:200], output.encoded_modalities["V"])
        text_logits = output.auxiliary.text_logits
        extra_logits = output.auxiliary.extra_logits
        condition, = incoming_conditions
        assert not condition.requires_grad
        expected_text = F.linear(torch.cat((views[1], *graph_outputs[1]), dim=-1),
                                 candidate.e1["text_output"].weight, candidate.e1["text_output"].bias)
        assert torch.equal(text_logits, expected_text)
        if arm == "B":
            assert torch.equal(condition, text_logits.detach().softmax(-1))
            residual = extra_logits - text_logits.detach()
        else:
            assert torch.equal(condition, torch.full_like(condition, 1 / 6))
            residual = extra_logits
        expected_av = torch.cat((views[2], graph_outputs[2][-1]), dim=-1)
        expected_readout = F.linear(expected_av, candidate.e1["av_readout"].weight)
        expected_modulation = 1 + F.linear(condition, candidate.e1["text_condition"].weight).tanh()
        raw = 2 * F.linear(expected_readout * expected_modulation, candidate.e1["extra_output"].weight).tanh()
        torch.testing.assert_close(residual, raw - raw.mean(dim=-1, keepdim=True), **CPU_TOLERANCE)
        assert bool(residual.count_nonzero()) == bool(step)
        torch.testing.assert_close(residual.mean(dim=-1), torch.zeros_like(residual[..., 0]), **CPU_TOLERANCE)
        assert residual.abs().max() <= 4
        gold = labels(output.mask)
        losses = {name: F.cross_entropy(logits[output.mask], gold) for name, logits in
                  (("main", output.logits_ta), ("text", text_logits), ("extra", extra_logits))}
        for name, loss in losses.items():
            gradients = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True, retain_graph=True)
            for (parameter_name, _), grad in zip(named, gradients):
                if parameter_name.startswith(prefixes[name]):
                    assert grad is not None and grad.isfinite().all()
                    cold = name == "extra" and step == 0 and parameter_name != "e1.extra_output.weight"
                    assert bool(grad.count_nonzero()) != cold, parameter_name
                else:
                    assert grad is None, (name, parameter_name)
        joint = losses["main"] + 0.10 * losses["text"] + 0.15 * losses["extra"]
        joint.backward()
        before = candidate.e1["extra_output"].weight.detach().clone()
        optimizer.step()
        assert not torch.equal(before, candidate.e1["extra_output"].weight)

    for hook in hooks:
        hook.remove()
    f0 = FusionTAV(make_final_config("F0", 100)).eval()
    deploy_state = candidate.f0_deployment_state()
    assert deploy_state.keys() == f0.state_dict().keys()
    assert not f0.load_state_dict(deploy_state, strict=True).missing_keys
    candidate.eval()
    views.clear()
    graph_hook = candidate.graph_core.register_forward_pre_hook(lambda _module, args: views.append(args[0]))
    with torch.no_grad():
        eval_output = candidate(**batch)
        assert eval_output.auxiliary is None and len(views) == 1
        assert torch.equal(eval_output.logits_ta, f0(**batch).logits_ta)
        rng = torch.get_rng_state()
        diagnostic = candidate(**batch, collect_mechanism=True)
        assert torch.equal(eval_output.logits_ta, diagnostic.logits_ta)
        assert torch.equal(rng, torch.get_rng_state())
        assert diagnostic.auxiliary is not None and len(views) == 4
    graph_hook.remove()
