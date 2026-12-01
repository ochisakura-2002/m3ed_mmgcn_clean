"""Independent equations and full-model checks in project FP32."""

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import BLOCKS, DeepIntegrated003, PRODUCT
from models.experimental.multidag_cl_design005_cie import CIEModel, HistoryEvidence, build_model, strict_history
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_design005_cie.preflight import pair_first_update
from scripts.runtime.multidag_cl_design005_cie.runtime import PARAMETERS, Runtime
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


def dense_pair_oracle(model, factors, visible, mask, speaker):
    length = mask.size(1)
    valid = mask[:, :, None] & mask[:, None, :]
    q = torch.arange(length)
    strict = (q[:, None] > q) & valid
    causal = (q[:, None] >= q) & valid
    row = causal.to(torch.float32) / (q + 1)[None, :, None]
    identity = torch.diag_embed(mask.float())
    coefficient = (row @ (row + .1 * identity) + .1 * identity) * strict
    same = speaker[:, :, None] == speaker[:, None, :]
    products = []
    for name in ("TA", "TV", "AT", "VT"):
        current, history = name
        e, values = factors[current], factors[history]
        f = model.queries[name](e).sigmoid()
        k = model.keys[history](values).sigmoid()
        kernel = 1 + f @ k.transpose(1, 2)
        source_ok = visible[:, None, :, BLOCKS.index(history)]
        current_ok = visible[:, :, BLOCKS.index(current), None]
        weights = (coefficient * kernel * source_ok).unsqueeze(2) * torch.stack((same, ~same), dim=2)
        mass = weights.sum(-1, keepdim=True)
        mean = torch.einsum("blrs,bsv->blrv", weights, values) / torch.where(mass > 0, mass, 1.)
        products.append(e[:, :, None] * mean * current_ok.unsqueeze(-1))
    return model.combine(torch.cat(products, dim=-1)).flatten(start_dim=2) * .5


@pytest.mark.parametrize("length", [1, 7, 128])
def test_dense_pair_forward_and_gradient(length):
    rng = torch.Generator().manual_seed(751)
    mask = torch.arange(length)[None] < torch.tensor([[length], [max(1, length - 3)]])
    speaker = torch.randint(0, 2, mask.shape, generator=rng)
    visible = (torch.rand(*mask.shape, 3, generator=rng) > .2) & mask.unsqueeze(-1)
    factors = {m: torch.randn(*mask.shape, 64, generator=rng).requires_grad_() for m in BLOCKS}
    model = CIEModel().cie
    actual, _ = model(factors, visible, mask, (speaker == speaker[:, :1]) & mask)
    expected = dense_pair_oracle(model, factors, visible, mask, speaker)
    assert not actual[:, 0].count_nonzero()
    assert not actual[~mask].count_nonzero()
    torch.testing.assert_close(actual, expected, atol=8e-7, rtol=2e-5)
    probe = torch.randn(actual.shape, generator=rng)
    inputs = (*factors.values(), *model.parameters())
    left = torch.autograd.grad((actual * probe).sum(), inputs)
    right = torch.autograd.grad((expected * probe).sum(), inputs)
    for a, b in zip(left, right):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    print(f"L={length} max forward={(actual - expected).detach().abs().max().item():.9g} "
          f"max gradient={max(float((a-b).abs().max()) for a,b in zip(left, right)):.9g}")


def test_independent_incremental_cache_reference():
    rng = torch.Generator().manual_seed(847)
    x = torch.randn(3, 2, 128, 3, 5, 65, generator=rng)
    mask = torch.arange(128) < torch.tensor([[128], [31], [1]])
    x = x * mask[:, None, :, None, None, None]
    scans = []
    cache0 = torch.zeros_like(x[:, :, 0])
    cache1 = torch.zeros_like(cache0)
    for i, current in enumerate(x.unbind(2)):
        denom = i + 1
        s1 = cache0 / denom
        scans.append((cache1 + s1) / denom * mask[:, i, None, None, None, None])
        # Both history reads happen before commit.
        cache0 = cache0 + current
        cache1 = cache1 + s1 + (1 / denom + .1) * current
    target = torch.stack(scans, dim=2)
    actual = strict_history(x, mask)
    torch.testing.assert_close(actual, target, atol=2e-7, rtol=2e-5)
    print(f"streaming S2 max absolute error={(actual - target).abs().max().item():.9g}")


def test_legal_zero_and_independent_masses():
    model = HistoryEvidence()
    with torch.no_grad():
        for layer in (*model.keys.values(), *model.queries.values(), model.combine):
            layer.weight.zero_()
        model.combine.weight[:, :64].copy_(torch.eye(64))
    # Turn 0 contributes full mass with zero A. Turn 1 has value 2.
    shape = (1, 3, 64)
    factors = {m: torch.ones(shape) for m in BLOCKS}
    factors["A"][0, 0] = 0.
    factors["A"][0, 1] = 2.
    mask = torch.ones(1, 3, dtype=torch.bool)
    available = torch.ones(1, 3, 3, dtype=torch.bool)
    evidence, trace = model(factors, available, mask, mask, diagnose=True)
    expected = (.1 + 1/2 + 1/3) / ((.1 + 1 + 1/2 + 1/3) + (.1 + 1/2 + 1/3))
    torch.testing.assert_close(evidence[0, 2, :64], torch.full((64,), expected))
    assert not evidence[0, :, 64:].count_nonzero()
    assert [trace["same_TA"][key] for key in ("zero", "one", "multi")] == [1, 1, 1]
    assert trace["other_TA"]["zero"] == 3
    available[0, 0, 0] = False
    single, _ = model(factors, available, mask, mask)
    torch.testing.assert_close(single[0, 2, :64], torch.ones(64))
    available[0, 2, 2] = False
    no_query, _ = model(factors, available, mask, mask)
    assert not no_query[0, 2].count_nonzero()


def test_complete_model_causality_masking_and_post_e0_gradient():
    batch = synthetic_batch([11, 7])
    inputs = checked_input(batch, "cpu")
    model = CIEModel().eval()
    valid = inputs["attention_mask"]
    available = valid[..., None].expand(-1, -1, 3).clone()
    available[0, 2] = False
    available[1, 3, 0] = False
    with torch.no_grad():
        model.history_to_classifier.weight.copy_(torch.linspace(-.02, .02, 38400).reshape(300, 128))
        baseline = model(**inputs, availability=available)
        assert baseline.readout_components["history_first"].count_nonzero()
        assert not baseline.history_evidence[0, 2].count_nonzero()
        assert not baseline.history_evidence[~valid].count_nonzero()
        assert not baseline.logits_ta[~valid].count_nonzero()
        assert not baseline.history_evidence[:, 0].count_nonzero()

        perturbed = {k: v.clone() for k, v in inputs.items()}
        changed = available.clone()
        for key in ("audio_features", "visual_features", "text_features"):
            perturbed[key][0, 5:] *= -9
            perturbed[key][1, :7] *= 7
        changed[0, 5:] = ~changed[0, 5:]
        changed[1, :7] = ~changed[1, :7]
        perturbed["speaker_ids_int"][0, 5:] ^= 1
        future = model(**perturbed, availability=changed)
        torch.testing.assert_close(future.logits_ta[0, :5], baseline.logits_ta[0, :5], rtol=0, atol=0)
        torch.testing.assert_close(future.history_evidence[0, :5], baseline.history_evidence[0, :5], rtol=0, atol=0)
        prefix = {k: v[:1, :5] for k, v in inputs.items() if k != "lengths"}
        prefix["lengths"] = torch.tensor([5])
        earlier = model(**prefix, availability=available[:1, :5])
        torch.testing.assert_close(earlier.logits_ta[0], baseline.logits_ta[0, :5], atol=2e-6, rtol=2e-5)
        remapped = model(**{**inputs, "speaker_ids_int": 92 - 37 * inputs["speaker_ids_int"]}, availability=available)
        torch.testing.assert_close(remapped.logits_ta, baseline.logits_ta, rtol=0, atol=0)
        single = model(**{**inputs, "speaker_ids_int": torch.zeros_like(inputs["speaker_ids_int"])},
                       availability=available)
        assert not single.history_evidence[..., 64:].count_nonzero()
        deployed = model.deployment()
        torch.testing.assert_close(deployed(**inputs, availability=available).logits_ta, baseline.logits_ta, rtol=0, atol=0)
        assert not hasattr(deployed, "auxiliary_heads")
        with pytest.raises(ValueError, match="identity"):
            deployed.load_state_dict(build_model(enabled=False, deploy=True).state_dict())
        with pytest.raises(ValueError, match="identity"):
            deployed.load_state_dict(model.state_dict())

    output = model(**inputs, availability=available, collect_mechanism=True)
    ce, _ = masked_cross_entropy(output.logits_ta, batch["labels"], valid)
    new = [p for k, p in model.named_parameters() if k.startswith(("cie.", "history_to_classifier."))]
    grads = torch.autograd.grad(ce, new, retain_graph=True)
    assert all(torch.isfinite(g).all() and g.count_nonzero() for g in grads)
    loss, counts = objectives(output, batch["labels"], ce)
    assert counts == {"hard_ce": 18, "text_ce": 17, "extra_ce": 16}
    assert all(g is None for g in torch.autograd.grad(loss["text_ce"] + loss["extra_ce"], new, allow_unused=True))
    empty = model(**inputs, availability=torch.zeros_like(available), collect_mechanism=True)
    ce, _ = masked_cross_entropy(empty.logits_ta, batch["labels"], valid)
    loss, counts = objectives(empty, batch["labels"], ce)
    assert counts == {"hard_ce": 18, "text_ce": 0, "extra_ce": 0}
    assert not empty.history_evidence.count_nonzero()
    for name, head in (("text_ce", "T"), ("extra_ce", "AV")):
        assert loss[name].item() == 0.
        assert all(not g.count_nonzero() for g in torch.autograd.grad(loss[name], model.auxiliary_heads[head].parameters()))
    selector = model(**inputs, active_modalities="T", availability=available)
    assert not selector.history_evidence.count_nonzero()


def test_bad_model_inputs_and_private_rng():
    rng = training_rng_identity("cpu")
    model = build_model(enabled=True)
    off = build_model(enabled=False)
    assert type(off) is DeepIntegrated003
    off.load_state_dict(DeepIntegrated003(PRODUCT).state_dict(), strict=True)
    assert training_rng_identity("cpu") == rng
    assert tuple(sum(p.numel() for p in m.parameters()) for m in (model, model.deployment())) == PARAMETERS
    assert sum(p.numel() for p in model.cie.keys.parameters()) + sum(
        p.numel() for p in model.cie.queries.parameters()) == 1820
    inputs = checked_input(synthetic_batch([5, 4]), "cpu")
    inputs["speaker_ids_int"][0, 2] = 97
    with pytest.raises(ValueError, match="at most two"):
        model(**inputs)
    inputs["speaker_ids_int"][0, 2] = 0
    inputs["attention_mask"][0, 1] = False
    with pytest.raises(ValueError, match="contiguous prefix"):
        model(**inputs)
    inputs["attention_mask"][0, 1] = True
    with pytest.raises(ValueError, match="availability"):
        model(**inputs, availability=torch.ones(2, 5, 3))
    with pytest.raises(ValueError, match="exact zero padding"):
        model(**{**inputs, "audio_features": inputs["audio_features"] + 1})
    with pytest.raises(ValueError, match="identity"):
        model.load_state_dict(off.state_dict())
    with pytest.raises(ValueError, match="strict checkpoint"):
        model.load_state_dict(model.state_dict(), strict=False)


def test_pairing_gate_against_frozen_p():
    datasets = {name: SyntheticDialogues(name) for name in ("train", "dev")}
    runtime = Runtime(datasets, experiment={}, data_identity={}, git_head="cpu", synthetic=True)
    batch = synthetic_batch([7, 4])
    evidence = pair_first_update(runtime, batch)
    assert evidence["logits_max_abs"] == evidence["l0_max_abs"] == evidence["shared_gradient_max_abs"] == 0.
    assert evidence["dropout_rng"][2][0]["shape"] == [2, 7, 300]
    assert evidence["head_gradient_norm"] > 0
    assert len(evidence["dropout_rng"][2][0]["visible_mask_sha256"]) == 64
    assert runtime.optimizer_steps == 0 and not runtime.optimizer.state
