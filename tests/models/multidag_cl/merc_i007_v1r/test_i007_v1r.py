"""SYNTHETIC_ONLY tests for the original V1 factory with recipe R."""

import sys
from pathlib import Path
from uuid import uuid4

import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import observe_dropout
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_merc_i007.binding import PARENT, synthetic_data
from scripts.runtime.multidag_cl_merc_i007.recipe import h0_only, objective
from scripts.runtime.multidag_cl_merc_i007_v1ls.runtime import Runtime as LSRuntime
from scripts.runtime.multidag_cl_merc_i007_v1n.runtime import Runtime as NRuntime
from scripts.runtime.multidag_cl_merc_i007_v1r.runtime import Runtime
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _batch():
    speakers = torch.tensor([[11, 7, 11, 7], [3, 3, -1, -1]])
    mask = speakers >= 0
    generator = torch.Generator().manual_seed(100)
    inputs = {f"{name}_features": torch.randn(2, 4, width, generator=generator) * mask[..., None]
              for name, width in (("text", 1024), ("audio", 1582), ("visual", 342))}
    return dict(inputs, speaker_ids_int=speakers, attention_mask=mask, lengths=mask.sum(-1))


def _initialization_reference():
    expected = {}

    def remember(prefix, layer):
        for name, value in layer.named_parameters():
            expected[f"{prefix}.{name}"] = value.detach()

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(100)
        for key, inputs, private, bottleneck in (
                ("A", 1582, 96, 128), ("V", 342, 64, 96), ("T", 1024, 160, 224)):
            layers = (("input", nn.Linear(inputs, private)), ("input_norm", nn.LayerNorm(private)),
                      ("down", nn.Linear(private, bottleneck)), ("up", nn.Linear(bottleneck, private)),
                      ("output_norm", nn.LayerNorm(private)), ("factor", nn.Linear(private, 64, bias=False)))
            for name, layer in layers:
                remember(f"encoders.{key}.{name}", layer)
        remember("interaction", nn.Linear(128, 64, bias=False))
        remember("classifier.0", nn.Linear(1920, 300))
        remember("auxiliary_heads.T", nn.Linear(64, 6))
        remember("auxiliary_heads.AV", nn.Linear(128, 6))
        torch.random.default_generator.manual_seed(10000303)
        remember("classifier.2", nn.Linear(300, 300))
        remember("classifier.5", nn.Linear(300, 6))
        torch.random.default_generator.manual_seed(10000301)
        for depth in range(4):
            remember(f"graph_core.readouts.{depth}", nn.Linear(768, 384, bias=False))
    return expected


def test_v1_controls_have_original_parameters_and_first_dropout_signature():
    batch = _batch()
    expected = _initialization_reference()
    model_ids, bases, signatures = [], [], []
    for _ in range(3):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(100)
            before = json_identity(training_rng_identity(torch.device("cpu")))
            model = DeepIntegrated003(PRODUCT)
            assert before == json_identity(training_rng_identity(torch.device("cpu")))
            state = {name: value.detach() for name, value in model.named_parameters()}
            assert set(state) == set(expected)
            for name, value in state.items():
                torch.testing.assert_close(value, expected[name], atol=0, rtol=0, msg=name)
            assert state_digest(state) == state_digest(expected)
            # Tracked historical Linux qualification remains separate. The
            # Windows CPU build has its own previously observed native digest.
            if sys.platform == "win32" and torch.__version__ == "2.6.0+cpu":
                assert state_digest(state) == "757260cd290976fc0195252a2098a51ff8a3f2ccb85ef837ac9294725ad7bc26"
            assert sum(p.numel() for p in state.values()) == 2326402
            with observe_dropout(model.classifier[4]) as calls:
                out = model(**batch)
            signatures.append((before, json_identity(training_rng_identity(torch.device("cpu"))), calls))
            bases.append(out.logits_ta.detach())
            model_ids.append(model)
            assert out.h_ta.shape == (2, 4, 1920) and out.layer_states[0].shape[-1] == 384
            assert model.get_extra_state()["auxiliary_weights"] == {"T": .1, "AV": .1}
            assert model.classifier[4].p == .4
    assert signatures[0] == signatures[1] == signatures[2]
    assert signatures[0][2] == [{"shape": [2, 4, 300], "training": True}]
    assert all(torch.equal(base, bases[0]) for base in bases)
    storage = [{p.untyped_storage().data_ptr() for p in model.parameters()} for model in model_ids]
    assert all(not storage[i] & storage[j] for i in range(3) for j in range(i + 1, 3))
    model = model_ids[0].eval()
    target = model.deployment()
    assert sum(p.numel() for p in target.parameters()) == 2325238
    with torch.no_grad():
        torch.testing.assert_close(model(**batch).logits_ta, target(**batch).logits_ta, atol=0, rtol=0)


def test_r_local_head_and_centered_logit_gradient():
    model = DeepIntegrated003(PRODUCT)
    output = model(**_batch())
    z = output.logits_ta[output.mask]
    labels = torch.full_like(output.mask, -100, dtype=torch.int64)
    labels[output.mask] = torch.arange(len(z)) % 6
    true = labels[output.mask]
    hard = F.cross_entropy(z, true)
    rng = torch.random.get_rng_state()
    local = h0_only(model, output)
    losses, denominators, schedule = objective("V1-R", 140, model, output, labels, hard)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert set(denominators) == {"hard_ce", "local_ce", "center_sq", "text_ce", "extra_ce"}
    assert list(denominators.values()) == [len(z)] * 5 and schedule["aux_weight"] == .0625
    joined = torch.cat((output.layer_states[0], torch.zeros_like(output.h_ta[..., 384:])), dim=-1)
    deterministic = model.classifier[5](F.relu(model.classifier[2](F.relu(model.classifier[0](joined)))))
    torch.testing.assert_close(local[output.mask], deterministic[output.mask], atol=0, rtol=0)
    local_grads = torch.autograd.grad(losses["local_ce"], tuple(model.graph_core.parameters()),
                                     retain_graph=True, allow_unused=True)
    assert all(gradient is None for gradient in local_grads)
    centered = z - z.mean(-1, keepdim=True)
    expected = hard + .005 * centered.square().sum(-1).mean() + .15 * F.cross_entropy(local[output.mask], true)
    expected += .0625 * sum(F.cross_entropy(aux[output.mask], true) for aux in output.auxiliary.values())
    torch.testing.assert_close(losses["backward_objective"], expected)
    grad, = torch.autograd.grad(losses["backward_objective"], output.logits_ta, retain_graph=True)
    dz = (z.softmax(-1) - F.one_hot(true, 6) + .01 * centered) / len(z)
    torch.testing.assert_close(grad[output.mask], dz)
    assert grad[~output.mask].count_nonzero() == 0
    losses["backward_objective"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_real_v1_outer_runtime_rejects_other_control_checkpoints():
    def build(key, cls, directory):
        config = yaml.safe_load(Path(f"configs/multidag_cl/merc_i007_{key}/seed100.yaml").read_bytes())
        experiment = {**config, **HOLD, "scope": "synthetic", "synthetic_only": True,
                      "endpoint_epoch": 2, "batch_id": f"syn_{key}_checkpoint_isolation"}
        return cls(synthetic_data(2), experiment=experiment, data_identity={"kind": "SYNTHETIC_ONLY"},
                   git_head=PARENT, synthetic=True, ledger=directory / "last_possible_update.json")

    scratch = Path("tmp/I007/synthetic/checkpoint_isolation") / uuid4().hex
    run = scratch / "run"
    train_r = build("v1r", Runtime, run)
    assert train_arm(train_r, run, epochs=2, stop_after=1) is None
    last = load_checkpoint(run / "checkpoints/last_model.pt", torch.device("cpu"))
    train_r.validate_last(last)
    for key, cls in (("v1n", NRuntime), ("v1ls", LSRuntime)):
        other = build(key, cls, scratch / key)
        # The original PRODUCT architecture deliberately has the same
        # model-level identity in all arms. The runtime envelope is the
        # mandatory identity boundary for arm and recipe.
        assert other.model.get_extra_state() == last["model_state_dict"]["_extra_state"]
        with pytest.raises(ValueError, match="checkpoint identity differs"):
            other.validate_last(last)
