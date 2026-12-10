from copy import deepcopy

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_r03.objective import add_objective, pair_statistics, representations, same_predecessors
from scripts.runtime.multidag_cl_v2_r03.preflight import first_update_signature, resource_probe
from scripts.runtime.multidag_cl_v2_r03.qualification import gradient_qualification, numerical_qualification
from scripts.runtime.multidag_cl_v2_r03.runtime import Runtime, check_update
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch


@pytest.fixture(autouse=True, scope='module')
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_independent_fp64_history_and_losses():
    model = DeepIntegrated003(PRODUCT)
    report = numerical_qualification(model, fixture(torch.device('cpu'), lengths=(128, 13, 1)))
    assert report['argmax_changes'] == dict.fromkeys(('original_full', 'deterministic_full', 'reference', 'v_equals_full'), 0)
    assert report['max_absolute_errors']['representation'] <= 8e-6
    assert report['support'] == 137


def test_isolated_direct_gradient_and_analytic_reference():
    report = gradient_qualification(DeepIntegrated003(PRODUCT), fixture(torch.device('cpu'), lengths=(9, 7)))
    assert report['nonzero_h0'] == report['eligible_h0'] == [[0, 0], [0, 2]]
    assert report['finite_difference_gold_gradient'] == pytest.approx(report['analytic_gold_gradient'], abs=1e-9)


def test_one_eligible_target_does_not_supervise_other_targets_and_counts_all_main_targets():
    model = DeepIntegrated003(PRODUCT)
    inputs, labels = fixture(torch.device('cpu'), lengths=(8, 3))
    output = model(**inputs)
    target = torch.zeros_like(output.mask)
    target[0, :3] = True  # early turns lack their own prior, and one prior has all modalities unavailable
    labels[~target] = -100
    losses = {'objective': output.logits_ta.sum() * 0}
    pair = add_objective(losses, model, output, inputs['speaker_ids_int'], labels, target, 3)
    assert pair.labels.tolist() == [2]
    assert pair.denominator == 3
    assert pair.reference_loss.item() == pytest.approx(pair.reference_ce.item() / 3)
    assert pair.same_loss.item() == pytest.approx(pair.hinge.item() / 3)
    current, same, other = representations(model, output, inputs['speaker_ids_int'])
    assert not output.availability[0, 0].any()
    assert same_predecessors(output, inputs['speaker_ids_int'])[0, 2]
    assert same.detach()[0, 2].count_nonzero() == 0  # legal predecessor contributes a zero-valued source
    assert not any(value.detach()[~output.mask].count_nonzero() for value in (current, same, other))
    grad, = torch.autograd.grad(pair.reference_loss, [output.layer_states[0]])
    assert grad[0, 2].abs().sum() > 0
    assert grad[0, 1].abs().sum() > 0
    assert grad[0, 0].abs().sum() == 0  # same-speaker history is absent from L_b
    assert grad[0, 3:].abs().sum() == 0 and grad[1].abs().sum() == 0


def _capture_updates(runtime, batch):
    logits = []
    hook = runtime.model.classifier[5].register_forward_hook(
        lambda layer, args, output: logits.append(output.detach().clone()) if output.ndim == 3 and runtime.model.training else None)
    try:
        records = [runtime.train_step(batch) for _ in range(2)]
    finally:
        hook.remove()
    return {'logits': logits, 'rows': records, 'rng': training_rng_identity(runtime.device),
            'params': state_digest({key: p.detach() for key, p in runtime.model.named_parameters()}),
            'gradient': state_digest({key: p.grad for key, p in runtime.model.named_parameters()}),
            'optimizer': deepcopy(runtime.optimizer.state_dict()), 'initialization': runtime.initialization,
            'sampler': runtime.audit_sampler(epochs=2)}


@pytest.mark.parametrize('enabled', [False, True])
def test_off_and_zero_support_update_exactly_match_frozen_v1(enabled, monkeypatch):
    datasets = {split: SyntheticDialogues(split) for split in ('train', 'dev')}
    common = {'experiment': {}, 'data_identity': {}, 'git_head': 'synthetic', 'synthetic': True}
    batch = synthetic_batch([2, 1] if enabled else [6, 3])
    old = _capture_updates(CandidateRuntime(PRODUCT, datasets, **common), batch)

    def should_not_run(*args, **kwargs):
        raise AssertionError('history representation was constructed')

    monkeypatch.setattr('scripts.runtime.multidag_cl_v2_r03.objective.representations', should_not_run)
    new = _capture_updates(Runtime(datasets, enabled=enabled, **common), batch)
    for key in ('initialization', 'sampler', 'params', 'gradient', 'rng'):
        assert new[key] == old[key]
    for a, b in zip(new['logits'], old['logits']):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for a, b in zip(new['rows'], old['rows']):
        assert {key: a[key] for key in b if key != 'update_seconds'} == {k: v for k, v in b.items() if k != 'update_seconds'}
        if enabled:
            assert a['history_margin'] == pair_statistics(None)
            assert a['reference_ce'] == a['same_hinge'] == 0
    torch.testing.assert_close(new['optimizer'], old['optimizer'], atol=0, rtol=0)


def test_first_on_update_preserves_full_logits_rng_and_l0_values_at_equal_weights():
    datasets = {split: SyntheticDialogues(split) for split in ('train', 'dev')}
    kwargs = {'experiment': {}, 'data_identity': {}, 'git_head': 'synthetic', 'synthetic': True}
    batch = synthetic_batch([8, 3, 2])
    off = _capture_updates(Runtime(datasets, enabled=False, **kwargs), batch)
    on = _capture_updates(Runtime(datasets, enabled=True, **kwargs), batch)
    assert len(on['logits']) == len(off['logits']) == 2
    torch.testing.assert_close(on['logits'][0], off['logits'][0], atol=0, rtol=0)
    for key in ('hard_ce', 'text_ce', 'extra_ce', 'dropout', 'rng_before_sha256', 'rng_after_sha256'):
        assert on['rows'][0][key] == off['rows'][0][key]
    assert on['rng'] == off['rng'] and on['params'] != off['params']
    assert on['rows'][0]['history_margin']['support'] == 7
    assert on['rows'][0]['reference_ce'] > 0 and on['rows'][0]['same_hinge'] > 0
    check_update(on['rows'][0], enabled=True)
    with pytest.raises(ValueError, match='support or loss'):
        check_update({**on['rows'][0], 'same_hinge': .9}, enabled=True)


def test_preflight_uses_original_dropout_signature_and_measures_synthetic_only():
    device = torch.device('cpu')
    model = DeepIntegrated003(PRODUCT)
    inputs, _ = fixture(device, lengths=(7, 1))
    inputs.pop('availability')
    before = training_rng_identity(device)
    with torch.random.fork_rng(), observe_dropout(model.classifier[4]) as calls:
        model(**inputs)
        after = json_identity(training_rng_identity(device))
    batch = {'dialogue_ids': ['a', 'b'], 'max_length': 7}
    signature = [json_identity(before), after, calls]
    assert first_update_signature(model, batch, signature)['full_logits_exact']
    assert training_rng_identity(device) == before
    with pytest.raises(ValueError, match='first-update'):
        first_update_signature(model, batch, ['0' * 64, after, calls])
    usage = resource_probe(model, 8, batch_size=2, repeats=2, warmup=1)
    assert usage['auxiliary_positions'] == 12 and usage['readout_grid_positions'] == 16
    assert usage['optimizer_updates'] == 0 and usage['shared_rng_match']
