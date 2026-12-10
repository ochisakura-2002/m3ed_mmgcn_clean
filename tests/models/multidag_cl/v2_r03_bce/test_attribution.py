from collections import defaultdict
import csv
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.analysis.models.multidag_cl import v2_r03_bce_analysis as analysis
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.protocol_b_analysis import csv_write
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError
from scripts.runtime.multidag_cl_v2_r03.objective import add_objective as r03_objective
from scripts.runtime.multidag_cl_v2_r03.spec import CONFIG as R03_CONFIG, load_recipe as r03_recipe
from scripts.runtime.multidag_cl_v2_r03_bce.history import read_r03
from scripts.runtime.multidag_cl_v2_r03_bce.runtime import add_objective, check_update
from scripts.runtime.multidag_cl_v2_r03_bce.spec import ARM, CONFIG, GROUP, ROOT, SCHEMA, TASK, load_recipe
from scripts.workflows.benchmarks import run_merc_v2_r03_bce as cli
from utils.output_paths import resolve_output_paths


@pytest.fixture
def root():
    directory = ROOT / 'tmp/r2_attribution_003/test_cases' / uuid4().hex[:12]
    directory.mkdir(parents=True)
    return directory


def test_objective_matches_r03_reference_and_excludes_hinge_gradient():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(100)
            model = DeepIntegrated003(PRODUCT).train()
        inputs, labels = fixture(torch.device('cpu'), lengths=(8, 3))
        inputs.pop('availability')
        output = model(**inputs)
        main, n = masked_cross_entropy(output.logits_ta, labels, output.mask)
        l0, _ = objectives(output, labels, main)
        r03, bce = l0.copy(), l0.copy()
        pair = r03_objective(r03, model, output, inputs['speaker_ids_int'], labels, output.mask, n)
        view = add_objective(bce, model, output, inputs['speaker_ids_int'], labels, output.mask, n)
        assert view.labels.numel() < n and torch.equal(pair.u, view.logits)
        assert torch.equal(r03['reference_ce'], bce['reference_ce'])
        assert set(bce) == set(l0) | {'reference_ce'}
        parameters = (output.layer_states[0], *model.classifier.parameters())
        reference_only = l0['objective'] + .10 * pair.reference_loss
        wanted = torch.autograd.grad(reference_only, parameters, retain_graph=True)
        observed = torch.autograd.grad(bce['objective'], parameters, retain_graph=True)
        for got, expected in zip(observed, wanted):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        hinge = torch.autograd.grad(pair.same_loss, output.layer_states[0])[0]
        assert hinge.count_nonzero()  # A live R03 Hinge gradient would have changed this fixture.
        short, short_labels = fixture(torch.device('cpu'), lengths=(2, 1))
        short.pop('availability')
        no_history = model(**short)
        losses = {'objective': no_history.logits_ta.sum()}
        unchanged = losses['objective']
        assert add_objective(losses, model, no_history, short['speaker_ids_int'], short_labels, no_history.mask, 3) is None
        assert losses == {'objective': unchanged} and losses['objective'] is unchanged
    finally:
        torch.set_num_threads(previous)


def test_recipe_and_history_fail_closed(root):
    assert r03_recipe(R03_CONFIG)['history_margin']['same_history_weight'] == .10
    recipe = load_recipe()
    assert recipe['task'] == TASK and recipe['arm'] == ARM and recipe['protocol_b'] == 'NOT_RUN'
    assert recipe['training'] == r03_recipe()['training']
    changed = root / 'changed.yaml'
    changed.write_text(CONFIG.read_text(encoding='utf-8').replace('reference_weight: 0.10', 'reference_weight: 0.11'),
                       encoding='utf-8')
    with pytest.raises(ValueError, match='locked'):
        load_recipe(changed)
    with pytest.raises(FileNotFoundError):
        read_r03(root / 'missing.tar.gz', None)
    with pytest.raises(ReferenceError, match='SHA256'):
        read_r03(changed, None)
    with pytest.raises(ValueError, match='Hinge'):
        check_update({'same_hinge': 0}, enabled=True)
    with pytest.raises(SystemExit):
        cli.main(['run', '--experiment-date', '20261210', '--batch-id', 'no_approval'])


def smoke_args(action, root, batch_id, *options):
    return [action, '--experiment-date', '20261210', '--batch-id', batch_id, '--synthetic-root', str(root), *options]


def smoke_paths(root, batch_id):
    return resolve_output_paths(output_base=root, experiment_date='20261210', experiment_group=f'{GROUP}_synthetic',
                                batch_id=batch_id, run_id=f'v2_r03_bce_s100_{batch_id}')


def test_synthetic_resume_and_archive(root, monkeypatch):
    threads = torch.get_num_threads()
    export = cli.export

    def interrupted(*args, **kwargs):
        raise OSError('publication interrupted after training')

    try:
        assert cli.main(smoke_args('smoke', root, 'continuous')) == 0
        assert cli.main(smoke_args('smoke', root, 'resume', '--stop-after', '1')) == 0
        monkeypatch.setattr(cli, 'export', interrupted)
        assert cli.main(smoke_args('resume-training', root, 'resume', '--synthetic')) != 0
        paths = smoke_paths(root, 'resume')
        state_path = paths.manifest_root / 'state.json'
        state = json.loads(state_path.read_bytes())
        assert state['phase'] == 'analysis' and state['task'] == TASK
        monkeypatch.setattr(cli, 'export', export)
        assert cli.main(smoke_args('resume-analysis', root, 'resume', '--synthetic')) == 0
        assert cli.main(smoke_args('collect', root, 'resume', '--synthetic')) == 0
        assert cli.main(smoke_args('smoke', root, 'resume')) != 0
    finally:
        torch.set_num_threads(threads)
    continuous = smoke_paths(root, 'continuous')
    for filename in ('best_model.pt', 'last_model.pt'):
        a, b = [load_checkpoint(run / 'checkpoints' / filename, torch.device('cpu'))
                for run in (paths.run_root, continuous.run_root)]
        assert _state_identity(a['model_state_dict']) == _state_identity(b['model_state_dict'])
        torch.testing.assert_close(a['optimizer_state_dict'], b['optimizer_state_dict'], rtol=0, atol=0)
        assert a['selector'] == b['selector'] and a['batch_pairing'] == b['batch_pairing']
        updates = [[{k: v for k, v in step.items() if k != 'update_seconds'}
                    for e in ckpt['history'] for step in e['steps']] for ckpt in (a, b)]
        assert updates[0] == updates[1] and all('same_hinge' not in step for step in updates[0])
    identity = json.loads((paths.run_root / 'run_identity.json').read_bytes())
    assert SCHEMA in json.dumps(identity) and ARM in json.dumps(identity)
    for name in ('Best', 'E30'):
        results = [json.loads((p.run_root / 'result.json').read_bytes())[name] for p in (paths, continuous)]
        assert results[0] == results[1] and results[0]['reference_predictions']
    verified = cli.Batch.verify_archive(paths.analysis_root.with_suffix('.tar.gz'))
    assert verified['classification']['status'] == 'NOT_EVALUATED' and verified['updates'] == 2
    preflight = json.loads((paths.manifest_root / 'preflight.json').read_bytes())
    assert preflight['probes']['mathematics']['shared_rng_exact']
    assert preflight['probes']['gradients']['same_source_gradient'] == 0
    assert preflight['probes']['gradients']['other_source_gradient'] > 0


def test_fixed_reference_intersection_and_paired_dialogue_bootstrap():
    expected = [('u0', 'd0', 0), ('u1', 'd0', 0), ('u2', 'd1', 0), ('u3', 'd1', 0), ('u4', 'd1', 0)]
    groups = ('NO_HISTORY', 'SHIFT', 'NO_HISTORY', 'STABLE', 'SHIFT')

    def rows(pred):
        return [{'utterance_id': uid, 'dialogue_id': did, 'true_label_id': y, 'shift_group': group, 'predicted_label_id': p}
                for (uid, did, y), group, p in zip(expected, groups, pred)]

    tables = defaultdict(list)
    analysis.protection(tables, expected, 'Best', rows([0, 0, 1, 0, 0]), rows([0, 0, 0, 0, 1]),
                        rows([0, 1, 0, 0, 0]), rows([0, 0, 1, 1, 0]))
    all_rows = {r['group']: r for r in tables['fixed_reference_protection']}
    assert all_rows['ALL']['intersection'] == 3 and all_rows['ALL']['coverage'] == .6
    assert all_rows['HAS_HISTORY']['r03_damaged'] == all_rows['HAS_HISTORY']['bce_damaged'] == 1
    assert all_rows['HAS_HISTORY']['bce_gained_protection'] == all_rows['HAS_HISTORY']['bce_lost_protection'] == 1
    assert all_rows['SHIFT']['bce_minus_r03_pp'] == 100 and all_rows['STABLE']['bce_minus_r03_pp'] == -100
    assert all_rows['SHIFT']['nonempty_draws'] < all_rows['SHIFT']['bootstrap_draws']
    assert {row['utterance_id'] for row in tables['protection_population'] if row['in_intersection']} == {'u0', 'u1', 'u3'}


def test_three_arm_analysis_export_and_replay_on_synthetic_endpoints(root):
    turns = [turn for i in range(3) for turn in dialogue_history({
        'dialogue_id': f'd{i}', 'utterance_ids': [f'u{i}_{j}' for j in range(6)],
        'labels': torch.tensor([0, 1, 0, 3, 4, 5]), 'speaker_ids_int': torch.tensor([0, 1, 0, 1, 0, 1]),
    })]
    expected = [(row['utterance_id'], row['dialogue_id'], row['true_label']) for row in turns]

    def model_endpoints(arm_index):
        endpoints = {}
        for endpoint, epoch in zip(analysis.ENDPOINTS, (11, 30)):
            gold = torch.tensor([row[2] for row in expected])
            index = torch.arange(len(gold))
            wrong = (index % (arm_index + 2) == 0) | ((epoch == 30) & (index == 1))
            prediction = (gold + wrong.long()) % 6
            logits = torch.nn.functional.one_hot(prediction, 6).double() * (2 + epoch / 100)
            rows = [{'utterance_id': uid, 'dialogue_id': did, 'true_label': label, 'predicted_label': int(p),
                     'logits': score, 'probabilities': probs}
                    for (uid, did, label), p, score, probs in zip(expected, prediction, logits.tolist(), logits.softmax(-1).tolist())]
            loss = float(torch.nn.functional.cross_entropy(logits, gold))
            endpoints[endpoint] = {**_endpoint(rows, expected, loss)[0], 'epoch': epoch, 'predictions': rows}
        return endpoints

    def training(endpoints):
        return {
            'trajectory': [{'epoch': e, 'population': pop, **endpoints['Best' if e == 11 else 'E30']['metrics']}
                           for e in range(1, 31) for pop in ('Fit', 'Dev')],
            'training_objective': [{'epoch': e, 'objective': 1.0} for e in range(1, 31)],
            'optimizer_steps': [{'step': step} for step in range(1, 211)],
        }

    arms = (PRODUCT, analysis.R03, ARM, analysis.R03_REFERENCE, analysis.REFERENCE)
    endpoints = {arm: model_endpoints(i) for i, arm in enumerate(arms)}
    r03 = SimpleNamespace(endpoints={(arm, ep): endpoints[arm][ep] for arm in (analysis.R03, analysis.R03_REFERENCE)
                                     for ep in analysis.ENDPOINTS}, tables=training(endpoints[analysis.R03]))
    bundle = analysis.Bundle(r03, training(endpoints[PRODUCT]))
    tables = defaultdict(list, training(endpoints[ARM]))
    for endpoint in analysis.ENDPOINTS:
        items = {}
        for arm in (ARM, analysis.REFERENCE, PRODUCT):
            selected = endpoints[arm][endpoint]
            items[arm] = analysis.collect_endpoint(tables, arm, endpoint, selected, expected, turns, selected['epoch'])
        analysis.paired_tables(tables, expected, endpoint, bundle.reference_comparison, items[analysis.REFERENCE], items[ARM])
        analysis.paired_tables(tables, expected, endpoint, bundle.v1_comparison, items[PRODUCT], items[ARM])
    bundle.add_tables(tables, expected, turns, reference=True)
    for name, records in tables.items():
        if records:
            csv_write(root / f'{name}.csv', records)

    def read(name):
        return list(csv.DictReader((root / f'{name}.csv').read_text(encoding='utf-8').splitlines()))

    proof = {(arm, endpoint): [row for row in read('predictions') if (row['arm'], row['endpoint']) == (arm, endpoint)]
             for arm in arms for endpoint in analysis.ENDPOINTS}
    receipt = {'r03_comparator': {
        'git_head': analysis.R03_HEAD, 'batch_id': analysis.R03_BATCH, 'archive_sha256': analysis.R03_SHA256,
        'best_epoch': 11, 'end_epoch': 30, 'best_metrics': endpoints[analysis.R03]['Best']['metrics'],
    }}
    identity = {'task': TASK, 'recipe': load_recipe(), 'mode': 'formal'}
    bundle.verify_tables(read, proof, identity, receipt)
    assert len(read('class_pairs')) == 5 * 2 * 15
    assert len(read('protection_population')) == len(turns) * 2
    assert {r['metric'] for r in read('paired_bootstrap')} == {'accuracy', 'weighted_f1', 'macro_f1', 'uar', 'nll', 'brier', 'ece10'}

    def tampered(name):
        rows = read(name)
        if name == 'fixed_reference_protection':
            rows[0]['intersection'] = '999'
        return rows

    with pytest.raises(ValueError, match='does not reproduce'):
        bundle.verify_tables(tampered, proof, identity, receipt)
