"""Export and recheck V2-R03 Protocol A training and paired Dev endpoints."""

from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import PurePosixPath
import tarfile
from uuid import uuid4

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _endpoint
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws, resampled_metrics
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_SEED
from scripts.analysis.models.multidag_cl.protocol_b_analysis import csv_write, pairs
from scripts.analysis.models.multidag_cl.v2_r01_r_analysis import METRICS, classification_verdict, render_figures
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import entries, prediction
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r03.objective import MARGIN_BINS
from scripts.runtime.multidag_cl_v2_r03.runtime import check_update, step_rng
from scripts.runtime.multidag_cl_v2_r03.spec import ARM, EPOCHS, SCHEMA, TASK, UPDATES

REFERENCE = 'V2-R03_REMOVE_SAME_STRICT_PAST'
ENDPOINTS = ('Best', 'E30')
LOSS_KEYS = ('hard_ce', 'text_ce', 'extra_ce', 'reference_ce', 'same_hinge', 'objective')


def summarize_steps(steps, enabled, *, loss_keys=LOSS_KEYS):
    values = {}
    for key in loss_keys:
        denominator = key if key in ('text_ce', 'extra_ce') else 'hard_ce'
        total = sum(step['denominators'][denominator] for step in steps)
        values[key] = (sum(step.get(key, 0.) * step['denominators'][denominator] for step in steps) / total
                       if total and (enabled or key not in ('reference_ce', 'same_hinge')) else None)
    values.update(targets=sum(step['valid_targets'] for step in steps), updates=len(steps))
    if not enabled:
        return values
    stats = [step['history_margin'] for step in steps]
    for key in ('support', 'reference_correct', 'reference_wrong', 'reference_ce_sum', 'near_boundary',
                'reference_gold_ties', 'full_gold_ties', 'reference_competitor_ties', 'full_competitor_ties'):
        values[key] = sum(item[key] for item in stats)
    for branch in ('rescue', 'protect'):
        for key in ('support', 'active', 'hinge_sum'):
            values[f'{branch}_{key}'] = sum(item[branch][key] for item in stats)
    for key in ('reference_margin', 'full_margin'):
        present = [item[key] for item in stats if item[key] is not None]
        values[key] = ({'min': min(item['min'] for item in present), 'max': max(item['max'] for item in present),
                        'sum': sum(item['sum'] for item in present),
                        'bins_right_closed': [sum(counts) for counts in zip(*(item['bins_right_closed'] for item in present))]}
                       if present else None)
    return values


def trajectory(history, *, initialization, enabled, tape, support, formal,
               validate_update=check_update, summarize=summarize_steps):
    scores, updates, epochs, tail = [], [], [], []
    previous = json_identity(initialization['first_update_rng'])
    if formal and len(history) != EPOCHS or [e['epoch'] for e in history] != list(range(1, len(history) + 1)):
        raise ValueError('incomplete Fit/Dev epoch trajectory')
    for epoch in history:
        steps = epoch['steps']
        order = tape['train'][str(epoch['epoch'])]
        if len(order) != len(steps) or sum(b['valid_targets'] for b in order) != epoch['fit']['valid_target_count']:
            raise ValueError('epoch order differs from the fixed tape')
        for split in ('Fit', 'Dev'):
            row = epoch[split.lower()]
            if not all(isfinite(row[k]) for k in METRICS):
                raise ValueError('nonfinite Fit or Dev metric')
            scores.append({'epoch': epoch['epoch'], 'population': split, **row})
        for step, batch in zip(steps, order):
            index = len(updates)
            expected = support['batches'][index]
            validate_update(step, enabled=enabled, expected_support=expected['support'])
            if (step['step'] != index + 1 or step['rng_before_sha256'] != previous or batch['sha256'] != expected['batch_sha256']
                    or step['valid_targets'] != batch['valid_targets'] or (formal and len(set(step['denominators'].values())) != 1)):
                raise ValueError('update count, tape, data support or RNG continuity differs')
            previous = step['rng_after_sha256']
            updates.append({'epoch': epoch['epoch'], **step, 'batch_sha256': batch['sha256']})
        epochs.append({'epoch': epoch['epoch'], 'epoch_seconds': epoch['seconds'], 'fit_seconds': epoch['fit_seconds'],
                       'dev_seconds': epoch['dev_seconds'], 'gpu_peak_bytes': epoch['gpu_peak_bytes'],
                       'gpu_peak_reserved_bytes': epoch['gpu_peak_reserved_bytes'], **summarize(steps, enabled)})
    if len(updates) != len(support['batches']) or formal and len(updates) != UPDATES:
        raise ValueError('optimizer update budget differs')
    if len(history) >= 21:
        for split in ('Fit', 'Dev'):
            tail.append({'population': split, 'first_epoch': 21, 'last_epoch': len(history),
                         **{k: float(np.mean([e[split.lower()][k] for e in history[20:]])) for k in METRICS}})
    return {'trajectory': scores, 'optimizer_steps': updates, 'training_objective': epochs, 'tail_metrics': tail}


def paired_tables(tables, expected, endpoint, name, before, after):
    y, a, b = (np.asarray([r[key] for r in source]) for key, source in
               (('true_label_id', after), ('predicted_label_id', before), ('predicted_label_id', after)))
    if [r['utterance_id'] for r in before] != [r['utterance_id'] for r in after]:
        raise ValueError('paired prediction IDs differ')
    for old, new, gold, pre, post in zip(before, after, y, a, b):
        tables['paired_utterances'].append({'endpoint': endpoint, 'comparison': name, 'utterance_id': new['utterance_id'],
            'dialogue_id': new['dialogue_id'], 'shift_group': new['shift_group'], 'gold': int(gold),
            'before': int(pre), 'after': int(post), 'repair': pre != gold and post == gold,
            'damage': pre == gold and post != gold, 'predecessor_before_error': old['previous_same_error'],
            'predecessor_after_error': new['previous_same_error']})
    groups = np.asarray([r['shift_group'] for r in after])
    masks = {'ALL': np.ones(len(y), dtype=bool), **{key: groups == key for key in ('SHIFT', 'STABLE', 'NO_HISTORY')},
             **{f'class_{c}': y == c for c in range(6)}}
    for group, mask in masks.items():
        repair, damage = int((mask & (a != y) & (b == y)).sum()), int((mask & (a == y) & (b != y)).sum())
        tables['paired_transitions'].append({'endpoint': endpoint, 'comparison': name, 'group': group,
            'support': int(mask.sum()), 'repair': repair, 'damage': damage, 'net': repair - damage,
            'both_wrong_different': int((mask & (a != y) & (b != y) & (a != b)).sum())})
    inverse, weights, draws = bootstrap_draws(expected)
    base, candidate = (resampled_metrics(rows, inverse, weights) for rows in (before, after))
    for key in base:
        low, high = np.quantile(candidate[key] - base[key], (.025, .975))
        tables['paired_bootstrap'].append({'endpoint': endpoint, 'comparison': name, 'metric': key, 'low': float(low),
            'high': float(high), 'repeats': len(draws), 'seed': BOOTSTRAP_SEED,
            'draw_sha256': sha256(draws.astype('<i8').tobytes()).hexdigest()})


def collect_endpoint(tables, arm, name, official, expected, turns, epoch):
    rows = _collect_endpoint(tables, arm, name, official, official['metrics'], expected, turns, epoch)
    gold = np.asarray([r['true_label'] for r in official['predictions']])
    logits = np.asarray([r['logits'] for r in official['predictions']])
    tables['class_pairs'].extend({'arm': arm, 'endpoint': name, **row} for row in pairs(gold, logits))
    by_id = {row['utterance_id']: row for row in rows}
    for row, turn in zip(rows, turns):
        prior = turn['previous']
        row.update(previous_same_true_label=prior[2] if prior else None,
                   previous_same_prediction=by_id[prior[1]]['predicted_label_id'] if prior else None,
                   previous_same_error=by_id[prior[1]]['is_error'] if prior else None)
    for group in ('SHIFT', 'STABLE', 'NO_HISTORY'):
        for previous_error in (True, False, None):
            selected = [r for r in rows if r['shift_group'] == group and r['previous_same_error'] is previous_error]
            if selected:
                tables['previous_same_error'].append({'arm': arm, 'endpoint': name, 'group': group,
                    'previous_error': previous_error, 'support': len(selected), 'errors': sum(r['is_error'] for r in selected)})
    return rows


class R03Bundle:
    arm, reference, schema, task = ARM, REFERENCE, SCHEMA, TASK
    loss_keys, margin_bins = LOSS_KEYS, MARGIN_BINS
    reference_comparison, v1_comparison = 'R03_REFERENCE_TO_FULL', 'V1_FULL_TO_R03_FULL'
    trajectory = staticmethod(trajectory)
    render = staticmethod(render_figures)
    mechanism_description = 'Margin histograms, paired transitions, and the preceding same-speaker prediction describe mechanism evidence. '
    report_note = ''
    extra_formal_arms = ()

    def add_tables(self, tables, expected, turns, reference):
        pass

    def verify_tables(self, rows, proof, identity, support):
        pass


def export(directory, archive, result, *, dev, expected, identity, preflight, tape, support, reference, deployment, bundle=None):
    bundle = bundle if bundle is not None else R03Bundle()
    validate_hold(result)
    formal, enabled = identity['mode'] == 'formal', identity['recipe']['enabled']
    if formal != (reference is not None) or formal == result['synthetic_only']:
        raise ValueError('formal analysis requires the authenticated V1 comparator')
    if not directory.exists():
        stage = directory.with_name(f'.{directory.name}.staging-{uuid4().hex}')
        (stage / 'tables').mkdir(parents=True, exist_ok=False)
        tables = defaultdict(list, bundle.trajectory(result['history'], initialization=result['initialization'], enabled=enabled,
                                                     tape=tape, support=support, formal=formal))
        turns = [turn for sample in dev for turn in dialogue_history(sample)]
        for name, epoch in zip(ENDPOINTS, (result['best_epoch'], result['endpoint_epoch'])):
            official = result[name]
            full = collect_endpoint(tables, bundle.arm, name, official, expected, turns, epoch)
            if enabled:
                ref = official['reference_predictions']
                scores = np.asarray([r['logits'] for r in ref])
                gold = np.asarray([r['true_label'] for r in ref])
                ce = float((np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(gold)), gold]).mean())
                metrics = _endpoint(ref, expected, ce)[0]['metrics']
                removed = collect_endpoint(tables, bundle.reference, name, {'predictions': ref, 'metrics': metrics}, expected, turns, epoch)
                paired_tables(tables, expected, name, bundle.reference_comparison, removed, full)
            if reference:
                historic = reference.paired['references'][PRODUCT][name]
                old = collect_endpoint(tables, PRODUCT, name, historic, expected, turns, historic['epoch'])
                paired_tables(tables, expected, name, bundle.v1_comparison, old, full)
        bundle.add_tables(tables, expected, turns, reference)
        baseline = reference.paired['references'][PRODUCT]['Best']['metrics'] if reference else None
        verdict = classification_verdict(result['Best']['metrics'], baseline)
        for name, rows in tables.items():
            if rows:
                csv_write(stage / 'tables' / f'{name}.csv', rows)
        bundle.render(stage, tables)
        for name, data in {'identity': identity, 'preflight': preflight, 'sampler_tape': tape, 'structure': support,
                           'trajectory': result['history'], 'decision': verdict, 'best_deployment_synthetic': deployment(),
                           'checkpoint_identity': {'hashes': result['checkpoints'], 'initialization': result['initialization'],
                               'parameters': PARAMETERS[PRODUCT], 'best_epoch': result['best_epoch'],
                               'endpoint_epoch': result['endpoint_epoch'], 'margin_bins': bundle.margin_bins}}.items():
            write_json_atomic(stage / f'{name}.json', data)
        (stage / 'REPORT.md').write_text(f'# {bundle.arm} Protocol A\n\nMode {identity["mode"]}. Dev FULL selects Best by unrounded '
            'weighted F1, hard CE, and earliest epoch. A synthetic E30 denotes the last smoke epoch. '
            'The same checkpoint supplies FULL and reference predictions. Protocol A performance is assessed from FULL. '
            f'{bundle.mechanism_description}'
            f'All Test counters remain zero.\n{bundle.report_note}', encoding='utf-8')
        files = {p.relative_to(stage).as_posix(): sha256_file(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        write_json_atomic(stage / MANIFEST_NAME, {**HOLD, 'schema': f'{bundle.schema}_analysis_v1', 'task': bundle.task,
            'mode': identity['mode'], 'identity_sha256': json_identity(identity), 'dev_sha256': json_identity(expected),
            'updates': result['optimizer_steps'], 'classification': verdict, 'files': files})
        stage.rename(directory)
    manifest = json.loads((directory / MANIFEST_NAME).read_bytes())
    if manifest['identity_sha256'] != json_identity(identity):
        raise ValueError('the analysis directory belongs to a different batch')
    if not archive.exists():
        pack_verified(directory, archive, manifest['files'])
    checked = verify(archive, bundle=bundle)
    if checked['identity_sha256'] != manifest['identity_sha256']:
        raise ValueError('the published archive belongs to a different batch')
    return checked


def verify(archive, *, bundle=None):
    bundle = bundle if bundle is not None else R03Bundle()
    with tarfile.open(archive, 'r:gz') as stream:
        members = stream.getmembers()
        names = {item.name for item in members}
        if (len(names) != len(members) or MANIFEST_NAME not in names or any(not item.isfile() or
                PurePosixPath(item.name).is_absolute() or '..' in PurePosixPath(item.name).parts or '\\' in item.name
                for item in members)):
            raise ValueError('invalid analysis archive member layout')

        def raw(name):
            return stream.extractfile(name).read()

        def rows(name):
            return list(csv.DictReader(StringIO(raw(f'tables/{name}.csv').decode('utf-8'))))

        manifest = json.loads(raw(MANIFEST_NAME))
        validate_hold(manifest)
        if (manifest['schema'] != f'{bundle.schema}_analysis_v1' or manifest['task'] != bundle.task
                or set(manifest['files']) | {MANIFEST_NAME} != names
                or any(sha256(raw(name)).hexdigest() != digest for name, digest in manifest['files'].items())):
            raise ValueError('analysis member SHA or schema differs')
        identity, preflight, tape, support, history, checkpoints, deployment, decision = (
            json.loads(raw(f'{name}.json')) for name in ('identity', 'preflight', 'sampler_tape', 'structure', 'trajectory',
                                                        'checkpoint_identity', 'best_deployment_synthetic', 'decision'))
        validate_hold(identity)
        validate_hold(preflight)
        formal, enabled = identity['mode'] == 'formal', identity['recipe']['enabled']
        best = min(history, key=lambda r: (-r['dev']['weighted_f1'], r['dev']['loss'], r['epoch']))
        if (identity['mode'] not in ('synthetic', 'formal') or manifest['mode'] != identity['mode']
                or preflight['mode'] != identity['mode'] or preflight['status'] != 'PASS'
                or preflight['optimizer_updates'] != 0 or preflight['real_inferences'] != 0
                or preflight['sampler_sha256'] != json_identity(tape) or not deployment['path_parity']['required_pass']
                or checkpoints['initialization'] != preflight['initialization'] or checkpoints['best_epoch'] != best['epoch']
                or checkpoints['endpoint_epoch'] != len(history) or tuple(checkpoints['parameters']) != PARAMETERS[PRODUCT]
                or json_identity(identity) != manifest['identity_sha256']):
            raise ValueError('analysis preflight, Best, or source identity differs')
        if formal:
            validate_hold(support)
            if (not enabled or identity['preflight_sha256'] != sha256(raw('preflight.json')).hexdigest()
                    or preflight['structure_sha256'] != sha256(raw('structure.json')).hexdigest()):
                raise ValueError('formal analysis did not retain its byte-bound preflight')
        elif preflight['static_support_sha256'] != json_identity(support):
            raise ValueError('synthetic support identity differs')
        replay = bundle.trajectory(history, initialization=checkpoints['initialization'], enabled=enabled, tape=tape,
                                   support=support, formal=formal)
        updates = replay['optimizer_steps']
        if formal and json_identity([step_rng(step) for step in updates]) != preflight['rng_chain_sha256']:
            raise ValueError('formal RNG chain differs from the historic V1 receipt')
        exported = rows('optimizer_steps')
        if len(updates) != manifest['updates'] or len(exported) != len(updates) or any(
                float(row[key]) != entry[key] for row, entry in zip(exported, updates) for key in bundle.loss_keys if key in entry):
            raise ValueError('analysis optimizer table does not match recomputed objectives')
        predictions, scored, proof = rows('predictions'), {}, {}
        for row in rows('overall_metrics'):
            key = (row['arm'], row['endpoint'])
            proof[key] = [p for p in predictions if (p['arm'], p['endpoint']) == key]
            selected = [prediction(p) for p in proof[key]]
            population = entries(selected)
            if key in scored or json_identity(population) != manifest['dev_sha256'] or formal and len(population) != 980:
                raise ValueError('duplicated endpoint or wrong Dev population')
            report, extra, _, _ = _endpoint(selected, population, float(row['loss']))
            if (any(float(row[field]) != report['metrics'][field] for field in METRICS)
                    or any(not isclose(float(row[field]), value, rel_tol=1e-12, abs_tol=1e-12) for field, value in extra.items())):
                raise ValueError('archived endpoint metrics do not reproduce')
            if row['arm'] in (bundle.arm, bundle.reference):
                chosen = best if row['endpoint'] == 'Best' else history[-1]
                if int(row['epoch']) != chosen['epoch'] or row['arm'] == bundle.arm and report['metrics'] != chosen['dev']:
                    raise ValueError('archived FULL or reference endpoint uses a different checkpoint')
            scored[key] = report['metrics']
        arms = {bundle.arm} | ({bundle.reference} if enabled else set()) | ({PRODUCT, *bundle.extra_formal_arms} if formal else set())
        if set(scored) != {(arm, endpoint) for arm in arms for endpoint in ENDPOINTS}:
            raise ValueError('archived endpoint matrix differs')
        bundle.verify_tables(rows, proof, identity, support)
        verdict = classification_verdict(scored[bundle.arm, 'Best'], scored.get((PRODUCT, 'Best')))
        if decision != verdict or manifest['classification'] != verdict:
            raise ValueError('archived classification differs from the frozen Protocol A rule')
    return {'status': 'PASS', 'sha256': sha256_file(archive), 'identity_sha256': manifest['identity_sha256'],
            'updates': len(updates), 'classification': verdict}
