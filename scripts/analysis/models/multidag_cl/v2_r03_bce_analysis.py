"""Three-arm Protocol A comparison and fixed-intersection protection analysis."""

from collections import defaultdict
from hashlib import sha256
from math import isclose, isfinite

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.original_dev_analysis import bootstrap_draws
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_SEED
from scripts.analysis.models.multidag_cl.v2_r03_analysis import (
    ENDPOINTS, METRICS, REFERENCE as R03_REFERENCE, R03Bundle, collect_endpoint, paired_tables,
    summarize_steps, trajectory,
)
from scripts.runtime.multidag_cl_v2_r03.spec import ARM as R03, EPOCHS, UPDATES
from scripts.runtime.multidag_cl_v2_r03_bce.runtime import check_update
from scripts.runtime.multidag_cl_v2_r03_bce.spec import ARM, R03_BATCH, R03_HEAD, R03_SHA256, SCHEMA, TASK

REFERENCE = 'V2-R03-BCE_REMOVE_SAME_STRICT_PAST'
LOSS_KEYS = ('hard_ce', 'text_ce', 'extra_ce', 'reference_ce', 'objective')
GROUPS = ('SHIFT', 'STABLE', 'NO_HISTORY')
CURVE_TABLES = ('trajectory', 'training_objective', 'optimizer_steps')


def summarize(steps, enabled):
    record = summarize_steps(steps, False, loss_keys=LOSS_KEYS)
    if enabled:
        stats = [step['reference_support'] for step in steps]
        record.update({key: sum(item[key] for item in stats) for key in ('support', 'reference_correct', 'reference_ce_sum')})
        record['reference_ce'] = sum(step['reference_ce'] * step['valid_targets'] for step in steps) / record['targets']
    return record


def protection(tables, expected, endpoint, r03_base, bce_base, r03_full, bce_full):
    sources = (r03_base, bce_base, r03_full, bce_full)
    if any([(r['utterance_id'], r['dialogue_id'], r['true_label_id']) for r in rows] != list(expected) for rows in sources):
        raise ValueError('protection analysis requires the same ordered Dev population')
    gold = np.asarray([label for _, _, label in expected])
    a, b, c, d = (np.asarray([r['predicted_label_id'] for r in rows]) == gold for rows in sources)
    stable_population = a & b
    groups = np.asarray([r['shift_group'] for r in r03_full])
    inverse, weights, draws = bootstrap_draws(expected)
    draw_sha = sha256(draws.astype('<i8').tobytes()).hexdigest()
    for group, mask in {'ALL': np.ones(len(gold), dtype=bool), 'HAS_HISTORY': groups != 'NO_HISTORY',
                        **{g: groups == g for g in GROUPS}, **{f'class_{i}': gold == i for i in range(6)}}.items():
        fixed = stable_population & mask
        support, universe = int(fixed.sum()), int(mask.sum())
        r03_kept, bce_kept = int((fixed & c).sum()), int((fixed & d).sum())
        kept_gain, kept_loss = int((fixed & ~c & d).sum()), int((fixed & c & ~d).sum())
        sampled_support = weights @ np.bincount(inverse[fixed], minlength=weights.shape[1])
        sampled_delta = weights @ np.bincount(inverse[fixed], weights=(d.astype(int) - c.astype(int))[fixed],
                                              minlength=weights.shape[1])
        nonempty = sampled_support > 0
        interval = (np.quantile(100 * sampled_delta[nonempty] / sampled_support[nonempty], (.025, .975)).tolist()
                    if nonempty.any() else [None, None])
        tables['fixed_reference_protection'].append({
            'endpoint': endpoint, 'group': group, 'population': universe,
            'r03_reference_correct': int((mask & a).sum()), 'bce_reference_correct': int((mask & b).sum()),
            'intersection': support, 'coverage': support / universe if universe else None,
            'r03_protected': r03_kept, 'bce_protected': bce_kept, 'r03_damaged': support - r03_kept,
            'bce_damaged': support - bce_kept, 'bce_gained_protection': kept_gain, 'bce_lost_protection': kept_loss,
            'r03_protection_rate': r03_kept / support if support else None, 'bce_protection_rate': bce_kept / support if support else None,
            'bce_minus_r03_pp': 100 * (bce_kept - r03_kept) / support if support else None,
            'paired_low_pp': interval[0], 'paired_high_pp': interval[1],
            'bootstrap_draws': len(draws), 'nonempty_draws': int(nonempty.sum()), 'bootstrap_seed': BOOTSTRAP_SEED,
            'draw_sha256': draw_sha,
        })
    tables['protection_population'].extend({
        'endpoint': endpoint, 'utterance_id': uid, 'dialogue_id': did, 'shift_group': groups[i],
        'r03_reference_correct': bool(a[i]), 'bce_reference_correct': bool(b[i]), 'in_intersection': bool(stable_population[i]),
        'r03_full_correct': bool(c[i]), 'bce_full_correct': bool(d[i]),
    } for i, (uid, did, _) in enumerate(expected))


def extra_comparisons(tables, expected, endpoint, items):
    if R03 not in items:
        return
    for name, before, after in (
        ('V1_FULL_TO_R03_FULL', PRODUCT, R03),
        ('R03_FULL_TO_BCE_FULL', R03, ARM),
        ('R03_REFERENCE_TO_FULL', R03_REFERENCE, R03),
        ('R03_REFERENCE_TO_BCE_REFERENCE', R03_REFERENCE, REFERENCE),
    ):
        paired_tables(tables, expected, endpoint, name, items[before], items[after])
    protection(tables, expected, endpoint, *(items[arm] for arm in (R03_REFERENCE, REFERENCE, R03, ARM)))


def typed_prediction(row):
    return {**row, **{key: int(row[key]) for key in ('true_label_id', 'predicted_label_id')},
            **{key: float(row[key]) for key in ('confidence', 'nll', 'brier')},
            'previous_same_error': {'True': True, 'False': False, '': None}[row['previous_same_error']]}


def same_rows(archived, generated):
    return len(archived) == len(generated) and all(
        all((actual[key] == ('' if value is None else str(value))) if not isinstance(value, float)
            else isclose(float(actual[key]), value, rel_tol=1e-10, abs_tol=1e-12)
            for key, value in row.items())
        for actual, row in zip(archived, generated))


class Bundle(R03Bundle):
    arm, reference, schema, task = ARM, REFERENCE, SCHEMA, TASK
    loss_keys, margin_bins = LOSS_KEYS, None
    reference_comparison, v1_comparison = 'BCE_REFERENCE_TO_FULL', 'V1_FULL_TO_BCE_FULL'
    extra_formal_arms = (R03, R03_REFERENCE)
    mechanism_description = 'Paired transitions and the preceding same-speaker predictions describe mechanism evidence. '
    report_note = (
        '\nThe training objective contains the 0.10 Base-view Cross-Entropy term. '
        'Same-history Hinge is absent from BCE optimization and logging. The historical R03 Hinge columns describe R03 training. '
        'The common-reference protection tables use one fixed population per matched endpoint and group. '
        'A within-model FULL minus reference gain also depends on reference quality. '
        'V1 reference predictions are unavailable in this bundle and would require separately approved inference. '
        'The classification verdict applies the original V1 thresholds. It does not promote a new V2 version.\n'
    )

    def __init__(self, r03=None, v1_tables=None):
        self.r03, self.v1_tables = r03, v1_tables

    @staticmethod
    def trajectory(*args, **kwargs):
        return trajectory(*args, **kwargs, validate_update=check_update, summarize=summarize)

    def render(self, directory, tables):
        if self.r03 is None:
            return super().render(directory, tables)
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt

        figures = directory / 'figures'
        figures.mkdir()
        for key in (*METRICS, 'objective'):
            update_loss = key == 'objective'
            source = tables['comparison_training_objective' if update_loss else 'comparison_trajectory']
            populations = ('Updates',) if update_loss else ('Fit', 'Dev')
            fig, axes = plt.subplots(1, len(populations), figsize=(8 if update_loss else 10, 4.5), squeeze=False)
            for ax, population in zip(axes[0], populations):
                for arm, label in ((PRODUCT, 'V1'), (R03, R03), (ARM, ARM)):
                    series = [row for row in source if row['arm'] == arm and (update_loss or row['population'] == population)]
                    ax.plot([int(row['epoch']) for row in series], [float(row[key]) for row in series], label=label)
                ax.set(title=population, xlabel='Epoch', ylabel={'loss': 'Hard CE', 'objective': 'Training objective'}.get(key, key))
                ax.legend(frameon=False)
            fig.tight_layout()
            for suffix in ('png', 'svg'):
                fig.savefig(figures / f'{key}.{suffix}', dpi=160)
            plt.close(fig)

    def add_tables(self, tables, expected, turns, reference):
        for name in CURVE_TABLES:
            sources = ((PRODUCT, self.v1_tables[name]), (R03, self.r03.tables[name])) if reference else ()
            tables[f'comparison_{name}'].extend({**row, 'arm': arm} for arm, records in (*sources, (ARM, tables[name]))
                                                 for row in records)
        if not reference:
            return
        for endpoint in ENDPOINTS:
            for arm in self.extra_formal_arms:
                historic = self.r03.endpoints[arm, endpoint]
                collect_endpoint(tables, arm, endpoint, historic, expected, turns, historic['epoch'])
            items = {arm: [r for r in tables['predictions'] if (r['arm'], r['endpoint']) == (arm, endpoint)]
                     for arm in (PRODUCT, ARM, REFERENCE, *self.extra_formal_arms)}
            extra_comparisons(tables, expected, endpoint, items)

    def verify_tables(self, rows, proof, identity, support):
        if identity['task'] != self.task or identity['recipe']['arm'] != self.arm:
            raise ValueError('BCE source and recipe identity differ')
        formal, enabled = identity['mode'] == 'formal', identity['recipe']['enabled']
        arms = (PRODUCT, R03, ARM) if formal else (ARM,)
        curves, objective, steps = (rows(f'comparison_{name}') for name in CURVE_TABLES)
        scores = {(r['arm'], r['endpoint']): r for r in rows('overall_metrics')}
        if any({row['arm'] for row in table} != set(arms) for table in (curves, objective, steps)):
            raise ValueError('incorrect comparison training arm inventory')
        for arm in arms:
            epochs = EPOCHS if formal else int(scores[arm, 'E30']['epoch'])
            parts = {pop: [r for r in curves if r['arm'] == arm and r['population'] == pop] for pop in ('Fit', 'Dev')}
            if (any([int(r['epoch']) for r in part] != list(range(1, epochs + 1)) for part in parts.values())
                    or any(not isfinite(float(r[key])) for part in parts.values() for r in part for key in METRICS)
                    or [int(r['epoch']) for r in objective if r['arm'] == arm] != list(range(1, epochs + 1))
                    or any(not isfinite(float(r['objective'])) for r in objective if r['arm'] == arm)
                    or [int(r['step']) for r in steps if r['arm'] == arm] != list(
                        range(1, (UPDATES if formal else len(rows('optimizer_steps'))) + 1))):
                raise ValueError('incomplete comparison training curves or update evidence')
            dev = parts['Dev']
            best = min(dev, key=lambda r: (-float(r['weighted_f1']), float(r['loss']), int(r['epoch'])))
            for endpoint, chosen in zip(ENDPOINTS, (best, dev[-1])):
                score = scores[arm, endpoint]
                if any(float(score[key]) != float(chosen[key]) for key in ('epoch', *METRICS)):
                    raise ValueError('comparison curve does not reproduce its frozen Dev endpoint')
        if formal:
            receipt = support['r03_comparator']
            if ((receipt['git_head'], receipt['batch_id'], receipt['archive_sha256'], receipt['best_epoch'], receipt['end_epoch'])
                    != (R03_HEAD, R03_BATCH, R03_SHA256, 11, EPOCHS)
                    or any(float(scores[R03, 'Best'][key]) != receipt['best_metrics'][key] for key in METRICS)):
                raise ValueError('missing frozen R03 provenance or Best metrics')
        class_pairs = rows('class_pairs')
        if len(class_pairs) != 15 * len(proof) or any(
                len({(r['class_c'], r['class_d']) for r in class_pairs if (r['arm'], r['endpoint']) == key}) != 15 for key in proof):
            raise ValueError('missing 15-class-pair grid for an analyzed view')
        if not enabled:
            return
        tables = defaultdict(list)
        endpoint_items = {}
        for endpoint in ENDPOINTS:
            items = {arm: [typed_prediction(row) for row in found] for (arm, ep), found in proof.items() if ep == endpoint}
            expected = [(row['utterance_id'], row['dialogue_id'], row['true_label_id']) for row in items[ARM]]
            endpoint_items[endpoint] = expected, items
            paired_tables(tables, expected, endpoint, self.reference_comparison, items[REFERENCE], items[ARM])
            if formal:
                paired_tables(tables, expected, endpoint, self.v1_comparison, items[PRODUCT], items[ARM])
        if formal:
            for endpoint, (expected, items) in endpoint_items.items():
                extra_comparisons(tables, expected, endpoint, items)
        for name, records in tables.items():
            if not same_rows(rows(name), records):
                raise ValueError(f'archived {name} does not reproduce from the paired predictions')
