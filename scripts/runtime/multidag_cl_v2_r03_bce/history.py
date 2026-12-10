"""Authenticate the immutable R03 comparator against the frozen V1 A population."""

from dataclasses import dataclass
import json
import tarfile

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_r03_analysis import ENDPOINTS, METRICS, REFERENCE, verify
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members, prediction
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError
from scripts.runtime.multidag_cl_v2_r03.spec import ARM, EPOCHS, SCHEMA, TASK, UPDATES, load_recipe

from .spec import R03_BATCH, R03_HEAD, R03_SHA256


@dataclass(frozen=True)
class HistoricalR03:
    receipt: dict
    endpoints: dict
    tables: dict


def read_r03(path, v1, structure=None):
    if not path.is_file():
        raise FileNotFoundError(f'approved R03 analysis archive is unavailable: {path}')
    if sha256_file(path) != R03_SHA256:
        raise ReferenceError('R03 archive differs from the approved SHA256')
    checked = verify(path)
    if checked['sha256'] != R03_SHA256 or checked['updates'] != UPDATES or checked['classification']['status'] != 'REVIEW':
        raise ReferenceError('R03 archive failed the approved classifier and budget contract')
    with tarfile.open(path, 'r:gz') as archive:
        def read(name):
            return archive.extractfile(name).read()

        identity, preflight, archived_structure, checkpoints = (
            json.loads(read(f'{name}.json')) for name in ('identity', 'preflight', 'structure', 'checkpoint_identity'))
        for evidence in (identity, preflight, archived_structure):
            validate_hold(evidence)
        source_keys = (*HOLD, 'schema', 'task', 'git_head', 'files_sha256', 'recipe', 'mode', 'date', 'batch_id')
        source_sha = json_identity({key: identity[key] for key in source_keys})
        if (identity['git_head'] != R03_HEAD or identity['batch_id'] != R03_BATCH or identity['mode'] != 'formal'
                or identity['task'] != TASK or identity['schema'] != f'{SCHEMA}_source_v1' or identity['recipe'] != load_recipe()
                or identity['projection'] != v1.paired['projection'] or identity['data_identity'] != v1.paired['data_identity']
                or checkpoints['initialization'] != v1.paired['p']['initialization']
                or checkpoints['best_epoch'] != 11 or checkpoints['endpoint_epoch'] != EPOCHS
                or preflight['source_sha256'] != source_sha or archived_structure['source_sha256'] != source_sha
                or preflight['rng_chain_sha256'] != json_identity(v1.paired['rng_chain'])
                or preflight['sampler_sha256'] != json_identity(v1.paired['tape'])
                or archived_structure['targets'] != 144900 or archived_structure['support'] != 138900
                or structure is not None and any(archived_structure[key] != structure[key] for key in (
                    'batches', 'epochs', 'population', 'projection_sha256', 'labeled_dev_sha256', 'sampler_sha256'))):
            raise ReferenceError('R03 scientific identity differs from the approved R03/V1 pairing')
        scores = csv_rows(read('tables/overall_metrics.csv'))
        predictions = csv_rows(read('tables/predictions.csv'))
        endpoints = {}
        for score in scores:
            arm, endpoint = score['arm'], score['endpoint']
            rows = [prediction(row) for row in predictions if (row['arm'], row['endpoint']) == (arm, endpoint)]
            report = _endpoint(rows, v1.paired['dev'], float(score['loss']))[0]
            endpoints[arm, endpoint] = {**report, 'epoch': int(score['epoch']), 'predictions': rows}
        for endpoint in ENDPOINTS:
            baseline = v1.paired['references'][PRODUCT][endpoint]
            archived = endpoints[PRODUCT, endpoint]
            if (archived['predictions'] != baseline['predictions'] or archived['metrics'] != baseline['metrics']
                    or archived['epoch'] != baseline['epoch']):
                raise ReferenceError(f'R03 archive and certified V1 {endpoint} predictions differ')
        best = endpoints[ARM, 'Best']['metrics']
        if best['accuracy'] != 698 / 980 or round(100 * best['weighted_f1'], 6) != 70.848135:
            raise ReferenceError('R03 Best differs from the approved performance')
        tables = {name: csv_rows(read(f'tables/{name}.csv')) for name in ('trajectory', 'training_objective', 'optimizer_steps')}
    if sha256_file(path) != R03_SHA256:
        raise ReferenceError('R03 archive changed during certification')
    receipt = {'status': 'CERTIFIED', 'archive_sha256': R03_SHA256, 'git_head': R03_HEAD, 'batch_id': R03_BATCH,
               'analysis_identity_sha256': checked['identity_sha256'], 'best_epoch': 11, 'end_epoch': EPOCHS,
               'best_metrics': {key: best[key] for key in METRICS}, 'checkpoints': checkpoints['hashes']}
    return HistoricalR03(receipt, {key: value for key, value in endpoints.items() if key[0] in (ARM, REFERENCE)}, tables)


def read_v1_training(path, reference):
    """Keep V1's certified seed100 columns and exact recorded update rows."""
    digest = reference.receipt['assets']['paired']['sha256']
    if sha256_file(path) != digest:
        raise ReferenceError('V1 paired archive changed before collecting training tables')
    with tarfile.open(path, 'r:gz') as archive:
        index = members(archive)
        tables = {name: [row for row in csv_rows(archive.extractfile(index[f'tables/{name}.csv']).read())
                         if row['seed'] == '100' and row['arm'] == PRODUCT]
                  for name in ('trajectory', 'training_objective', 'optimizer_steps')}
    if sha256_file(path) != digest:
        raise ReferenceError('V1 paired archive changed while collecting training tables')
    return tables
