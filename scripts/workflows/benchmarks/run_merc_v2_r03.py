"""V2-R03 synthetic lifecycle and gated Protocol A Train/Dev entry point."""

import argparse
from importlib.metadata import version
import re
import subprocess
import sys
from pathlib import Path

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_r03_analysis import export, verify
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import read_completed
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as V1_CONFIG, PARAMETERS
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import load_inputs
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_frozen, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError, load_reference
from scripts.runtime.multidag_cl_v2_r01_r.runtime import _v1_initialization
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from scripts.runtime.multidag_cl_v2_r02_cs.probe import deployment_probe
from scripts.runtime.multidag_cl_v2_r03.preflight import qualification, static_support, structure
from scripts.runtime.multidag_cl_v2_r03.runtime import Runtime
from scripts.runtime.multidag_cl_v2_r03.spec import ARM, CONFIG, EPOCHS, GROUP, ROOT, SCHEMA, SYNTHETIC_ROOT, TASK, UPDATES, load_recipe
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock, canonical
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import population
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from utils.output_paths import resolve_experiment_date, resolve_output_paths

GUARD = ROOT / 'scripts/dev/check_workstream.py'


def git(*args):
    return subprocess.check_output(['git', '--no-optional-locks', *args], cwd=ROOT, text=True).strip()


def source_identity(args, recipe, *, formal, batch_type=None):
    batch_type = batch_type or Batch
    head = git('rev-parse', 'HEAD')
    if formal:
        if not recipe['enabled'] or args.approved_head != head:
            raise ValueError('formal execution needs the enabled recipe and the approved full HEAD')
        subprocess.run([sys.executable, '-B', str(GUARD), 'multidag'], cwd=ROOT, stdout=sys.stderr, check=True)
    files = source_hashes(ROOT, (Path(__file__).resolve(), args.config.resolve(), GUARD, V1_CONFIG,
                                ROOT / F0_CONFIG, ROOT / CONFIG_DIR / 'fold_identities.json', *batch_type.extra_source_files))
    if formal:
        paths = sorted(files)
        if set(git('ls-files', '--', *paths).splitlines()) != set(paths) or git('diff', '--name-only', 'HEAD', '--', *paths):
            raise ValueError('formal source closure must match the approved tracked HEAD')
    return {**HOLD, 'schema': f'{batch_type.schema}_source_v1', 'task': batch_type.task, 'git_head': head, 'files_sha256': files,
            'recipe': recipe, 'mode': 'formal' if formal else 'synthetic', 'date': args.experiment_date,
            'batch_id': args.batch_id}


def history(args):
    receipt, reference = load_reference(args.paired_archive, args.original_archive)
    if reference is None:
        raise FileNotFoundError(canonical(receipt))
    metrics = receipt['best_metrics']
    if metrics['accuracy'] != .7091836734693877 or metrics['weighted_f1'] != .7059162689688828:
        raise ReferenceError('certified V1 Best metrics differ from the approved Protocol A values')
    return reference


class Batch:
    task, arm, schema, group = TASK, ARM, SCHEMA, GROUP
    config, synthetic_root, run_prefix = CONFIG, SYNTHETIC_ROOT, 'v2_r03_s100'
    load_recipe = staticmethod(load_recipe)
    extra_source_files = ()

    @staticmethod
    def add_history_arguments(parser):
        pass

    @staticmethod
    def history_status(args):
        return load_reference(args.paired_archive, args.original_archive)[0]

    @staticmethod
    def qualify(*args, **kwargs):
        return qualification(*args, **kwargs)

    @staticmethod
    def verify_archive(archive):
        return verify(archive)

    def export_archive(self, *args, **kwargs):
        return export(*args, **kwargs)

    def structure_record(self, reference):
        return structure(self.args.projection_dir, reference)

    def __init__(self, args, paths, identity):
        self.args, self.paths, self.identity = args, paths, identity
        self.manifest = paths.manifest_root
        self.run, self.analysis = paths.run_root, paths.analysis_root
        self.archive = self.analysis.with_name(self.analysis.name + '.tar.gz')
        self.state_file = self.manifest / 'state.json'
        self.source_sha = json_identity(identity)

    def commit(self, phase, **fields):
        self.state.update(phase=phase, **fields)
        self.state.pop('failure', None)
        write_json_atomic(self.state_file, self.state)

    def read_receipt(self, name, expected):
        path = self.manifest / f'{name}.json'
        if not expected or sha256_file(path) != expected:
            raise ValueError(f'registered {name} SHA differs')
        receipt = read_json(path)
        validate_hold(receipt)
        if (receipt['source_sha256'] != self.source_sha or receipt['status'] != 'PASS'
                or receipt['optimizer_updates'] != 0 or receipt['real_inferences'] != 0):
            raise ValueError(f'{name} preflight receipt does not bind this batch')
        return receipt

    def write_receipt(self, name, payload):
        path = self.manifest / f'{name}.json'
        if path.exists() or path.is_symlink():
            raise ValueError(f'{name} receipt already exists')
        write_json_atomic(path, {**HOLD, 'source_sha256': self.source_sha, 'status': 'PASS',
                                'optimizer_updates': 0, 'real_inferences': 0, **payload})
        return sha256_file(path)

    def real_structure(self):
        reference = history(self.args)
        payload = self.structure_record(reference)
        digest = self.write_receipt('structure', payload)
        self.commit('structure_passed', structure_sha256=digest)
        return {'status': 'PASS', 'structure_sha256': digest, 'support': payload['support'],
                'targets': payload['targets'], 'zero_support_batches': payload['zero_support_batches']}

    def formal_structure(self):
        reference = history(self.args)
        receipt = self.read_receipt('structure', self.state['structure_sha256'])
        current = self.structure_record(reference)
        if any(current[key] != receipt[key] for key in current):
            raise ValueError('current history, projection or Train support differs from static preflight')
        return reference, receipt

    def gpu_preflight(self):
        if self.args.structure_sha != self.state.get('structure_sha256'):
            raise ValueError('approved static structure SHA differs')
        reference, receipt = self.formal_structure()
        environment = formal_environment(reference.original)
        device = torch.device('cuda:0')
        initialization = _v1_initialization(training_rng_identity(device))
        if json_identity(initialization) != json_identity(reference.paired['p']['initialization']):
            raise ValueError('initialization and first-update RNG differ from V1')
        probes = self.qualify(device, max_length=receipt['max_train_length'], resources=True, output_path=self.manifest,
                              first_update=(receipt['batches'][0], reference.paired['rng_chain'][0]))
        if json_identity(training_rng_identity(device)) != json_identity(initialization['first_update_rng']):
            raise ValueError('GPU probes advanced the frozen shared RNG')
        digest = self.write_receipt('preflight', {'mode': 'formal', 'structure_sha256': self.state['structure_sha256'],
            'environment': environment, 'history': reference.receipt, 'initialization': initialization, 'probes': probes,
            'sampler_sha256': receipt['sampler_sha256'], 'rng_chain_sha256': json_identity(reference.paired['rng_chain'])})
        self.commit('preflight_passed', preflight_sha256=digest, epochs=EPOCHS)
        return {'status': 'PASS', 'preflight_sha256': digest, 'receipt': str(self.manifest / 'preflight.json')}

    def runtime(self, datasets, run_identity, reference=None, support=None):
        experiment = {**HOLD, 'task': self.task, 'arm': self.arm, 'seed': 100, 'batch_id': self.identity['batch_id'],
                      'experiment_date': self.identity['date'], 'mode': self.identity['mode'],
                      'prepared_sha256': json_identity(run_identity)}
        return self.make_runtime(datasets, experiment=experiment, data_identity=run_identity['data_identity'],
                                 git_head=self.identity['git_head'], synthetic=self.args.synthetic,
                                 enabled=self.identity['recipe']['enabled'], reference=reference, support=support)

    @staticmethod
    def make_runtime(*args, **kwargs):
        return Runtime(*args, **kwargs)

    def prepare_synthetic(self, epochs, *, fresh):
        torch.set_num_threads(1)
        datasets = {split: SyntheticDialogues(split) for split in ('train', 'dev')}
        entries = population(datasets)
        identity = {**self.identity, 'data_identity': {'kind': 'synthetic_train_dev_only', 'population_sha256': json_identity(entries)},
                    'environment': {'python': sys.version, 'torch': str(torch.__version__), 'threads': torch.get_num_threads(),
                                    'matplotlib': version('matplotlib')}}
        runtime = self.runtime(datasets, identity)
        tape = runtime.audit_sampler(epochs=epochs)
        dialogues = {row['dialogue_id']: list(zip(row['utterance_ids'], row['speaker_ids_int'].tolist(), row['labels'].tolist()))
                     for row in datasets['train']}
        support = static_support(dialogues, tape['train'], formal=False)
        runtime.support = support['batches'] if runtime.enabled else None
        if fresh:
            probes = (self.qualify(torch.device('cpu')) if runtime.enabled else
                      {'deployment': deployment_probe(runtime.model), 'optimizer_updates': 0, 'real_inferences': 0})
            digest = self.write_receipt('preflight', {'mode': 'synthetic', 'initialization': runtime.initialization,
                'sampler_sha256': json_identity(tape), 'static_support_sha256': json_identity(support), 'probes': probes})
            self.commit('preflight_passed', preflight_sha256=digest, epochs=epochs)
        receipt = self.read_receipt('preflight', self.state['preflight_sha256'])
        if (receipt['mode'] != 'synthetic' or receipt['sampler_sha256'] != json_identity(tape)
                or receipt['static_support_sha256'] != json_identity(support) or receipt['initialization'] != runtime.initialization):
            raise ValueError('synthetic sampler, support or initialization changed')
        return runtime, entries, identity, tape, support, receipt, None

    def prepare_formal(self):
        if self.args.preflight_sha != self.state.get('preflight_sha256'):
            raise ValueError('approved GPU preflight SHA differs')
        receipt = self.read_receipt('preflight', self.state['preflight_sha256'])
        reference, support = self.formal_structure()
        if (receipt['mode'] != 'formal' or receipt['structure_sha256'] != self.state['structure_sha256']
                or receipt['history'] != reference.receipt or receipt['sampler_sha256'] != support['sampler_sha256']
                or receipt['rng_chain_sha256'] != json_identity(reference.paired['rng_chain'])):
            raise ValueError('GPU preflight does not bind the certified Protocol A inputs')
        environment = formal_environment(reference.original)
        if json_identity(environment) != json_identity(receipt['environment']):
            raise ValueError('formal environment differs from preflight')
        frozen, _ = read_frozen(ROOT)
        historical = {'data_identity': reference.original['data_identity'], 'batch_pairing': reference.paired['pairing']}
        datasets, entries, projection, summary = load_inputs(self.args.projection_dir, frozen, historical, reference.original['f0_bridge'])
        if (list(entries['dev']) != reference.paired['dev'] or projection != reference.paired['projection']
                or len(entries['train']) != 4830 or len(entries['dev']) != 980):
            raise ValueError('loaded Train/Dev population differs from V1')
        identity = {**self.identity, 'data_identity': reference.original['data_identity'], 'environment': environment,
                    'projection': projection, 'population': summary, 'history': reference.receipt,
                    'preflight_sha256': self.state['preflight_sha256'], 'matplotlib': version('matplotlib')}
        runtime = self.runtime(datasets, identity, reference, support['batches'])
        tape = runtime.audit_sampler()
        if tape != reference.paired['tape'] or json_identity(runtime.initialization) != json_identity(receipt['initialization']):
            raise ValueError('actual sampler or initialization differs from the approved GPU preflight')
        return runtime, entries, identity, tape, support, receipt, reference

    def execute(self):
        action, fresh = self.args.action, self.args.action == 'smoke'
        if action in ('smoke', 'real-structure-preflight'):
            if any(path.exists() or path.is_symlink() for path in (self.run, self.analysis, self.archive)):
                raise ValueError('batch ID already owns a run or analysis path')
            self.manifest.mkdir(parents=True, exist_ok=False)
        if not self.manifest.is_dir() or self.manifest.is_symlink():
            raise FileNotFoundError('batch has no registered manifest')
        with batch_lock(self.manifest / '.lock'):
            self.in_training = False
            if action in ('smoke', 'real-structure-preflight'):
                self.state = {**HOLD, 'schema': f'{self.schema}_batch_v1', 'task': self.task, 'source_sha256': self.source_sha,
                              'git_head': self.identity['git_head'], 'mode': self.identity['mode'], 'date': self.identity['date'],
                              'batch_id': self.identity['batch_id']}
                self.commit('synthetic_preflight' if fresh else 'structure_running')
            else:
                self.state = read_json(self.state_file)
                validate_hold(self.state)
                if self.state['source_sha256'] != self.source_sha:
                    raise ValueError('registered batch HEAD, source, config or mode differs')
                if self.state.get('classification', {}).get('status') == 'INVALID':
                    raise ValueError('an invalid formal batch requires scientific review')
            allowed = {'gpu-preflight': {'structure_passed'}, 'run': {'preflight_passed'},
                       'resume-training': {'training', 'training_paused'}, 'resume-analysis': {'training', 'analysis'},
                       'collect': {'complete'}}
            if action in allowed and self.state['phase'] not in allowed[action]:
                raise ValueError(f"{action} incompatible with {self.state['phase']}")
            try:
                if action == 'real-structure-preflight':
                    return self.real_structure()
                if action == 'gpu-preflight':
                    return self.gpu_preflight()
                if action == 'collect':
                    checked = self.verify_archive(self.archive)
                    if checked != self.state['archive']:
                        raise ValueError('archive differs from the committed batch')
                    return {'archive_path': str(self.archive), **checked}
                return self.train_and_export(fresh)
            except (Exception, KeyboardInterrupt) as error:
                self.state['failure'] = {'status': error_status(error), 'detail': str(error)}
                if self.in_training and not self.args.synthetic and isinstance(error, ValueError):
                    self.state['classification'] = {'status': 'INVALID'}
                write_json_atomic(self.state_file, self.state)
                raise

    def train_and_export(self, fresh):
        action = self.args.action
        completed = (self.run / 'result.json').is_file()
        if action.startswith('resume-') and completed != (action == 'resume-analysis'):
            raise ValueError('resume-analysis requires a committed result; resume-training requires an unfinished run')
        if action == 'run' and self.run.exists():
            raise ValueError('run already exists')
        epochs = self.args.epochs if fresh else self.state['epochs']
        data = self.prepare_synthetic(epochs, fresh=fresh) if self.args.synthetic else self.prepare_formal()
        runtime, entries, identity, tape, support, receipt, reference = data
        if action != 'resume-analysis':
            self.commit('training')
            self.in_training = True
            stop = self.args.stop_after if fresh else None
            train_arm(runtime, self.run, epochs=epochs, resume=action == 'resume-training' and self.run.exists(), stop_after=stop)
            self.in_training = False
            if stop is not None:
                self.commit('training_paused')
                return {'status': 'TRAINING_PAUSED', 'committed_epoch': stop}
        self.commit('analysis')
        result = read_completed(runtime, self.run, epochs=epochs)
        checked = self.export_archive(self.analysis, self.archive, result, dev=runtime.dataset('dev'), expected=entries['dev'],
                                      identity=identity, preflight=receipt, tape=tape, support=support, reference=reference,
                                      deployment=lambda: deployment_probe(runtime.model))
        self.commit('complete', archive=checked, classification=checked['classification'])
        return {'archive_path': str(self.archive), **checked}


def sha(value):
    if not re.fullmatch('[a-f0-9]{64}', value):
        raise argparse.ArgumentTypeError('expected a full lower-case SHA256')
    return value


def parse(argv=None, *, batch_type=Batch, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    subs = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'history-check', 'real-structure-preflight', 'gpu-preflight', 'smoke', 'run',
                 'resume-training', 'resume-analysis', 'status', 'collect', 'verify'):
        cmd = subs.add_parser(name)
        if name == 'verify':
            cmd.add_argument('archive', type=Path)
            continue
        cmd.add_argument('--config', type=Path, default=batch_type.config)
        if name == 'plan':
            continue
        if name in ('history-check', 'real-structure-preflight', 'gpu-preflight', 'run', 'resume-training', 'resume-analysis'):
            cmd.add_argument('--original-archive', type=Path, default=ROOT / HISTORY_ORIGINAL)
            cmd.add_argument('--paired-archive', type=Path, default=ROOT / HISTORY_PAIRED)
            cmd.add_argument('--projection-dir', type=Path, default=ROOT / PROJECTION)
            batch_type.add_history_arguments(cmd)
        if name == 'history-check':
            continue
        cmd.add_argument('--experiment-date', required=True)
        cmd.add_argument('--batch-id', required=True)
        cmd.set_defaults(synthetic=name == 'smoke')
        if name in ('resume-training', 'resume-analysis', 'status', 'collect'):
            cmd.add_argument('--synthetic', action='store_true')
        if name in ('smoke', 'resume-training', 'resume-analysis', 'status', 'collect'):
            cmd.add_argument('--synthetic-root', type=Path, default=batch_type.synthetic_root)
        if name in ('real-structure-preflight', 'gpu-preflight', 'run', 'resume-training', 'resume-analysis', 'collect'):
            cmd.add_argument('--approved-head')
        if name in ('real-structure-preflight', 'gpu-preflight'):
            cmd.add_argument('--approve-real-preflight', action='store_true', required=True)
        if name == 'gpu-preflight':
            cmd.add_argument('--structure-sha', type=sha, required=True)
        if name in ('run', 'resume-training', 'resume-analysis'):
            cmd.add_argument('--preflight-sha', type=sha)
        if name in ('run', 'resume-training'):
            cmd.add_argument('--formal-train-dev', action='store_true')
        if name == 'smoke':
            cmd.add_argument('--epochs', type=int, choices=range(1, 4), default=2)
            cmd.add_argument('--stop-after', type=int)
    args = parser.parse_args(argv)
    if args.action in ('real-structure-preflight', 'gpu-preflight', 'run', 'resume-training', 'resume-analysis', 'collect') and not args.synthetic:
        if not args.approved_head or not re.fullmatch('[0-9a-f]{40}', args.approved_head):
            parser.error('formal commands require --approved-head with the full Git SHA')
        if args.action in ('run', 'resume-training', 'resume-analysis') and not args.preflight_sha:
            parser.error('formal execution requires --preflight-sha')
        if args.action in ('run', 'resume-training') and not args.formal_train_dev:
            parser.error('formal training requires explicit --formal-train-dev approval')
    if args.action == 'smoke' and args.stop_after is not None and not 1 <= args.stop_after < args.epochs:
        parser.error('--stop-after must be an epoch before the smoke endpoint')
    return args


def error_status(error):
    if isinstance(error, FileNotFoundError):
        return 'ASSET_UNAVAILABLE'
    if isinstance(error, ReferenceError):
        return error.status
    if isinstance(error, KeyboardInterrupt):
        return 'INTERRUPTED'
    return 'ENGINEERING_ERROR'


def main(argv=None, *, batch_type=Batch, description=__doc__):
    args = parse(argv, batch_type=batch_type, description=description)
    try:
        if args.action == 'verify':
            result = batch_type.verify_archive(args.archive)
        else:
            recipe = batch_type.load_recipe(args.config)
            if args.action == 'plan':
                result = {**HOLD, 'status': 'PLANNED_ONLY', 'recipe': recipe, 'formal_updates': UPDATES,
                          'train_deploy_parameters': PARAMETERS[PRODUCT], 'new_train_deploy_parameters': [0, 0],
                          'new_deployment_macs': 0, 'formal_training': 'REQUIRES_SEPARATE_APPROVAL'}
            elif args.action == 'history-check':
                result = batch_type.history_status(args)
            else:
                args.experiment_date = resolve_experiment_date(args.experiment_date, config=recipe)
                paths = resolve_output_paths(output_base=args.synthetic_root if args.synthetic else ROOT / recipe['output']['root'],
                    experiment_date=args.experiment_date, experiment_group=batch_type.group + ('_synthetic' if args.synthetic else ''),
                    batch_id=args.batch_id, run_id=f'{batch_type.run_prefix}_{args.batch_id}')
                if args.action == 'status':
                    result = read_json(paths.manifest_root / 'state.json')
                    validate_hold(result)
                else:
                    identity = source_identity(args, recipe, formal=not args.synthetic, batch_type=batch_type)
                    result = batch_type(args, paths, identity).execute()
        print(canonical(result))
        return 3 if result.get('status') == 'ASSET_UNAVAILABLE' else 0
    except (Exception, KeyboardInterrupt) as error:
        status = error_status(error)
        print(canonical({'status': status, 'detail': str(error)}), file=sys.stderr)
        return {'ASSET_UNAVAILABLE': 3, 'IDENTITY_MISMATCH': 4, 'UNSUPPORTED_SCHEMA': 7, 'INTERRUPTED': 130}.get(status, 5)


if __name__ == '__main__':
    raise SystemExit(main())
