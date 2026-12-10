import csv
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import LABEL_VOCAB, MANIFEST_FIELDS, identity_sha
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.analysis.models.multidag_cl.v2_r03_analysis import verify
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import describe
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_r03 import preflight
from scripts.runtime.multidag_cl_v2_r03.spec import CONFIG, GROUP, ROOT, load_recipe
from scripts.workflows.benchmarks import run_merc_v2_r03 as cli
from utils.output_paths import resolve_output_paths


@pytest.fixture
def workspace_tmp():
    directory = ROOT / 'tmp/r2_implementation_003/test_cases' / uuid4().hex[:12]
    directory.mkdir(parents=True)
    return directory


def _scalar_rows(history):
    return [{**step, 'update_seconds': None} for epoch in history for step in epoch['steps']]


def _paths(root, name):
    return resolve_output_paths(output_base=root, experiment_date='20261210', experiment_group=GROUP + '_synthetic',
                                batch_id=name, run_id=f'v2_r03_s100_{name}')


def _args(action, root, name, *extra):
    return [action, '--experiment-date', '20261210', '--batch-id', name, '--synthetic-root', str(root), *extra]


def test_cli_training_and_analysis_recovery_with_archive_verification(workspace_tmp, monkeypatch):
    previous_threads = torch.get_num_threads()
    original = cli.export

    def fail_before_export(*args, **kwargs):
        raise OSError('simulated interruption before archive publication')

    try:
        assert cli.main(_args('smoke', workspace_tmp, 'continuous')) == 0
        assert cli.main(_args('smoke', workspace_tmp, 'resume', '--stop-after', '1')) == 0
        paths = _paths(workspace_tmp, 'resume')
        assert cli.main(_args('status', workspace_tmp, 'resume', '--synthetic')) == 0
        assert cli.main(_args('resume-analysis', workspace_tmp, 'resume', '--synthetic')) != 0
        monkeypatch.setattr(cli, 'export', fail_before_export)
        assert cli.main(_args('resume-training', workspace_tmp, 'resume', '--synthetic')) != 0
        state = json.loads((paths.manifest_root / 'state.json').read_bytes())
        assert state['phase'] == 'analysis' and 'interruption' in state['failure']['detail']
        assert cli.main(_args('resume-training', workspace_tmp, 'resume', '--synthetic')) != 0
        monkeypatch.setattr(cli, 'export', original)
        assert cli.main(_args('resume-analysis', workspace_tmp, 'resume', '--synthetic')) == 0
        assert cli.main(_args('collect', workspace_tmp, 'resume', '--synthetic')) == 0
        assert cli.main(_args('smoke', workspace_tmp, 'resume')) != 0  # batch collision
    finally:
        torch.set_num_threads(previous_threads)
    other = _paths(workspace_tmp, 'continuous')
    for filename in ('best_model.pt', 'last_model.pt'):
        a, b = [load_checkpoint(run / 'checkpoints' / filename, torch.device('cpu'))
                for run in (paths.run_root, other.run_root)]
        assert _state_identity(a['model_state_dict']) == _state_identity(b['model_state_dict'])
        torch.testing.assert_close(a['optimizer_state_dict'], b['optimizer_state_dict'], atol=0, rtol=0)
        assert a['selector'] == b['selector']
        assert _scalar_rows(a['history']) == _scalar_rows(b['history'])
        assert a['batch_pairing'] == b['batch_pairing']
    archive = paths.analysis_root.with_name(paths.analysis_root.name + '.tar.gz')
    assert verify(archive)['updates'] == 2
    assert cli.main(['verify', str(archive)]) == 0
    modified = workspace_tmp / 'tampered.tar.gz'
    with tarfile.open(archive, 'r:gz') as source, tarfile.open(modified, 'w:gz') as target:
        for member in source.getmembers():
            data = source.extractfile(member)
            if member.name == 'REPORT.md':
                data = None
                member.size = 0
            target.addfile(member, data)
    with pytest.raises(ValueError, match='SHA'):
        verify(modified)


def test_cli_refuses_unapproved_and_mutated_identity(workspace_tmp):
    missing = ['--experiment-date', '20261210', '--batch-id', 'never_runs']
    with pytest.raises(SystemExit) as no_approval:
        cli.parse(['real-structure-preflight', *missing])
    assert no_approval.value.code == 2
    with pytest.raises(SystemExit) as no_formal:
        cli.parse(['run', *missing, '--approved-head', '0' * 40, '--preflight-sha', '0' * 64])
    assert no_formal.value.code == 2
    assert cli.main(['gpu-preflight', *missing, '--approved-head', '0' * 40, '--structure-sha', '1' * 64,
                     '--approve-real-preflight']) != 0
    assert cli.main(['history-check', '--original-archive', str(workspace_tmp / 'absent1'),
                     '--paired-archive', str(workspace_tmp / 'absent2')]) == 3
    config = workspace_tmp / 'mutated.yaml'
    config.write_text(CONFIG.read_text(encoding='utf-8').replace('tau: 0.10', 'tau: 0.15'), encoding='utf-8')
    with pytest.raises(ValueError, match='frozen'):
        load_recipe(config)


def test_static_protocol_a_structure_checks_full_population_and_210_tape_without_deserialization(workspace_tmp, monkeypatch):
    folds, dialogues, manifest, dev = {}, {}, [], []
    for index in range(120):
        train = index < 100
        session = f'Ses{index // 25 + 1:02d}' if train else 'Ses04'
        did = f'{session}F_impro{index:03d}'
        size = 49 if index < 30 or not train else 48
        for t in range(size):
            speaker = 'FM'[t % 2]
            uid = f'{did}_{speaker}{t:03d}'
            label = (index + t) % 6
            manifest.append(dict(zip(MANIFEST_FIELDS, (uid, did, 'train' if train else 'dev', speaker,
                                 str(t + 1), did, str(t), LABEL_VOCAB[label], str(label), 'a' * 64))))
            if train:
                dialogues.setdefault(did, []).append((uid, session + speaker, label))
            else:
                dev.append((uid, did, label))
    for session in ('Ses01', 'Ses02', 'Ses03', 'Ses04'):
        folds[session] = {'held_out': describe([(uid, did, y) for did, turns in dialogues.items()
                                                if did.startswith(session) for uid, _, y in turns])}
    asset = workspace_tmp / 'train_dev_tav.pkl'
    asset.write_bytes(b'can only be hashed, purposely invalid as a pickle')
    csv_path = workspace_tmp / 'model_input_manifest.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)
    projection = {**HOLD, 'splits': ['train', 'dev'], 'row_order_identity_sha256': identity_sha(manifest)}
    provenance = workspace_tmp / 'train_dev_provenance.json'
    provenance.write_text(json.dumps(projection), encoding='utf-8')
    monkeypatch.setattr(preflight, 'PROJECTION_HASHES', {p.name: sha256_file(p) for p in (asset, csv_path, provenance)})
    monkeypatch.setattr(preflight, 'read_frozen', lambda root: ({'folds': folds}, None))
    ids, rows = list(dialogues), []
    for start in range(0, len(ids), 16):
        selected = ids[start:start + 16]
        utterances = [(did, [uid for uid, _, _ in dialogues[did]]) for did in selected]
        rows.append({'dialogue_ids': selected, 'valid_targets': sum(len(uids) for _, uids in utterances),
                     'sha256': json_identity(utterances)})
    tape = {'train': {str(epoch): rows for epoch in range(1, 31)}, 'dev': {'1': []}}
    reference = SimpleNamespace(paired={'projection': projection, 'dev': dev, 'tape': tape}, receipt={'fixture': True})
    record = preflight.structure(workspace_tmp, reference)
    assert len(record['batches']) == 210 and len(record['epochs']) == 30
    assert record['support'] == 30 * 4630 and record['targets'] == 30 * 4830
    assert record['real_inferences'] == record['optimizer_updates'] == 0
    assert record['zero_support_batches'] == 0
    rows[0]['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='ordered population'):
        preflight.structure(workspace_tmp, reference)
    asset.write_bytes(b'changed')
    with pytest.raises(ValueError, match='byte identity'):
        preflight.structure(workspace_tmp, reference)


def test_static_tape_reports_zero_history_batches():
    data = {'d': [('u0', 0, 0), ('u1', 1, 1)]}
    tape = {'1': [{'dialogue_ids': ['d'], 'valid_targets': 2, 'sha256': json_identity([('d', ['u0', 'u1'])])}]}
    report = preflight.static_support(data, tape, formal=False)
    assert report['zero_support_batches'] == 1 and report['zero_support_dialogues'] == 1
