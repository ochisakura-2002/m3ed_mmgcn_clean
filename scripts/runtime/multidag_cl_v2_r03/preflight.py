"""Read-only Protocol A structure checks and synthetic device qualification."""

from collections import Counter, defaultdict
from math import isfinite
from shutil import disk_usage
from statistics import median
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import LABEL_VOCAB, identity_sha, integer, read_manifest
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.post_ph.internal_protocol import metadata
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import SESSIONS, describe, read_frozen, read_json
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_r01_r.spec import PROJECTION_HASHES
from scripts.runtime.multidag_cl_v2_r02_cs.probe import deployment_probe

from .objective import add_objective
from .qualification import gradient_qualification, numerical_qualification
from .spec import EPOCHS, ROOT


def static_support(dialogues, tape, *, formal):
    """Each dialogue holds ordered (utterance ID, speaker slot, gold) tuples."""
    summaries = {}
    for did, turns in dialogues.items():
        seen, support = set(), 0
        for _, speaker, _ in turns:
            support += speaker in seen
            seen.add(speaker)
        summaries[did] = (len(turns), support)
    if not tape or set(tape) != {str(i) for i in range(1, len(tape) + 1)} or formal and len(tape) != EPOCHS:
        raise ValueError('invalid frozen Train tape epoch grid')
    batches, epochs = [], []
    for epoch in range(1, len(tape) + 1):
        rows = tape[str(epoch)]
        if (Counter(did for row in rows for did in row['dialogue_ids']) != Counter(dialogues.keys())
                or formal and [len(row['dialogue_ids']) for row in rows] != [16] * 6 + [4]):
            raise ValueError('frozen Train tape does not visit each dialogue exactly once per epoch')
        epoch_batches = []
        for index, row in enumerate(rows, 1):
            ids = row['dialogue_ids']
            digest = json_identity([(did, [uid for uid, _, _ in dialogues[did]]) for did in ids])
            n = sum(summaries[did][0] for did in ids)
            if digest != row['sha256'] or n != row['valid_targets']:
                raise ValueError('frozen batch ordered population differs')
            epoch_batches.append({'epoch': epoch, 'batch': index, 'dialogue_ids': ids, 'batch_sha256': digest,
                                  'targets': n, 'support': sum(summaries[did][1] for did in ids),
                                  'max_length': max(summaries[did][0] for did in ids)})
        batches.extend(epoch_batches)
        epochs.append({'epoch': epoch, **{key: sum(r[key] for r in epoch_batches) for key in ('targets', 'support')},
                       'zero_support_batches': sum(r['support'] == 0 for r in epoch_batches)})
    return {'batches': batches, 'epochs': epochs, 'max_train_length': max(map(len, dialogues.values())),
            'targets': sum(row['targets'] for row in epochs), 'support': sum(row['support'] for row in epochs),
            'zero_support_batches': sum(row['zero_support_batches'] for row in epochs),
            'zero_support_dialogues': sum(n == 0 for _, n in summaries.values())}


def structure(projection_dir, reference):
    """Hash projection bytes and parse only canonical manifest metadata."""
    for name, expected in PROJECTION_HASHES.items():
        if sha256_file(projection_dir / name) != expected:
            raise ValueError(f'frozen projection byte identity differs: {name}')
    projection = reference.paired['projection']
    provenance = read_json(projection_dir / 'train_dev_provenance.json')
    validate_hold(provenance)
    manifest = read_manifest(projection_dir / 'model_input_manifest.csv')
    if (any(row['split'] not in ('train', 'dev') for row in manifest)
            or {key: provenance[key] for key in projection} != projection or projection['splits'] != ['train', 'dev']
            or identity_sha(manifest) != provenance['row_order_identity_sha256']):
        raise ValueError('projection scope or provenance differs from certified V1')
    frozen, _ = read_frozen(ROOT)
    grouped = {split: defaultdict(list) for split in ('train', 'dev')}
    seen = set()
    for row in manifest:
        uid, did = row['utterance_id'], row['dialogue_id']
        identity = metadata(uid, did)
        y = integer(row['benchmark_label_id'], 'benchmark_label_id')
        position = integer(row['canonical_dialogue_order'], 'canonical_dialogue_order')
        if (uid in seen or identity['speaker'] != row['speaker'] or y not in range(6)
                or LABEL_VOCAB[y] != row['benchmark_label'] or position < 1):
            raise ValueError('canonical manifest utterance, speaker, label or position differs')
        seen.add(uid)
        grouped[row['split']][did].append((position, uid, identity['speaker_id'], y))
    if set(grouped['train']) & set(grouped['dev']):
        raise ValueError('Train and Dev dialogue overlap')
    groups = {split: {did: [turn[1:] for turn in sorted(turns)] for did, turns in dialogues.items()}
              for split, dialogues in grouped.items()}
    counts = {split: {'dialogues': len(groups[split]), 'utterances': sum(map(len, groups[split].values()))}
              for split in groups}
    if counts != {'train': {'dialogues': 100, 'utterances': 4830}, 'dev': {'dialogues': 20, 'utterances': 980}}:
        raise ValueError('incorrect Protocol A population counts')
    for session in SESSIONS:
        held = frozen['folds'][session]['held_out']
        train = groups['train']
        if (set(held['dialogue_ids']) != {did for did in train if did.startswith(session)}
                or describe([(uid, did, y) for did in held['dialogue_ids'] for uid, _, y in train[did]]) != held):
            raise ValueError(f'canonical Train label/order differs for {session}')
    dev = groups['dev']
    historical_dev = reference.paired['dev']
    dev_order = list(dict.fromkeys(row[1] for row in historical_dev))
    if ([[uid, did, y] for did in dev_order for uid, _, y in dev[did]] != [list(row) for row in historical_dev]
            or set(dev) != set(dev_order)):
        raise ValueError('canonical Dev labels or ordering differ from V1')
    tape = reference.paired['tape']
    support = static_support(groups['train'], tape['train'], formal=True)
    return {**HOLD, **support, 'population': counts, 'label_order': list(LABEL_VOCAB),
            'max_dev_length': max(map(len, dev.values())), 'projection_sha256': PROJECTION_HASHES,
            'labeled_dev_sha256': json_identity(historical_dev), 'sampler_sha256': json_identity(tape),
            'history': reference.receipt, 'optimizer_updates': 0, 'real_inferences': 0}


def resource_probe(model, max_length, *, batch_size, repeats, warmup, add_history_objective=add_objective):
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    synchronize = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    inputs, labels = fixture(device, lengths=(max_length,) * batch_size)
    inputs.pop('availability')
    model.train()
    results, rng_after = {}, {}
    participating = 0
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if cuda else None
    for enabled in (False, True):
        torch.set_rng_state(cpu_state)
        if cuda:
            torch.cuda.set_rng_state(cuda_state, device)
        forward, backward, peaks = [], [], []
        for trial in range(warmup + repeats):
            model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            synchronize()
            start = perf_counter()
            with observe_dropout(model.classifier[4]) as calls:
                output = model(**inputs)
            if calls != [{'shape': [batch_size, max_length, 300], 'training': True}]:
                raise ValueError('resource probe changed the main Dropout call')
            ce, n = masked_cross_entropy(output.logits_ta, labels, output.mask)
            losses, _ = objectives(output, labels, ce)
            pair = add_history_objective(losses, model, output, inputs['speaker_ids_int'], labels, output.mask, n) if enabled else None
            if pair is not None:
                participating = pair.labels.numel()
            synchronize()
            middle = perf_counter()
            losses['objective'].backward()
            synchronize()
            end = perf_counter()
            if trial >= warmup:
                forward.append(middle - start)
                backward.append(end - middle)
                if cuda:
                    peaks.append(torch.cuda.max_memory_allocated(device))
            del output, losses, pair, ce
        rng_after[enabled] = training_rng_identity(device)
        results['ON' if enabled else 'OFF'] = {'forward_seconds_median': median(forward),
            'backward_seconds_median': median(backward), 'peak_allocated_bytes': max(peaks) if peaks else None}
    if rng_after[True] != rng_after[False] or any(not isfinite(v) for p in model.parameters() for v in (float(p.grad.norm()),)):
        raise ValueError('resource probe RNG or gradients differ from qualification')
    return {'max_length': max_length, 'batch_size': batch_size, 'warmup': warmup, 'repeats': repeats,
            'optimizer_updates': 0, 'optimizer_included': False, 'shared_rng_match': True,
            'auxiliary_positions': participating, 'readout_grid_positions': batch_size * max_length, **results}


@torch.no_grad()
def first_update_signature(model, first_batch, expected, *, add_history_objective=add_objective):
    """Use synthetic values with the historical padded first-update dimensions."""
    device = next(model.parameters()).device
    shape = (len(first_batch['dialogue_ids']), first_batch['max_length'])
    inputs, labels = fixture(device, lengths=(shape[1],) + (1,) * (shape[0] - 1))
    inputs.pop('availability')
    model.train()
    cuda = device.type == 'cuda'
    records, logits = [], []
    for enabled in (False, True):
        with torch.random.fork_rng(devices=[device.index or 0] if cuda else []):
            before = json_identity(training_rng_identity(device))
            with observe_dropout(model.classifier[4]) as calls:
                output = model(**inputs)
            logits.append(output.logits_ta)
            after_full = training_rng_identity(device)
            if enabled:
                main, n = masked_cross_entropy(output.logits_ta, labels, output.mask)
                losses, _ = objectives(output, labels, main)
                add_history_objective(losses, model, output, inputs['speaker_ids_int'], labels, output.mask, n)
            if training_rng_identity(device) != after_full:
                raise ValueError('first-update auxiliary signature advanced the original RNG')
            records.append([before, json_identity(after_full), calls])
    if records != [expected, expected] or not torch.equal(*logits):
        raise ValueError('synthetic first-update dimensions do not reproduce frozen V1 Dropout and RNG')
    return {'status': 'PASS', 'padded_shape': list(shape), 'signature': records[0], 'full_logits_exact': True}


def qualification(device, *, max_length=16, resources=False, output_path=None, first_update=None,
                  add_history_objective=add_objective, numerics=numerical_qualification, gradients=gradient_qualification):
    cuda = device.type == 'cuda'
    with torch.random.fork_rng(devices=[device.index or 0] if cuda else []):
        model = DeepIntegrated003(PRODUCT).to(device)
        first = (first_update_signature(model, *first_update, add_history_objective=add_history_objective)
                 if first_update is not None else None)
        math = numerics(model, fixture(device, lengths=(max(8, max_length), 7, 3)))
        gradient = gradients(model, fixture(device, lengths=(9, 7)))
        deployment = deployment_probe(model)
        resource = None
        if resources:
            if not cuda:
                raise ValueError('real resource qualification requires CUDA')
            free, total = torch.cuda.mem_get_info(device)
            resource = resource_probe(model, max_length, batch_size=16, repeats=5, warmup=2,
                                      add_history_objective=add_history_objective)
            adamw_bytes = 2 * 4 * PARAMETERS[PRODUCT][0]
            disk_free = disk_usage(output_path).free
            resource.update(adamw_state_estimate_bytes=adamw_bytes, cuda_free_before_bytes=free,
                            cuda_total_bytes=total, disk_free_bytes=disk_free)
            if resource['ON']['peak_allocated_bytes'] + adamw_bytes >= free or disk_free < 512 * (1 << 20):
                raise ValueError('insufficient free GPU memory or output disk for Protocol A')
    return {'mathematics': math, 'gradients': gradient, 'deployment': deployment, 'resources': resource, 'first_update': first,
            'optimizer_updates': 0, 'real_inferences': 0}
