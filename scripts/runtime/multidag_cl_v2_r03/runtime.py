"""V2-R03 uses V1's model, optimizer, sampler, evaluator and epoch transaction."""

from math import isclose, isfinite
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, objectives, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import TrainDevRuntime

from .objective import MARGIN_BINS, add_objective, deterministic_classifier, pair_statistics, representations
from .spec import ARM, REFERENCE_WEIGHT, SAME_WEIGHT, SCHEMA, TRAINING, UPDATES


def step_rng(step):
    return [step['rng_before_sha256'], step['rng_after_sha256'], step['dropout']]


def check_update(step, *, enabled, expected_support=None):
    n = step['valid_targets']
    original = step['hard_ce'] + .10 * step['text_ce'] + .10 * step['extra_ce']
    if (n <= 0 or step['denominators']['hard_ce'] != n or step['clipped'] != (step['gradient_norm'] > 5)
            or not all(isfinite(step[key]) for key in ('objective', 'gradient_norm', 'hard_ce', 'text_ce', 'extra_ce'))):
        raise ValueError('invalid L0 update evidence')
    if not enabled:
        if set(step) & {'history_margin', 'reference_ce', 'same_hinge'}:
            raise ValueError('OFF update includes auxiliary work')
    else:
        stats = step['history_margin']
        lb, ls = step['reference_ce'], step['same_hinge']
        original += REFERENCE_WEIGHT * lb + SAME_WEIGHT * ls
        support = stats['support']
        branches = [stats[name] for name in ('rescue', 'protect')]
        if (not 0 <= support <= n or (expected_support is not None and support != expected_support)
                or stats['reference_correct'] + stats['reference_wrong'] != support
                or sum(branch['support'] for branch in branches) != support
                or any(not 0 <= b['active'] <= b['support'] or b['hinge_sum'] < 0
                       or (b['hinge_sum'] > 0) != (b['active'] > 0) for b in branches)
                or not isclose(lb, stats['reference_ce_sum'] / n, abs_tol=1e-7, rel_tol=1e-6)
                or not isclose(ls, sum(b['hinge_sum'] for b in branches) / n, abs_tol=1e-7, rel_tol=1e-6)):
            raise ValueError('invalid V2-R03 support or loss reconstruction')
        for key in ('near_boundary', 'reference_gold_ties', 'full_gold_ties', 'reference_competitor_ties', 'full_competitor_ties'):
            if not 0 <= stats[key] <= support:
                raise ValueError('invalid V2-R03 boundary evidence')
        for key in ('reference_margin', 'full_margin'):
            margin = stats[key]
            if (margin is None) != (support == 0) or (margin and (
                    len(margin['bins_right_closed']) != len(MARGIN_BINS) + 1
                    or sum(margin['bins_right_closed']) != support
                    or not all(isfinite(margin[field]) for field in ('min', 'max', 'sum')))):
                raise ValueError('invalid V2-R03 margin distribution')
        if support and (sum(stats['reference_margin']['bins_right_closed'][:3]) != branches[0]['support']
                        or not branches[1]['support'] <= stats['reference_correct'] <= branches[1]['support'] + stats['reference_gold_ties']):
            raise ValueError('margin branch or deterministic tie counts do not reproduce')
    if not isclose(original, step['objective'], abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError('objective differs from logged loss components')


class Runtime(CandidateRuntime):
    candidate, schema = ARM, SCHEMA
    add_history_objective = staticmethod(add_objective)
    history_statistics = staticmethod(pair_statistics)
    validate_update = staticmethod(check_update)
    auxiliary_defaults = {'reference_ce': 0.0, 'same_hinge': 0.0}
    statistics_field = 'history_margin'

    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, enabled,
                 reference=None, support=None):
        if type(enabled) is not bool or (not synthetic and (not enabled or reference is None or len(support or ()) != UPDATES)):
            raise ValueError(f'formal {self.candidate} requires its enabled recipe, V1 and complete static support')
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity, git_head=git_head,
                         device='cpu' if synthetic else 'cuda:0', synthetic=synthetic,
                         historical_pairing=reference.paired['pairing'] if reference else None)
        self.enabled, self.support = enabled, support
        self.reference_rng = reference.paired['rng_chain'] if reference else None
        if reference and json_identity(self.initialization) != json_identity(reference.paired['p']['initialization']):
            raise ValueError('initialization or first update RNG differs from frozen V1')

    @property
    def identity(self):
        return {**super().identity, 'schema': f'{self.schema}_checkpoint_v1', 'candidate': self.candidate,
                'history_margin_enabled': self.enabled}

    def train_step(self, batch):
        if not self.enabled:
            return super().train_step(batch)
        index = self.optimizer_steps
        if index >= UPDATES:
            raise ValueError('registered training budget exhausted')
        started = perf_counter()
        before = json_identity(training_rng_identity(self.device))
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            output, main_ce = self.forward_batch(batch, split='train')
        after = json_identity(training_rng_identity(self.device))
        if (calls != [{'shape': [*output.mask.shape, 300], 'training': True}]
                or self.reference_rng is not None and [before, after, calls] != self.reference_rng[index]):
            raise ValueError('main dropout or RNG differs from frozen V1')
        labels = batch['labels'].to(self.device)
        losses, counts = objectives(output, labels, main_ce)
        if self.formal_train_dev and len(set(counts.values())) != 1:
            raise ValueError('formal main/Text/AV support differs')
        speakers = batch['speaker_ids_int'].to(self.device)
        view = self.add_history_objective(losses, self.model, output, speakers, labels, output.mask, counts['hard_ce'])
        stats = self.history_statistics(view)
        expected = self.support[index] if self.support is not None else None
        if expected is not None and (expected['dialogue_ids'] != list(batch['dialogue_ids']) or
                                     expected['batch_sha256'] != json_identity(list(zip(batch['dialogue_ids'], batch['utterance_ids']))) or
                                     expected['targets'] != counts['hard_ce'] or expected['support'] != stats['support']):
            raise ValueError('actual update population/support differs from the static tape')
        if json_identity(training_rng_identity(self.device)) != after or not all(bool(torch.isfinite(v)) for v in losses.values()):
            raise ValueError('auxiliary computation advanced RNG or produced a nonfinite loss')
        losses['objective'].backward()
        clip = TRAINING['gradient_clip']
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        record = {'step': index + 1, 'valid_targets': counts['hard_ce'], 'denominators': counts,
                  **self.auxiliary_defaults, **{key: float(value.detach()) for key, value in losses.items()},
                  self.statistics_field: stats, 'gradient_norm': norm, 'clipped': norm > clip, 'dropout': calls,
                  'rng_before_sha256': before, 'rng_after_sha256': after}
        self.validate_update(record, enabled=True, expected_support=expected['support'] if expected is not None else None)
        self.optimizer.step()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        if json_identity(training_rng_identity(self.device)) != after:
            raise ValueError('backward or optimizer advanced the frozen RNG')
        self.optimizer_steps += 1
        return {**record, 'update_seconds': perf_counter() - started}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        if not self.enabled:
            return super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds)
        return TrainDevRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        previous = json_identity(self.initialization['first_update_rng'])
        for epoch in checkpoint['history']:
            for step in epoch['steps']:
                index = step['step'] - 1
                self.validate_update(step, enabled=self.enabled,
                                     expected_support=self.support[index]['support'] if self.support is not None else None)
                if step['rng_before_sha256'] != previous or (self.reference_rng is not None and step_rng(step) != self.reference_rng[index]):
                    raise ValueError('checkpoint update RNG chain differs')
                previous = step['rng_after_sha256']

    @torch.no_grad()
    def endpoint_report(self):
        report = super().endpoint_report()
        if not self.enabled:
            return report
        rng = training_rng_identity(self.device)
        cursor, reference = 0, []
        for batch in self.loader('dev', epoch=1):
            output, _ = self.forward_batch(batch, split='dev')
            speakers = batch['speaker_ids_int'].to(self.device)
            current, _, other = representations(self.model, output, speakers)
            logits = deterministic_classifier(self.model.classifier, (current + other)[output.mask])
            values = zip(logits.cpu().tolist(), logits.softmax(-1).cpu().tolist(), logits.argmax(-1).cpu().tolist())
            for ids in batch['utterance_ids']:
                for uid in ids:
                    full = report['predictions'][cursor]
                    if full['utterance_id'] != uid:
                        raise ValueError('reference and original FULL evaluation order differs')
                    scores, probabilities, prediction = next(values)
                    reference.append({**full, 'logits': scores, 'probabilities': probabilities, 'predicted_label': prediction})
                    cursor += 1
        if cursor != len(report['predictions']) or training_rng_identity(self.device) != rng:
            raise ValueError('reference evaluation changed the Dev population or training RNG')
        report['reference_predictions'] = reference
        return report
