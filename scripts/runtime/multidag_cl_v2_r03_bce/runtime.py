"""Add only the differentiable, support-masked reference CE to the V1 objective."""

from dataclasses import dataclass
from math import isclose, isfinite

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_v2_r03.objective import deterministic_classifier, representations, same_predecessors
from scripts.runtime.multidag_cl_v2_r03.runtime import Runtime as R03Runtime, check_update as check_l0

from .spec import ARM, REFERENCE_WEIGHT, SCHEMA


@dataclass(frozen=True)
class ReferenceView:
    labels: torch.Tensor
    logits: torch.Tensor
    ce: torch.Tensor


def add_objective(losses, model, output, speakers, labels, valid_targets, denominator):
    support = valid_targets & same_predecessors(output, speakers)
    if not support.any():
        return None
    current, _, other = representations(model, output, speakers)
    logits = deterministic_classifier(model.classifier, current[support] + other[support])
    targets = labels[support]
    ce = F.cross_entropy(logits, targets, reduction='none')
    losses['reference_ce'] = ce.sum() / denominator
    losses['objective'] = losses['objective'] + REFERENCE_WEIGHT * losses['reference_ce']
    return ReferenceView(targets, logits, ce)


@torch.no_grad()
def reference_statistics(view):
    if view is None:
        return {'support': 0, 'reference_correct': 0, 'reference_ce_sum': 0.0}
    return {'support': view.labels.numel(), 'reference_correct': int((view.logits.argmax(-1) == view.labels).sum()),
            'reference_ce_sum': float(view.ce.double().sum())}


def check_update(step, *, enabled, expected_support=None):
    if 'same_hinge' in step:
        raise ValueError('BCE update includes a same-history Hinge loss')
    if not enabled:
        if 'reference_support' in step:
            raise ValueError('OFF update includes base-view work')
        check_l0(step, enabled=False)
        return
    stats = step['reference_support']
    n, support, lb = step['valid_targets'], stats['support'], step['reference_ce']
    if (n <= 0 or not 0 <= stats['reference_correct'] <= support <= n
            or expected_support is not None and support != expected_support
            or not isfinite(lb) or lb < 0 or (support == 0 and lb != 0.0)
            or not isclose(lb, stats['reference_ce_sum'] / n, abs_tol=1e-7, rel_tol=1e-6)):
        raise ValueError('invalid BCE reference support or CE reconstruction')
    l0 = {key: value for key, value in step.items() if key not in ('reference_support', 'reference_ce')}
    l0['objective'] -= REFERENCE_WEIGHT * lb
    check_l0(l0, enabled=False)


class Runtime(R03Runtime):
    candidate, schema = ARM, SCHEMA
    add_history_objective = staticmethod(add_objective)
    history_statistics = staticmethod(reference_statistics)
    validate_update = staticmethod(check_update)
    auxiliary_defaults = {'reference_ce': 0.0}
    statistics_field = 'reference_support'
