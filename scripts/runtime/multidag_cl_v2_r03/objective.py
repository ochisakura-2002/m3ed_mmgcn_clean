"""Differentiable history attribution and the two V2-R03 loss terms."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_protocol_b.diagnostics import split_history

from .spec import REFERENCE_WEIGHT, SAME_WEIGHT, TAU

# Diagnostic bins in logit units. The ±.01 interval is for reporting only.
MARGIN_BINS = (-0.1, -0.01, 0.0, 0.01, 0.1)


def same_predecessors(output, speakers):
    return (output.adjacency & (speakers[:, :, None] == speakers[:, None, :])).any(-1)


def representations(model, output, speakers):
    h0 = output.layer_states[0]
    current, same, other = zip(*(part[1:] for part in split_history(model, output, speakers)))
    zero = torch.zeros_like(h0)
    return (torch.cat((h0, *current), dim=-1), torch.cat((zero, *same), dim=-1),
            torch.cat((zero, *other), dim=-1))


def deterministic_classifier(classifier, values, *, stop_parameters=False):
    for layer, activation in ((0, 1), (2, 3), (5, None)):
        affine = classifier[layer]
        if stop_parameters:
            values = F.linear(values, affine.weight.detach(), affine.bias.detach())
        else:
            values = affine(values)
        if activation is not None:
            values = classifier[activation](values)
    return values


def competing_margin(logits, targets):
    # The five columns retain the original class order. max(dim) selects the first tie.
    ordered = torch.arange(5, device=logits.device).expand(targets.numel(), -1)
    alternatives = ordered + (ordered >= targets[:, None])
    candidates = logits.gather(1, alternatives)
    strongest, index = candidates.max(dim=1)
    gold = logits.gather(1, targets[:, None]).squeeze(1)
    competitor = alternatives.gather(1, index[:, None]).squeeze(1)
    return gold - strongest, competitor, (candidates == strongest[:, None]).sum(1) > 1


def threshold(b):
    return torch.where(b <= 0, TAU, b.clamp(max=TAU))


@dataclass(frozen=True)
class Pair:
    u: torch.Tensor
    v: torch.Tensor
    b: torch.Tensor
    f: torch.Tensor
    target: torch.Tensor
    hinge: torch.Tensor
    reference_ce: torch.Tensor
    reference_ties: torch.Tensor
    full_ties: torch.Tensor
    labels: torch.Tensor
    denominator: int

    @property
    def reference_loss(self):
        return self.reference_ce.sum() / self.denominator

    @property
    def same_loss(self):
        return self.hinge.sum() / self.denominator


def pair_losses(classifier, reference, same, targets, denominator):
    u = deterministic_classifier(classifier, reference)
    v = deterministic_classifier(classifier, reference.detach() + same, stop_parameters=True)
    b, _, reference_ties = competing_margin(u.detach(), targets)
    f, _, full_ties = competing_margin(v, targets)
    target = threshold(b)
    hinge = F.relu(target - f)
    return Pair(u, v, b, f, target, hinge, F.cross_entropy(u, targets, reduction="none"),
                reference_ties, full_ties, targets, denominator)


def add_objective(losses, model, output, speakers, labels, valid_targets, denominator):
    support = valid_targets & same_predecessors(output, speakers)
    if not support.any():
        return None  # Keep the original L0 graph on an empty batch.
    current, same, other = representations(model, output, speakers)
    pair = pair_losses(model.classifier, current[support] + other[support], same[support], labels[support], denominator)
    losses.update(reference_ce=pair.reference_loss, same_hinge=pair.same_loss)
    losses["objective"] = losses["objective"] + REFERENCE_WEIGHT * losses["reference_ce"] + SAME_WEIGHT * losses["same_hinge"]
    return pair


@torch.no_grad()
def pair_statistics(pair):
    result = {"support": 0, "reference_correct": 0, "reference_wrong": 0, "reference_ce_sum": 0.0,
              "near_boundary": 0, "reference_gold_ties": 0, "full_gold_ties": 0,
              "reference_competitor_ties": 0, "full_competitor_ties": 0,
              "rescue": {"support": 0, "active": 0, "hinge_sum": 0.0},
              "protect": {"support": 0, "active": 0, "hinge_sum": 0.0},
              "reference_margin": None, "full_margin": None}
    if pair is None:
        return result
    labels = pair.labels
    correct = int((pair.u.argmax(dim=1) == labels).sum())
    result.update(support=labels.numel(), reference_correct=correct, reference_wrong=labels.numel() - correct,
                  reference_ce_sum=float(pair.reference_ce.double().sum()), near_boundary=int((pair.b.abs() <= .01).sum()),
                  reference_gold_ties=int((pair.b == 0).sum()), full_gold_ties=int((pair.f == 0).sum()),
                  reference_competitor_ties=int(pair.reference_ties.sum()), full_competitor_ties=int(pair.full_ties.sum()))
    for name, selected in (("rescue", pair.b <= 0), ("protect", pair.b > 0)):
        hinge = pair.hinge[selected]
        result[name] = {"support": hinge.numel(), "active": int((hinge > 0).sum()), "hinge_sum": float(hinge.double().sum())}
    for name, values in (("reference_margin", pair.b), ("full_margin", pair.f)):
        bins = torch.bucketize(values, values.new_tensor(MARGIN_BINS))
        result[name] = {"min": float(values.min()), "max": float(values.max()), "sum": float(values.double().sum()),
                        "bins_right_closed": torch.bincount(bins, minlength=len(MARGIN_BINS) + 1).tolist()}
    return result
