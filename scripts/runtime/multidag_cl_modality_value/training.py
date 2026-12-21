"""Paired training with per-source removal targets and a bounded logit gap penalty."""
from dataclasses import replace
from math import isclose, isfinite
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_representation import training as previous
from scripts.runtime.multidag_cl_role_history.runtime import Routing, check_step
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from .champion import iemocap_epoch
from .model import candidate
from .spec import (ARMS, EXTRA, LOGIT_MARGIN, MARGIN_ARMS, MARGIN_WEIGHT, PLAN,
                   VALUE_ARMS, VALUE_WEIGHT, parameter_counts)


def additional_state(model, mode):
    extension = [(name, p) for name, p in model.named_parameters() if name.startswith("value.")]
    count = sum(p.numel() for _, p in extension)
    require(count == EXTRA[mode], "unregistered modality parameter count")
    return dict(count=count, initial=paired.initial_hash(model))


def paired_backbone(reference, trial):
    expected = list(reference.named_parameters())
    shared = [(k, v) for k, v in trial.named_parameters() if not k.startswith("value.")]
    require([k for k, _ in shared] == [k for k, _ in expected]
            and all(torch.equal(a, b) for (_, a), (_, b) in zip(shared, expected)),
            "shared backbone parameters do not match the previous model")


def signed_target(reference, labels, mask):
    """Positive if keeping the current source raises true-class log probability."""
    require(not reference.requires_grad and reference.shape[:-1] == (*mask.shape, 3),
            "expected detached all / no-audio / no-visual scores")
    valid = reference[mask].log_softmax(-1)
    truth = labels[mask].view(-1, 1, 1).expand(-1, 3, 1)
    selected = valid.gather(-1, truth).squeeze(-1)
    return (selected[:, :1] - selected[:, 1:]).tanh()


def augmented(mode, parts, logits, labels, mask, index, base, first_ce):
    loss, detail = previous.augment(base, parts["current"], labels, mask, "prototype", logits.size(-1), index)
    terms = dict(first=float(first_ce.detach()))
    if mode in MARGIN_ARMS:
        z = logits[mask]
        excess = (z.amax(-1, keepdim=True) - z - LOGIT_MARGIN).relu()
        gap = excess.mean()
        loss = loss + MARGIN_WEIGHT * gap
        terms.update(excess=float(gap.detach()), above=int((excess > 0).sum()))
    if mode in VALUE_ARMS:
        available = parts["support"][mask]
        estimate = parts["scores"][mask]
        target = signed_target(parts["reference"], labels, mask)
        # A batch without a valid pair still has a differentiable zero contribution.
        count = available.sum()
        error = ((estimate - target).square() * available).sum() / count.clamp_min(1)
        loss = loss + VALUE_WEIGHT * error
        terms.update(mse=float(error.detach()), pairs=available.sum(0).tolist())
    detail["calibration"] = terms
    return loss, detail


def validate_terms(row, mode, index, classes, total, targets=None):
    require(mode in ARMS[2:], "unknown calibration method")
    detail = row["representation"]
    expected = detail["base"] + previous.WEIGHT * detail["penalty"]
    previous.validate_detail(detail, "prototype", index, expected, classes, targets)
    targets = sum(detail["valid"])
    terms = row["calibration"]
    fields = {"first"}
    if mode in MARGIN_ARMS:
        fields |= {"above", "excess"}
        require(type(terms["above"]) is int and 0 <= terms["above"] <= targets * (classes - 1)
                and (terms["above"] > 0) == (terms["excess"] > 0), "invalid gap count")
        expected += MARGIN_WEIGHT * terms["excess"]
    if mode in VALUE_ARMS:
        fields |= {"pairs", "mse"}
        pairs = terms["pairs"]
        require(len(pairs) == 2 and all(type(x) is int and 0 <= x <= targets for x in pairs)
                and terms["mse"] <= 4.00001 and (sum(pairs) or terms["mse"] == 0), "invalid support or MSE")
        expected += VALUE_WEIGHT * terms["mse"]
    require(set(terms) == fields and all(isfinite(terms[k]) and terms[k] >= 0 for k in fields - {"pairs"})
            and detail["base"] >= terms["first"] - 1e-6
            and isclose(expected, total, abs_tol=1e-6, rel_tol=1e-6), "calibration objective mismatch")


def validate_iemo(row, mode, batch, signature, index):
    if mode in ("speaker", "prototype"):
        return previous.validate_iemo(row, mode, batch, signature, index)
    validate_terms(row, mode, index, 6, row["objective"], batch["targets"])
    native = dict(row)
    require(native.pop("calibration")["first"] == native["hard_ce"], "wrong primary classification term")
    native["objective"] = native.pop("representation")["base"]
    check_step(native, mode, batch, signature, index)


def probe_loss(trial, inputs, labels):
    if trial.trajectory in ("speaker", "prototype"):
        return previous.probe_loss(trial, inputs, labels)
    out = trial.model(**inputs)
    ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
    losses, counts = objectives(out, labels, ce)
    loss, _ = augmented(trial.trajectory, out.interactions, out.logits_ta,
                        labels, out.mask, 0, losses["objective"], ce)
    return loss, counts


class IemoTrial(previous.IemoTrial):
    modes = tuple(ARMS)
    model_type = staticmethod(candidate)
    protocol = PLAN["schema"]
    validate_update_row = staticmethod(validate_iemo)

    def diagnose(self):
        # The inherited scale logger expects floating-point interactions.
        def numeric_snapshot(_module, _args, out):
            tensors = {k: v.float() if v.dtype == torch.bool else v for k, v in out.interactions.items()}
            return replace(out, interactions=tensors)

        hook = self.model.register_forward_hook(numeric_snapshot)
        try:
            return super().diagnose()
        finally:
            hook.remove()

    def check_pairing(self, model):
        paired_backbone(self.model, model)
        meta = additional_state(model, self.trajectory)
        self.experiment["architecture"] = meta
        self.registered_parameter_counts = parameter_counts(self.trajectory)
        self.parameter_count = sum(p.numel() for p in model.parameters())
        self.deployment_parameter_count = sum(p.numel() for p in model.deployment().parameters())
        require((self.parameter_count, self.deployment_parameter_count) == self.registered_parameter_counts,
                "modality model parameter budget mismatch")

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        improved = super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        if improved:
            iemocap_epoch(directory.parent, self.trajectory, epoch, self.history[-1]["dev"])
        return improved

    def resume(self, path):
        ck = super().resume(path)
        from scripts.runtime.multidag_cl_e1.runtime import _state_identity
        from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint

        selected = ck["best_checkpoint"]
        best = selected["epoch"]
        published = load_checkpoint(path.parent / "best_model.pt", torch.device("cpu"))
        self.validate_checkpoint(published)
        require(published["epoch"] == best and published["history"] == selected["history"]
                and _state_identity(published["model_state_dict"]) == _state_identity(selected["model_state_dict"]),
                "restored Best differs from committed Last")
        iemocap_epoch(path.parent.parent, self.trajectory, best, self.history[best - 1]["dev"])
        return ck

    def _take_step(self, batch):
        mode, index = self.trajectory, self.optimizer_steps
        if mode in ("speaker", "prototype"):
            return super()._take_step(batch)
        if not index:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        before = rng_digest(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            out, ce = self.forward_batch(batch, split="train")
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(out, labels, ce)
        require(set(counts.values()) == {self.batches[index]["targets"]}, "unexpected training support")
        losses["objective"], extra = augmented(mode, out.interactions, out.logits_ta,
                                              labels, out.mask, index, losses["objective"], ce)
        require(torch.isfinite(losses["objective"]), "nonfinite training objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{k: float(v.detach()) for k, v in losses.items()}, **extra, "gradient_norm": norm,
                "clipped": norm > clip, "dropout": calls, "rng_before_sha256": before,
                "rng_after_sha256": rng_digest(self.device), "update_seconds": perf_counter() - start}


def meld_step(model, args, labels, mode, index):
    if mode in ("speaker", "prototype"):
        return previous.meld_step(model, args, labels, mode, index)
    out = model(**args, return_current=True)
    valid = args["mask"]
    first = F.cross_entropy(out["logits"][valid], labels[valid])
    loss, detail = augmented(mode, out, out["logits"], labels, valid, index,
                             paired.objective(out, labels, args), first)
    validate_terms(detail, mode, index, 7, float(loss.detach()), int(valid.sum()))
    return loss, detail


def read_completed(runtime, run, *, epochs):
    """Keep the frozen historical reader intact. Validate all sizes against this architecture."""
    from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
    from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
    from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
    from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
    from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
    from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot

    result = read_json(run / "result.json")
    validate_hold(result)
    expected_sizes = parameter_counts(runtime.trajectory)
    directory = run / "checkpoints"
    files = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
    if (read_json(run / "run_identity.json") != _epoch_identity(runtime, epochs)
            or result["experiment"] != runtime.experiment or result["initialization"] != runtime.initialization
            or result["synthetic_only"] != runtime.synthetic_only or result["endpoint_epoch"] != epochs
            or result["optimizer_steps"] != epochs * runtime.steps_per_epoch
            or (result["parameter_count"], result["deployment_parameter_count"]) != expected_sizes
            or result["checkpoints"] != {name: sha256_file(directory / name) for name in files}
            or result["checkpoint_paths"] != {name: (directory / name).as_posix() for name in files}):
        raise ValueError("completed candidate result/checkpoint identity differs")
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_last(last)
    runtime.validate_checkpoint(best)
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != epochs or best["epoch"] != result["best_epoch"] or selected != best["epoch"]
            or best["history"] != last["history"][:selected]
            or last["history"] != result["history"] or last["batch_pairing"] != result["batch_pairing"]
            or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][selected - 1]["dev"] != result["Best"]["metrics"]
            or _state_identity(best["model_state_dict"]) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise ValueError("candidate endpoint or selector differs from committed checkpoint")
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    if _state_identity(cpu_snapshot(runtime.model.deployment().state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the strict main-path projection of Best")
    return result
