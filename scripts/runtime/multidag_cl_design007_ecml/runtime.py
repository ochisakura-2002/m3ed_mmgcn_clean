"""The isolated A1 objective on the unchanged P training/evaluation container."""

from time import perf_counter

import torch

from models.experimental.multidag_cl_design007_ecml import (
    ARM, ATOL, PARAMETERS, RTOL, WEIGHT, TrackDeployment, conditional, evidence,
)
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_design005_cie.runtime import dropout_trace
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime


class IdentityMismatch(ValueError):
    pass


def weight_snapshot(state):
    """Single device boundary for any A1 weight identity check."""
    snapshot = cpu_snapshot(state)
    return snapshot, _state_identity(snapshot)


def target_at(completed_steps):
    return ("q", "h")[completed_steps % 2]


def traced_forward(model, call):
    affine = []
    handle = model.classifier[0].register_forward_hook(lambda module, args, out: affine.append(out))
    try:
        output, ce = call()
    finally:
        handle.remove()
    if len(affine) != 1:
        raise IdentityMismatch("expected one original P first affine")
    return output, ce, affine[0]


def objective(runtime, batch, completed_steps, *, first=False, availability=None):
    model = runtime.model
    rng = lambda: json_identity(training_rng_identity(runtime.device))
    before = rng()
    override = None
    if availability is not None:
        if not runtime.synthetic_only:
            raise ValueError("availability override is restricted to synthetic fixtures")
        override = model.register_forward_pre_hook(
            lambda _, args, kwargs: (args, {**kwargs, "availability": availability}), with_kwargs=True)
    try:
        with dropout_trace(model.classifier[4], capture_mask=first) as calls:
            output, ce, a = traced_forward(model, lambda: runtime.forward_batch(batch, split="train"))
    finally:
        if override is not None:
            override.remove()
    after = rng()
    shape = {"shape": [*output.mask.shape, 300], "training": True}
    if len(calls) != 1 or {k: calls[0][k] for k in shape} != shape:
        raise IdentityMismatch("expected one original P training dropout")
    target = target_at(completed_steps)
    condition = conditional(model, output, batch["speaker_ids_int"].to(runtime.device),
                            batch["labels"].to(runtime.device), a, target)
    total = ce.double() + WEIGHT * condition.loss
    if not torch.isfinite(total) or rng() != after:
        raise IdentityMismatch("nonfinite A1 objective or unexpected conditional RNG advance")
    return output, ce, total, condition, [before, after, calls]


def load_deployment(state, device):
    snapshot, expected = weight_snapshot(state)
    deployed = TrackDeployment().to(device)
    deployed.load_state_dict(snapshot, strict=True)
    if weight_snapshot(deployed.state_dict())[1] != expected:
        raise IdentityMismatch("strict P-Track deployment load changed state identity")
    return deployed, expected


def project_deployment(model):
    metadata = {**model.get_extra_state(), "schema": "deep_integrated_003_deploy_v1", "auxiliary_weights": {}}
    return {**{k: v for k, v in model.state_dict().items() if not k.startswith("auxiliary_heads.")},
            "_extra_state": metadata}


def deployment_reload(model, path=None, *, save=False):
    expected_state, expected = weight_snapshot(project_deployment(model))
    if save:
        save_checkpoint_atomic(path, expected_state)
    source = expected_state if path is None else load_checkpoint(path, torch.device("cpu"))
    deployed, actual = load_deployment(source, next(model.parameters()).device)
    if actual != expected:
        raise IdentityMismatch("deployed state differs from the P main-module projection")
    return deployed, actual[1]


def _gradient_groups(model, loss, *, retain_graph=False):
    params = tuple(model.named_parameters())
    gradients = torch.autograd.grad(loss, [p for _, p in params], allow_unused=True, retain_graph=retain_graph)
    values = {}
    for (name, _), grad in zip(params, gradients):
        fields = name.split(".")
        group = ".".join(fields[:2]) if fields[0] in ("encoders", "classifier") else fields[0]
        slot = values.setdefault(group, {"squared_norm": 0., "parameters_with_gradient": 0})
        if grad is not None:
            slot["squared_norm"] += float(grad.detach().double().square().sum())
            slot["parameters_with_gradient"] += 1
    return {name: {"l2": value["squared_norm"] ** .5,
                   "parameters_with_gradient": value["parameters_with_gradient"]}
            for name, value in values.items()}


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, history=None):
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity,
                         git_head=git_head, synthetic=synthetic, device="cpu" if synthetic else "cuda:0",
                         historical_pairing=history["pairing"] if history else None)
        self.arm = ARM
        self.rng_chain = history["rng_chain"] if history else None
        if history is not None and self.initialization != history["p"]["initialization"]:
            raise IdentityMismatch("A1 initialization differs from certified P")
        self.auxiliary = tuple(self.model.auxiliary_heads.parameters())
        self.auxiliary_initial = cpu_snapshot(self.model.auxiliary_heads.state_dict())
        self.approved_tape = None
        self.first_update_signature = None
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise IdentityMismatch("A1 parameter count changed")

    @property
    def identity(self):
        return {**super().identity, "schema": "design007_ecml_checkpoint_v1",
                "p_rng_chain_sha256": json_identity(self.rng_chain)}

    def validate_steps(self, steps):
        if not steps:
            raise IdentityMismatch("missing A1 training steps")
        if self.first_update_signature is not None and self.signature_from_row(steps[0]) != self.first_update_signature:
            raise IdentityMismatch("A1 first update differs from preflight")
        if any(a["rng_after_sha256"] != b["rng_before_sha256"] for a, b in zip(steps, steps[1:])):
            raise IdentityMismatch("A1 checkpoint RNG chain is discontinuous")
        for i, step in enumerate(steps):
            if step["target"] != target_at(i):
                raise IdentityMismatch("A1 checkpoint target alternation differs")
            self.validate_pairing(i, step["batch_sha256"], step["dialogue_ids_json"], step["valid_targets"],
                                  step["rng_before_sha256"], step["rng_after_sha256"], step["dropout"])

    def validate_pairing(self, i, batch_sha, ids, count, before=None, after=None, dropout=None):
        if self.approved_tape is not None:
            epoch, index = divmod(i, self.steps_per_epoch)
            approved = self.approved_tape["train"][str(epoch + 1)][index]
            if (batch_sha, ids, count) != (approved["sha256"], approved["dialogue_ids"], approved["valid_targets"]):
                raise IdentityMismatch("A1 batch differs from the preflight tape")
        if before is not None and self.rng_chain is not None and [before, after, dropout] != self.rng_chain[i]:
            raise IdentityMismatch("A1 update RNG or dropout shape differs from certified P")

    @staticmethod
    def signature_from_row(row):
        return [row["rng_before_sha256"], row["rng_after_sha256"],
                [{**row["dropout"][0], "visible_mask_sha256": row["dropout_visible_mask_sha256"]}]]

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        self.validate_steps([step for row in checkpoint["history"] for step in row["steps"]])
        weights = checkpoint["model_state_dict"]
        optimizer = checkpoint["optimizer_state_dict"]
        ids = optimizer["param_groups"][0]["params"]
        names = [name for name, _ in self.model.named_parameters()]
        if len(ids) != len(names) or len(set(ids)) != len(names):
            raise IdentityMismatch("A1 checkpoint optimizer parameter list differs")
        for name, index in zip(names, ids):
            if name.startswith("auxiliary_heads.") and (
                    index in optimizer["state"] or not torch.equal(
                        weights[name], self.auxiliary_initial[name.removeprefix("auxiliary_heads.")])):
                raise IdentityMismatch("A1 checkpoint contains an auxiliary head update")

    def resume(self, path):
        checkpoint = super().resume(path)
        if weight_snapshot(self.model.state_dict())[1] != weight_snapshot(checkpoint["model_state_dict"])[1]:
            raise IdentityMismatch("A1 restored model differs from its committed CPU snapshot")
        expected_rng = checkpoint["history"][-1]["steps"][-1]["rng_after_sha256"]
        if json_identity(training_rng_identity(self.device)) != expected_rng:
            raise IdentityMismatch("A1 RNG restore differs from the last committed update")
        return checkpoint

    def train_step(self, batch, *, availability=None):
        i = self.optimizer_steps
        start = perf_counter()
        ids = list(batch["dialogue_ids"])
        utterances = [list(row) for row in batch["utterance_ids"]]
        batch_sha = json_identity(list(zip(ids, utterances)))
        count = sum(map(len, utterances))
        self.validate_pairing(i, batch_sha, ids, count)
        self.optimizer.zero_grad(set_to_none=True)
        output, ce, total, condition, signature = objective(self, batch, i, first=i == 0, availability=availability)
        if i == 0 and self.first_update_signature is not None and signature != self.first_update_signature:
            raise IdentityMismatch("first A1 update differs from dry preflight")
        if count != int(output.mask.sum()):
            raise IdentityMismatch("A1 main CE population differs from tape")
        before, after, calls = signature
        dropout = [{k: v for k, v in calls[0].items() if k != "visible_mask_sha256"}]
        self.validate_pairing(i, batch_sha, ids, count, before, after, dropout)
        total.backward()
        if any(p.grad is not None or p in self.optimizer.state for p in self.auxiliary):
            raise IdentityMismatch("old P auxiliary heads must have no gradient or AdamW state")
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        if json_identity(training_rng_identity(self.device)) != after:
            raise IdentityMismatch("A1 backward advanced the P RNG")
        self.optimizer.step()
        if json_identity(training_rng_identity(self.device)) != after:
            raise IdentityMismatch("A1 optimizer advanced the P RNG")
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "target": target_at(i), "valid_targets": count,
                "denominators": {"hard_ce": count}, "hard_ce": float(ce.detach()),
                "condition": float(condition.loss.detach()), "objective": float(total.detach()),
                "condition_counts": condition.counts(), "dropout": dropout,
                "dropout_visible_mask_sha256": calls[0].get("visible_mask_sha256"),
                "rng_before_sha256": before, "rng_after_sha256": after, "batch_sha256": batch_sha,
                "dialogue_ids_json": ids, "gradient_norm": norm, "clipped": norm > clip,
                "update_seconds": perf_counter() - start}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        row = self.history[-1]
        pending = {target: [] for target in ("q", "h")}
        for step in row["steps"]:
            pending[step["target"]].append((step["condition"], step.pop("condition_counts")))
        stats = {}
        for target, entries in pending.items():
            names = ("supported", "effective_denominator", "reference_utterances", "reference_pairs",
                     "common_utterances", "common_pairs", "loss_nonzero")
            stats[target] = {name: sum(count[name] for _, count in entries) for name in names}
            stats[target].update(updates=len(entries), loss_average=(
                sum(loss for loss, _ in entries) / len(entries) if entries else None))
        row.update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds,
                   diagnostic=None, diagnostic_seconds=0., initial_diagnostic=None, condition_by_target=stats)
        return AuditRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def diagnose(self):
        batch, model = self.diagnostic_batch, self.model
        inputs = checked_input(batch, self.device)
        speaker = inputs["speaker_ids_int"]
        labels = batch["labels"].to(self.device)
        rng = training_rng_identity(self.device)
        mode = model.training
        try:
            model.eval()
            with torch.enable_grad():
                def dense_eval():
                    out = model(**inputs)
                    return out, masked_cross_entropy(out.logits_ta, labels, out.mask)[0]

                output, ce, a = traced_forward(model, dense_eval)
                parts = {key: evidence(model, output, speaker, key) for key in ("p", "q", "h")}
                torch.testing.assert_close(sum(parts.values()) + model.classifier[0].bias, a, atol=ATOL, rtol=RTOL)
                gradients = {"hard_ce": _gradient_groups(model, ce, retain_graph=True)}
                result = {"utterance_ids": [list(ids) for ids in batch["utterance_ids"]],
                          "hard_ce": float(ce.detach()), "gradients": gradients, "targets": {},
                          "affine_max_error": float((sum(parts.values()) + model.classifier[0].bias
                                                     - a).detach().abs().max()),
                          "preactivation": {k: v[output.mask].detach().cpu().tolist() for k, v in parts.items()}}
                ids = [uid for sequence in batch["utterance_ids"] for uid in sequence]
                for target in ("q", "h"):
                    item = conditional(model, output, speaker, labels, a, target, term=parts[target])
                    gradients[target] = _gradient_groups(model, WEIGHT * item.loss, retain_graph=target == "q")
                    y = labels[item.supported].unsqueeze(1)
                    reference, full = item.reference, item.full.detach()
                    chosen = reference.scatter(1, y, -torch.inf).argmax(1, keepdim=True)
                    before = (reference.gather(1, y) - reference.gather(1, chosen)).flatten()
                    after = (full.gather(1, y) - full.gather(1, chosen)).flatten()
                    rows = []
                    for uid, yy, kk, b, f, rp, fp, value in zip(
                            (uid for uid, ok in zip(ids, item.supported[output.mask].tolist()) if ok),
                            y.flatten().tolist(), chosen.flatten().tolist(), before.tolist(), after.tolist(),
                            reference.argmax(1).tolist(), full.argmax(1).tolist(), item.by_utterance.detach().tolist()):
                        rows.append(dict(utterance_id=uid, label=yy, negative=kk, reference_margin=b,
                                         full_margin=f, reference_prediction=rp, full_prediction=fp, value=value))
                    repaired = int(((before < 0) & (after >= 0)).sum())
                    damaged = int(((before >= 0) & (after < 0)).sum())
                    correct_before = reference.argmax(1) == y.flatten()
                    correct_after = full.argmax(1) == y.flatten()
                    result["targets"][target] = {**item.counts(), "loss": float(item.loss.detach()),
                        "supported_mask": item.supported[output.mask].tolist(), "labels": labels[output.mask].tolist(),
                        "rows": rows, "repaired": repaired, "damaged": damaged, "net": repaired - damaged,
                        "reference_negative_margins": int((before < 0).sum()),
                        "full_negative_margins": int((after < 0).sum()),
                        "reference_ties": int((before == 0).sum()), "full_ties": int((after == 0).sum()),
                        "argmax_repaired": int((~correct_before & correct_after).sum()),
                        "argmax_damaged": int((correct_before & ~correct_after).sum())}
        finally:
            model.train(mode)
        if training_rng_identity(self.device) != rng:
            raise IdentityMismatch("A1 endpoint diagnostics advanced training RNG")
        return result

    def endpoint_report(self):
        return {**super().endpoint_report(), "mechanism": self.diagnose()}

    def export_deploy(self, path):
        _, digest = deployment_reload(self.model, path, save=True)
        return digest
