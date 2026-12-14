"""The four-term objective and endpoint evidence for the native seed100 runtime."""

from copy import deepcopy
from math import isclose
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.merc_c004.model import PRIVATE_WEIGHT, make_model
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    BATCH, CandidateRuntime, checked_input, objectives, observe_dropout,
)
from scripts.runtime.multidag_cl_deep_integrated_003.spec import SEED, TRAINING
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy


def joint_objective(output, labels, hard_ce):
    losses, counts = objectives(output, labels, hard_ce)
    visible = output.availability.all(-1)
    private, count = (masked_cross_entropy(output.private_logits, labels, visible) if visible.any()
                      else (output.private_logits[visible].sum(), 0))
    weighted = PRIVATE_WEIGHT * private
    losses.update(private_ce=private, weighted_private_ce=weighted, objective=losses["objective"] + weighted)
    counts["private_ce"] = count
    return losses, counts


def signature(row):
    return [row["rng_before_sha256"], row["rng_after_sha256"], row["dropout"]]


def batch_rows(batch, output):
    rows = []
    for did, uids, labels, speakers in zip(batch["dialogue_ids"], batch["utterance_ids"],
                                          batch["labels"].tolist(), batch["speaker_ids_int"].tolist()):
        slots = {}
        for pos, (uid, speaker, label) in enumerate(zip(uids, speakers, labels)):
            rows.append({"dialogue_id": did, "utterance_id": uid, "position": pos, "speaker": speaker,
                         "slot": slots.setdefault(speaker, len(slots)), "true_label": label})
    fields = {k: value[output.mask].cpu().tolist() for k, value in output.mechanism.items()}
    for i, row in enumerate(rows):
        row["c004"] = {k: v[i] for k, v in fields.items()}
    return rows


class Runtime(CandidateRuntime):
    def __init__(self, data, *, experiment, data_identity, git_head, synthetic, reference=None, ledger=None):
        super().__init__(PRODUCT, data, experiment=experiment, data_identity=data_identity,
                         git_head=git_head, device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                         historical_pairing=reference.paired["pairing"] if reference else None)
        self.reference_rng = reference.paired["rng_chain"] if reference else None
        if reference and json_identity(self.initialization) != json_identity(reference.paired["p"]["initialization"]):
            raise ValueError("V1 initialization or first-update RNG differs")
        native = self.model
        if experiment.get("enabled") is not True:
            raise ValueError("the C004-Y11 training runtime requires an enabled configuration")
        self.model = make_model(enabled=experiment["enabled"], native=native)
        self.model.audit_config = native.audit_config
        if ([id(p) for p in self.model.parameters()] != [id(p) for p in self.optimizer.param_groups[0]["params"]]
                or list(dict(self.model.named_parameters())) != list(dict(native.named_parameters()))
                or training_rng_identity(self.device) != self.initialization["first_update_rng"]):
            raise ValueError("C004 changed the optimizer parameter order or initialization RNG")
        self.diagnostic_batch = collate([self.dataset("train")[0]])
        self.ledger = ledger
        self.deadline = None
        self._endpoint_rows = None

    def update_objective(self, batch, *, match_rng=True):
        before = json_identity(training_rng_identity(self.device))
        with observe_dropout(self.model.classifier[4]) as calls:
            output, hard_ce = self.forward_batch(batch, split="train")
        losses, counts = joint_objective(output, batch["labels"].to(self.device), hard_ce)
        after = json_identity(training_rng_identity(self.device))
        receipt = [before, after, calls]
        if (calls != [{"shape": [*output.mask.shape, 300], "training": True}]
                or match_rng and self.reference_rng is not None
                and receipt != self.reference_rng[self.optimizer_steps]
                or not self.synthetic_only and len(set(counts.values())) != 1):
            raise ValueError("C004 dropout, historical RNG or objective denominators differ")
        if not all(torch.isfinite(loss) for loss in losses.values()):
            raise ValueError("nonfinite C004 objective")
        return losses, counts, receipt

    def train_step(self, batch):
        # CandidateRuntime hard-codes L0. Only the update body is specialized.
        start = perf_counter()
        if self.deadline is not None and start >= self.deadline:
            raise ValueError("user-approved GPU budget exhausted")
        if self.optimizer_steps == 0:
            self.initial_diagnostics = self.diagnose()
        self.optimizer.zero_grad(set_to_none=True)
        losses, counts, (before, after, calls) = self.update_objective(batch)
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        if self.ledger is not None:
            write_json_atomic(self.ledger, {"recipe": json_identity(self.experiment), "step": self.optimizer_steps + 1})
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{key: float(value.detach()) for key, value in losses.items()}, "gradient_norm": norm,
                "clipped": norm > clip, "dropout": calls, "rng_before_sha256": before,
                "rng_after_sha256": after, "update_seconds": perf_counter() - start}

    def diagnose(self):
        batch = self.diagnostic_batch
        rng, training = training_rng_identity(self.device), self.model.training
        try:
            self.model.eval()
            with torch.enable_grad():
                output = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                labels = batch["labels"].to(self.device)
                ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
                losses, counts = joint_objective(output, labels, ce)
                keys = ("hard_ce", "weighted_text_ce", "weighted_extra_ce", "weighted_private_ce")
                gradient = {}
                for key in keys:
                    values = [g for g in torch.autograd.grad(losses[key], tuple(self.model.parameters()),
                                                            retain_graph=key != keys[-1], allow_unused=True)
                              if g is not None]
                    norm = torch.stack([g.detach().square().sum() for g in values]).sum().sqrt()
                    gradient[key] = {"norm": float(norm), "parameter_tensors": len(values)}
        finally:
            self.model.train(training)
        if training_rng_identity(self.device) != rng:
            raise ValueError("gradient diagnostics changed training RNG")
        return {"population": "Train", "utterance_ids": [list(ids) for ids in batch["utterance_ids"]],
                "gradient": gradient, "denominators": counts, "loss": {k: float(v.detach()) for k, v in losses.items()}}

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        self.model.set_extra_state(checkpoint["model_state_dict"].get("_extra_state"))
        previous = json_identity(self.initialization["first_update_rng"])
        for epoch in checkpoint["history"]:
            for row in epoch["steps"]:
                before, after, _ = signature(row)
                if (before != previous or self.reference_rng is not None
                        and signature(row) != self.reference_rng[row["step"] - 1]):
                    raise ValueError("checkpoint RNG chain differs")
                expected = row["hard_ce"] + row["weighted_text_ce"] + row["weighted_extra_ce"]
                if (set(row["denominators"]) != {"hard_ce", "text_ce", "extra_ce", "private_ce"}
                        or not isclose(row["weighted_private_ce"], PRIVATE_WEIGHT * row["private_ce"], rel_tol=1e-6)
                        or not isclose(row["objective"], expected + row["weighted_private_ce"], rel_tol=1e-6)):
                    raise ValueError("checkpoint private or total objective differs")
                previous = after

    def resume(self, path):
        checkpoint = super().resume(path)
        self.best_checkpoint = deepcopy(self.best_checkpoint)
        return checkpoint

    def forward_batch(self, batch, *, split, active_modalities=None):
        output, ce = super().forward_batch(batch, split=split, active_modalities=active_modalities)
        if self._endpoint_rows is not None:
            self._endpoint_rows.extend(batch_rows(batch, output))
        return output, ce

    def endpoint_population(self, batches=None):
        self._endpoint_rows = []
        self.model.export_mechanism = True
        try:
            report = self.evaluate(batches, include_predictions=True, prediction_details=True)
            details = self._endpoint_rows
        finally:
            self._endpoint_rows = None
            self.model.export_mechanism = False
        predictions = report["predictions"]
        keys = ("utterance_id", "dialogue_id", "true_label")
        if (len(predictions) != len(details)
                or any(tuple(row[k] for k in keys) != tuple(extra[k] for k in keys)
                       for row, extra in zip(predictions, details))):
            raise ValueError("endpoint mechanism rows differ from the evaluator keys")
        for row, extra in zip(predictions, details):
            row.update(extra)
        return report

    def endpoint_report(self):
        rng = training_rng_identity(self.device)
        report = self.endpoint_population()
        fit = torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=BATCH, collate_fn=collate,
                                          num_workers=0, generator=torch.Generator().manual_seed(SEED))
        fit_report = self.endpoint_population(fit)
        if training_rng_identity(self.device) != rng:
            raise ValueError("endpoint evidence collection changed training RNG")
        return {**report, "fit_predictions": fit_report["predictions"], "fit_metrics": fit_report["metrics"]}
