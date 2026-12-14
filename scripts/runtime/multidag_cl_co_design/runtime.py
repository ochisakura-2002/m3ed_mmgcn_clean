"""R03-style objective adaptation with the native epoch and checkpoint transaction."""

from collections import Counter
from copy import deepcopy
from math import isclose, isfinite
from time import perf_counter

import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.co_design.model import (
    LAMBDA, MODES, CoDesign, correction, dense_current, edge_values, pair_gate,
)
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    CandidateRuntime, objectives, observe_dropout,
)
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import TrainDevRuntime
from scripts.runtime.multidag_cl_v2_r03.objective import deterministic_classifier, representations

UPDATES = 210
TARGETS = 4830
HISTORY_TARGETS = 4730


def train_population(dataset, *, formal):
    if dataset.split != "train":
        raise ValueError("direction weights require the certified Train split")
    dialogues, seen = {}, set()
    for sample in dataset:
        did, ids, speakers, labels = batch_identity(sample)
        if (sample["split"] != "train" or did in dialogues or not ids or len(ids) != len(speakers)
                or len(ids) != len(labels) or len(set(speakers)) > 2 or len(set(ids)) != len(ids)
                or seen.intersection(ids) or any(y not in range(6) for y in labels)):
            raise ValueError("invalid Train utterance/label identity")
        dialogues[did] = (did, ids, speakers, labels)
        seen.update(ids)
    counts = Counter(y for _, _, _, labels in dialogues.values() for y in labels[1:])
    n, q = len(seen), sum(counts.values())
    if set(counts) != set(range(6)) or (formal and (n, q, len(dialogues)) != (TARGETS, HISTORY_TARGETS, 100)):
        raise ValueError("Train strict history has missing class support or the wrong population")
    by_class = [counts[i] for i in range(6)]
    return dialogues, {"targets": n, "strict_targets": q, "class_counts": by_class,
                       "weights": [q / (6 * count) for count in by_class],
                       "train_keys_labels_sha256": json_identity(list(dialogues.values()))}


def batch_identity(sample):
    return (sample["dialogue_id"], tuple(sample["utterance_ids"]),
            tuple(sample["speaker_ids_int"].tolist()), tuple(sample["labels"].tolist()))


def directional_terms(classifier, current, history, labels, mode):
    u = deterministic_classifier(classifier, current.detach(), stop_parameters=True)
    v = deterministic_classifier(classifier, current.detach() + history, stop_parameters=True)
    z = u + correction(v - u, pair_gate(u), mode)
    all_classes = torch.arange(5, device=labels.device)
    competitors = all_classes + (all_classes >= labels[:, None])
    return F.softplus(z.gather(1, competitors) - z.gather(1, labels[:, None]))


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, arm, recipe, data_identity, git_head, synthetic, reference=None,
                 ledger=None):
        if arm not in MODES or not synthetic and (arm == "OFF" or reference is None):
            raise ValueError("formal arms require their active recipe and certified V1")
        super().__init__(PRODUCT, datasets, experiment=recipe, data_identity=data_identity, git_head=git_head,
                         device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                         historical_pairing=reference.paired["pairing"] if reference else None)
        self.mode = arm
        self.readout_mode, self.risk_mode = MODES[arm]
        self.reference_rng = reference.paired["rng_chain"] if reference else None
        self.ledger = ledger
        self.deadline = None
        if reference and json_identity(self.initialization) != json_identity(reference.paired["p"]["initialization"]):
            raise ValueError("V1 initialization or first-update RNG differs")
        if arm != "OFF":
            self.dialogues, self.support = train_population(datasets["train"], formal=not synthetic)
            if recipe["arm"] != arm or recipe["train_support"] != self.support:
                raise ValueError("arm recipe differs from live Train support")
            native = self.model
            self.model = CoDesign(native, recipe)
            self.model.audit_config = native.audit_config
            if [id(p) for p in self.model.parameters()] != [id(p) for p in self.optimizer.param_groups[0]["params"]]:
                raise ValueError("the candidate changed parameter/optimizer identity")
            weights = self.support["weights"] if self.risk_mode == "balanced" else [1.] * 6
            self.weights = torch.tensor(weights, device=self.device, dtype=torch.float32)

    def compute_update(self, batch, *, resource_probe=False):
        index = self.optimizer_steps
        if index >= UPDATES:
            raise ValueError("registered update budget exhausted")
        before = json_identity(training_rng_identity(self.device))
        with observe_dropout(self.model.classifier[4]) as calls:
            output, hard_ce = self.forward_batch(batch, split="train")
        after = json_identity(training_rng_identity(self.device))
        if (calls != [{"shape": [*output.mask.shape, 300], "training": True}]
                or not resource_probe and self.reference_rng is not None
                and [before, after, calls] != self.reference_rng[index]):
            raise ValueError("classifier dropout or RNG differs from V1")
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(output, labels, hard_ce)
        q = output.mask & output.adjacency.any(-1)
        expected_q = output.mask & (torch.arange(q.size(1), device=self.device)[None, :] > 0)
        if not torch.equal(q, expected_q):
            raise ValueError("strict history support differs from the causal prefix")
        observed = [(did, tuple(ids), tuple(batch["speaker_ids_int"][i, :len(ids)].tolist()),
                     tuple(batch["labels"][i, :len(ids)].tolist()))
                    for i, (did, ids) in enumerate(zip(batch["dialogue_ids"], batch["utterance_ids"]))]
        if (any(self.dialogues.get(row[0]) != row for row in observed)
                or self.formal_train_dev and len(set(counts.values())) != 1):
            raise ValueError("Train utterance/label or native loss denominator mismatch")
        stats = {"support": int(q.sum()), "class_counts": torch.bincount(labels[q], minlength=6).tolist()}
        history = None
        if self.risk_mode != "off":
            risk = hard_ce.new_zeros(())
            if stats["support"]:
                current, same, other = representations(self.model, output, batch["speaker_ids_int"].to(self.device))
                history = (same + other)[q]
                history.retain_grad()
                terms = directional_terms(self.model.classifier, current[q], history, labels[q], self.readout_mode)
                risk = (terms * self.weights[labels[q], None]).sum() / (5 * counts["hard_ce"])
                losses["objective"] = losses["objective"] + LAMBDA * risk
            losses.update(direction_risk=risk, weighted_direction_risk=LAMBDA * risk)
        if json_identity(training_rng_identity(self.device)) != after or not all(bool(torch.isfinite(x)) for x in losses.values()):
            raise ValueError("auxiliary path advanced RNG or produced nonfinite loss")
        return losses, counts, stats, history, [before, after, calls]

    def train_step(self, batch):
        if self.mode == "OFF":
            return super().train_step(batch)
        start = perf_counter()
        if self.deadline is not None and start >= self.deadline:
            raise ValueError("user-approved GPU time exhausted before an optimizer update")
        self.optimizer.zero_grad(set_to_none=True)
        losses, counts, stats, history, (before, after, calls) = self.compute_update(batch)
        losses["objective"].backward()
        stats["weighted_history_gradient_norm"] = float(history.grad.norm()) if history is not None else 0.
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        record = {"step": self.optimizer_steps + 1, "valid_targets": counts["hard_ce"], "denominators": counts,
                  **{key: float(value.detach()) for key, value in losses.items()}, "direction": stats,
                  "gradient_norm": norm, "clipped": norm > clip, "dropout": calls,
                  "rng_before_sha256": before, "rng_after_sha256": after}
        self.validate_update(record)
        if self.ledger is not None:
            # If the process dies after this atomic write, never replay this step.
            write_json_atomic(self.ledger, {"recipe": json_identity(self.experiment), "step": record["step"]})
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if json_identity(training_rng_identity(self.device)) != after:
            raise ValueError("backward or optimizer advanced V1 RNG")
        self.optimizer_steps += 1
        return {**record, "update_seconds": perf_counter() - start}

    def validate_update(self, row):
        expected = row["hard_ce"] + .1 * row["text_ce"] + .1 * row["extra_ce"]
        direction = row["direction"]
        risk_fields = {"direction_risk", "weighted_direction_risk"}
        if (len(direction["class_counts"]) != 6 or sum(direction["class_counts"]) != direction["support"]
                or not 0 <= direction["support"] <= row["valid_targets"]
                or not isfinite(direction["weighted_history_gradient_norm"])):
            raise ValueError("invalid strict history update receipt")
        if self.risk_mode == "off":
            if risk_fields.intersection(row):
                raise ValueError("OFF auxiliary unexpectedly contributed a loss")
        else:
            weighted = row["weighted_direction_risk"]
            if (row["direction_risk"] < 0 or not isclose(weighted, LAMBDA * row["direction_risk"], abs_tol=1e-7)
                    or not direction["support"] and (weighted or direction["weighted_history_gradient_norm"])):
                raise ValueError("invalid direction risk receipt")
            expected += weighted
        if not isclose(expected, row["objective"], rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError("logged losses do not reproduce the objective")

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        if self.mode == "OFF":
            return super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds)
        return TrainDevRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        self.model.set_extra_state(checkpoint["model_state_dict"].get("_extra_state"))
        if self.mode == "OFF":
            return
        previous = json_identity(self.initialization["first_update_rng"])
        for epoch in checkpoint["history"]:
            rows = epoch["steps"]
            totals = [sum(row["direction"]["class_counts"][i] for row in rows) for i in range(6)]
            if totals != self.support["class_counts"]:
                raise ValueError("epoch strict-history label counts differ from Train")
            for row in rows:
                self.validate_update(row)
                signature = [row["rng_before_sha256"], row["rng_after_sha256"], row["dropout"]]
                if (signature[0] != previous or self.reference_rng is not None
                        and signature != self.reference_rng[row["step"] - 1]):
                    raise ValueError("checkpoint RNG chain differs")
                previous = signature[1]

    def resume(self, path):
        checkpoint = super().resume(path)
        self.best_checkpoint = deepcopy(self.best_checkpoint)
        return checkpoint

    @torch.no_grad()
    def endpoint_report(self):
        report = super().endpoint_report()
        if self.mode == "OFF":
            return report
        rng = training_rng_identity(self.device)
        rows = iter(report["predictions"])
        was_training = self.model.training
        try:
            for batch in self.loader("dev", epoch=1):
                output, _ = self.forward_batch(batch, split="dev")
                classifier = self.model.classifier
                c = dense_current(self.model.graph_core, output.h_ta)
                u = deterministic_classifier(classifier, c)
                v = deterministic_classifier(classifier, output.h_ta)
                g = pair_gate(u)
                q = output.adjacency.any(-1)
                r = correction(v - u, g, self.readout_mode).masked_fill(~q[..., None], 0.)
                expected = v if self.readout_mode == "native" else torch.where(q[..., None], u + r, v)
                torch.testing.assert_close(expected[output.mask], output.logits_ta[output.mask], rtol=0, atol=0)
                ids = [(did, uid) for did, utterances in zip(batch["dialogue_ids"], batch["utterance_ids"]) for uid in utterances]
                views = {"u": u, "v": v, "g": edge_values(g), "r": r, "q": q}
                if self.mode == "AB":
                    views["fixed_s_logits"] = torch.where(q[..., None], u + correction(v - u, g, "scalar"), v)
                for key, *values in zip(ids, *(value[output.mask].cpu().tolist() for value in views.values())):
                    row = next(rows)
                    if key != (row["dialogue_id"], row["utterance_id"]):
                        raise ValueError("readout evidence is misaligned with the Dev predictions")
                    row.update(zip(views, values))
            fit = torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=TRAINING["batch_size"],
                                              collate_fn=collate, num_workers=0,
                                              generator=torch.Generator().manual_seed(TRAINING["seed"]))
            report["fit_predictions"] = []
            for batch in fit:
                output, _ = self.forward_batch(batch, split="dev")
                logits = iter(output.logits_ta[output.mask].cpu().tolist())
                for did, ids in zip(batch["dialogue_ids"], batch["utterance_ids"]):
                    _, train_ids, speakers, labels = self.dialogues[did]
                    if tuple(ids) != train_ids:
                        raise ValueError("Fit prediction keys differ from certified Train")
                    report["fit_predictions"].extend(
                        {"dialogue_id": did, "utterance_id": uid, "position": i, "speaker": speaker,
                         "true_label": label, "logits": next(logits)}
                        for i, (uid, speaker, label) in enumerate(zip(ids, speakers, labels)))
        finally:
            self.model.train(was_training)
        if next(rows, None) is not None or training_rng_identity(self.device) != rng:
            raise ValueError("readout export changed the Dev population or RNG")
        return report
