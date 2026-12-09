"""Candidate-specific training objective on the frozen Train/Dev lifecycle."""

from copy import deepcopy
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import BLOCKS, PRODUCT, SEEDS, DeepIntegrated003
from models.experimental.v2_r01_r.model import ADDED_SEED, ARM, PARAMETERS, V2R01R
from models.multidag_cl.paper_reimplementation.config import CurriculumPartitionProfile, CurriculumScheduleProfile
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import (
    ValidationCheckpointSelector, load_checkpoint, save_checkpoint_atomic,
)
from scripts.runtime.multidag_cl_paper_reimplementation.curriculum import CurriculumRuntime
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import (
    TrainDevRuntime, cpu_snapshot, masked_cross_entropy, seed_everything,
)

from .spec import AUXILIARY, STEPS, TRAINING, UPDATES


def auxiliary_weights(completed_updates):
    ramp = min(1, max(0, (completed_updates - AUXILIARY["start_completed_updates"]) / AUXILIARY["taper_updates"]))
    return (AUXILIARY["unimodal_initial"] - AUXILIARY["unimodal_reduction"] * ramp,
            AUXILIARY["current_initial"] * (1 - ramp))


def objectives(model, output, labels, main_ce, completed_updates):
    uni_weight, current_weight = auxiliary_weights(completed_updates)
    losses, counts = {"hard_ce": main_ce}, {"hard_ce": int(output.mask.sum())}
    for i, m in enumerate(BLOCKS):
        mask = output.current.availability[..., i]
        logits = output.current.unimodal_logits[m]
        key = m.lower() + "_ce"
        losses[key], counts[key] = (masked_cross_entropy(logits, labels, mask) if mask.any()
                                   else (logits[mask].sum(), 0))
    losses["uni_ce"] = sum(losses[m.lower() + "_ce"] for m in BLOCKS) / len(BLOCKS)
    losses["current_ce"], counts["current_ce"] = None, 0
    losses["objective"] = main_ce + uni_weight * losses["uni_ce"]
    if current_weight > 0:
        mask = output.current.availability.any(-1)
        current_logits = model.classify(output.current_affine[mask], main=False)
        if mask.any():
            current, count = masked_cross_entropy(current_logits, labels[mask], mask[mask])
        else:
            current, count = current_logits.sum(), 0
        losses["current_ce"], counts["current_ce"] = current, count
        losses["objective"] = losses["objective"] + current_weight * current
    return losses, counts, {"uni_weight": uni_weight, "current_weight": current_weight}


def _v1_initialization(rng):
    v1 = DeepIntegrated003(PRODUCT)
    tensors = {key: value.detach().cpu() for key, value in v1.named_parameters()}
    return {"seeds": SEEDS, "all_sha256": state_digest(tensors), "first_update_rng": rng,
            "graph_sha256": state_digest({k: v for k, v in tensors.items() if k.startswith("graph_core.")}),
            "shared_sha256": state_digest({k: v for k, v in tensors.items() if not k.startswith("graph_core.")})}


class Runtime(CandidateRuntime):
    """Reuse CandidateRuntime sampling, evaluator, Fit, endpoint and resume contracts."""

    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, reference=None):
        if type(synthetic) is not bool or set(datasets) != {"train", "dev"} or (synthetic == (reference is not None)):
            raise ValueError("select CPU synthetic or a certified formal Train/Dev reference")
        self.device = torch.device("cpu" if synthetic else "cuda:0")
        self.arm, self.experiment = ARM, deepcopy(experiment)
        self.synthetic_only, self.formal_train_dev = synthetic, not synthetic
        self.dataset_factory, self.data_identity, self.git_head = datasets.__getitem__, deepcopy(data_identity), git_head
        self.train_label_smoothing = 0.0
        seed_everything(self.device, TRAINING["seed"])
        rng = training_rng_identity(self.device)
        self.model = V2R01R().to(self.device)
        self.model.audit_config = {"schema": "v2_r01_r_loader_v1", "training": deepcopy(TRAINING)}
        self.initialization = {"all_sha256": state_digest(cpu_snapshot(dict(self.model.named_parameters()))),
                               "v1": _v1_initialization(rng), "added_seed": ADDED_SEED}
        self.parameter_count = sum(param.numel() for param in self.model.parameters())
        self.deployment_parameter_count = self.parameter_count
        if self.parameter_count != PARAMETERS:
            raise ValueError("unexpected V2-R01-R train/deploy parameter count")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=TRAINING["learning_rate"], betas=tuple(TRAINING["betas"]),
            eps=TRAINING["eps"], weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])
        self.selector = ValidationCheckpointSelector()
        self.optimizer_steps, self.epoch, self.best_checkpoint = 0, 0, None
        self.curriculum = CurriculumRuntime.from_training_dataset(
            self.dataset("train"), split="train", bucket_count=7,
            partition_profile=CurriculumPartitionProfile.BALANCED_STABLE_CONTIGUOUS,
            schedule_profile=CurriculumScheduleProfile.OFFICIAL_ONE_BUCKET_PER_EPOCH, enabled=False)
        self.history, self._populations, populations = [], {}, {}
        for split in ("train", "dev"):
            records = [(sample["dialogue_id"], tuple(sample["utterance_ids"])) for sample in self.dataset(split)]
            self._populations[split] = sorted(records)
            populations[split] = {"sha256": json_identity(records), "dialogues": len(records),
                                  "utterances": sum(len(ids) for _, ids in records)}
        self.pairing = {"population": populations, "train": {}, "dev": None}
        self.steps_per_epoch = (len(datasets["train"]) + TRAINING["batch_size"] - 1) // TRAINING["batch_size"]
        # The inherited field is called f0_pairing. This run actually matches P.
        self.f0_pairing, self.reference_rng = None, None
        if reference is not None:
            self.f0_pairing = deepcopy(reference.paired["pairing"])
            self.reference_rng = reference.paired["rng_chain"]
            if (self.f0_pairing["population"] != populations or self.steps_per_epoch != STEPS
                    or json_identity(self.initialization["v1"]) != json_identity(reference.paired["p"]["initialization"])):
                raise ValueError("V2-R01-R population, budget or fresh V1 initialization differs from history")
        if training_rng_identity(self.device) != rng:
            raise ValueError("runtime construction changed the training RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "multidag_cl_v2_r01_r_checkpoint_v1"}

    def train_step(self, batch):
        if self.optimizer_steps >= UPDATES:
            raise ValueError("candidate training budget is exhausted")
        start = perf_counter()
        rng_before = json_identity(training_rng_identity(self.device))
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.dropout) as calls:
            output, main_ce = self.forward_batch(batch, split="train")
        losses, counts, weights = objectives(self.model, output, batch["labels"].to(self.device),
                                             main_ce, self.optimizer_steps)
        rng_after = json_identity(training_rng_identity(self.device))
        if calls != [{"shape": [*output.mask.shape, 300], "training": True}]:
            raise ValueError("expected exactly one main-path dropout")
        if self.reference_rng is not None and [rng_before, rng_after, calls] != self.reference_rng[self.optimizer_steps]:
            raise ValueError("candidate dropout/RNG differs from the V1 seed100 tape")
        if not all(value is None or torch.isfinite(value) for value in losses.values()):
            raise ValueError("nonfinite V2-R01-R objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{key: None if value is None else float(value.detach()) for key, value in losses.items()},
                **weights, "gradient_norm": norm, "clipped": norm > clip, "dropout": calls,
                "rng_before_sha256": rng_before, "rng_after_sha256": rng_after, "seconds": perf_counter() - start}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds)
        return TrainDevRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        for row in checkpoint["history"]:
            for step in row["steps"]:
                index = step["step"] - 1
                if (step["uni_weight"], step["current_weight"]) != auxiliary_weights(index):
                    raise ValueError("checkpoint contains a different auxiliary schedule")
                if self.reference_rng is not None and [step["rng_before_sha256"], step["rng_after_sha256"],
                                                       step["dropout"]] != self.reference_rng[index]:
                    raise ValueError("checkpoint dropout/RNG differs from the V1 tape")

    def export_deploy(self, path):
        state = cpu_snapshot(self.model.state_dict())
        save_checkpoint_atomic(path, state)
        deployed = V2R01R().eval()
        deployed.load_state_dict(load_checkpoint(path, torch.device("cpu")), strict=True)
        return state
