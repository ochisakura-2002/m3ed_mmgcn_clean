"""Seed-aware initialization and tape binding for the frozen training runtime."""

from copy import deepcopy

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.paper_reimplementation.config import CurriculumPartitionProfile, CurriculumScheduleProfile
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS, TRAINING
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector
from scripts.runtime.multidag_cl_paper_reimplementation.curriculum import CurriculumRuntime
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from .model import SeededTrack, streams

BATCH = TRAINING["batch_size"]


def batch_record(batches, dialogues):
    order = [(did, dialogues[did]) for batch in batches for did in batch["dialogue_ids"]]
    digests = [batch["sha256"] for batch in batches]
    return {"dialogue_order_sha256": json_identity(order), "batch_sha256": digests,
            "batch_sequence_sha256": json_identity(digests)}


class PairedRuntime(CandidateRuntime):
    def __init__(self, arm, datasets, *, seed, experiment, data_identity, git_head, synthetic, tape=None):
        if (set(datasets) != {"train", "dev"} or type(synthetic) is not bool
                or experiment.get("seed") != seed):
            raise ValueError("invalid paired Train/Dev runtime identity")
        self.seed, self.arm, self.experiment = seed, arm, deepcopy(experiment)
        self.device = torch.device("cpu" if synthetic else "cuda:0")
        self.synthetic_only, self.formal_train_dev = synthetic, not synthetic
        self.dataset_factory, self.data_identity = datasets.__getitem__, deepcopy(data_identity)
        self.git_head, self.train_label_smoothing = git_head, 0.0
        seed_everything(self.device, seed)
        rng = training_rng_identity(self.device)
        self.model = SeededTrack(arm, seed=seed).to(self.device)
        self.model.audit_config = {"schema": "deep_integrated_003_paired_loader_v1",
                                   "training": {"seed": seed, "curriculum": False}}
        tensors = {name: tensor.detach().cpu() for name, tensor in self.model.named_parameters()}
        self.initialization = {"seeds": streams(seed), "all_sha256": state_digest(tensors),
                               "first_update_rng": rng, "fit_seed": seed, "diagnostic_seed": seed * 100000 + 307}
        self.parameter_count = sum(p.numel() for p in tensors.values())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS[arm]:
            raise ValueError("paired parameter enumeration differs from DESIGN_003")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=TRAINING["learning_rate"], betas=tuple(TRAINING["betas"]),
            eps=TRAINING["eps"], weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])
        self.selector, self.optimizer_steps, self.epoch, self.best_checkpoint = ValidationCheckpointSelector(), 0, 0, None
        self.curriculum = CurriculumRuntime.from_training_dataset(
            self.dataset("train"), split="train", bucket_count=7,
            partition_profile=CurriculumPartitionProfile.BALANCED_STABLE_CONTIGUOUS,
            schedule_profile=CurriculumScheduleProfile.OFFICIAL_ONE_BUCKET_PER_EPOCH, enabled=False)
        self.history, self._populations, self._dev_trace = [], {}, None
        populations, dialogues = {}, {}
        for split in ("train", "dev"):
            examples = [(row["dialogue_id"], tuple(row["utterance_ids"])) for row in self.dataset(split)]
            self._populations[split] = sorted(examples)
            dialogues[split] = dict(examples)
            populations[split] = {"sha256": json_identity(examples), "dialogues": len(examples),
                                  "utterances": sum(len(ids) for _, ids in examples)}
        self.pairing = {"population": populations, "train": {}, "dev": None}
        self.f0_pairing = None
        if tape is not None:
            # CandidateRuntime uses this field as an order contract. No F0 RNG is inherited.
            self.f0_pairing = {"population": populations, "dev": batch_record(tape["dev"]["1"], dialogues["dev"]),
                               "train": {e: batch_record(batches, dialogues["train"])
                                         for e, batches in tape["train"].items()}}
        self.steps_per_epoch = (len(datasets["train"]) + BATCH - 1) // BATCH
        self.diagnostic_batch = collate([self.dataset("dev")[0]])
        self.initial_diagnostics = None
        if training_rng_identity(self.device) != rng:
            raise ValueError("runtime construction advanced the paired training RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "deep_integrated_003_paired_checkpoint_v1",
                "sampler_binding_sha256": json_identity(self.f0_pairing)}

    def fit_metrics(self):
        self.dev_seconds = self.last_eval_seconds
        loader = torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=BATCH, collate_fn=collate,
                                             num_workers=0, generator=torch.Generator().manual_seed(self.seed))
        return self.evaluate(loader)["metrics"]

    def diagnose(self):
        devices = [self.device.index] if self.device.type == "cuda" else []
        seed = self.initialization["diagnostic_seed"]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            return super().diagnose()

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        improved = super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        if epoch_complete:
            write_json_atomic(directory.parent / "progress.json", {"seed": self.seed, "arm": self.arm,
                              "epoch": epoch, "updates": self.optimizer_steps, "best_epoch": self.selector.best.epoch})
        return improved
