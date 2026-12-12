"""S00 CPU only. Reuse the complete original optimizer step, Fit, selector and E1 transaction."""
from copy import deepcopy

import torch
from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.v2_ahr.model import make_model, PRODUCT
from models.multidag_cl.deep_integrated_003.model import SEEDS
from models.multidag_cl.paper_reimplementation.config import CurriculumPartitionProfile, CurriculumScheduleProfile
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    CandidateRuntime, BATCH, TRAINING, checked_input, gradient_statistics, objectives,
)
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector
from scripts.runtime.multidag_cl_paper_reimplementation.curriculum import CurriculumRuntime
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy, seed_everything
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues, DIMS

from .spec import CALENDARS, HEAD, configuration


def synthetic(split, count):
    dataset = SyntheticDialogues(split)
    gen = torch.Generator().manual_seed(700 + int(split == "dev"))
    while len(dataset) < count:
        index = len(dataset)
        row = dataset[index % (7 if split == "train" else 2)]
        n = len(row["labels"])
        did = f"synthetic_{split}_{index}"
        dataset.items.append(dict(row, dialogue_id=did, utterance_ids=tuple(f"{did}_{j}" for j in range(n)),
                                  labels=(row["labels"] + index) % 6,
                                  **{k: torch.randn(n, d, generator=gen) for k, d in DIMS.items()}))
    return dataset


def make_runtime(arm, profile, *, synthetic_only, binding):
    if synthetic_only is not True or profile not in CALENDARS:
        raise ValueError("S00 CPU synthetic only")
    experiment = dict(configuration(arm), profile=profile, binding=binding, synthetic_only=True)
    data = {s: synthetic(s, n) for s, n in zip(("train", "dev"), CALENDARS[profile])}
    hashes = {s: state_digest({f"{i}.{k}": v for i, item in enumerate(ds)
                                for k, v in item.items() if torch.is_tensor(v)}) for s, ds in data.items()}
    identity = {"kind": "synthetic_train_dev_only", "sha256": hashes}
    if arm == "OFF":
        return CandidateRuntime(PRODUCT, data, experiment=experiment, data_identity=identity,
                                git_head=HEAD, device="cpu", synthetic=True)
    return AHRRuntime(data, experiment, identity)


class AHRRuntime(CandidateRuntime):
    def __init__(self, data, experiment, identity):
        if (experiment["synthetic_only"] is not True or set(data) != {"train", "dev"}
                or any(type(ds) is not SyntheticDialogues for ds in data.values())):
            raise ValueError("only S00 synthetic datasets")
        self.arm, self.experiment, self.device = experiment["arm"], deepcopy(experiment), torch.device("cpu")
        self.synthetic_only, self.formal_train_dev = True, False
        self.dataset_factory, self.data_identity, self.git_head = data.__getitem__, deepcopy(identity), HEAD
        self.train_label_smoothing = 0.
        seed_everything(self.device, 100)
        rng = training_rng_identity(self.device)
        self.model = make_model(self.arm)
        self.model.audit_config = {"schema": "ahr_loader_v1", "training": {"seed": 100, "curriculum": False}}
        common = {k: p.detach() for k, p in self.model.base.named_parameters()}
        self.initialization = {
            "seeds": SEEDS, "all_sha256": state_digest(common),
            "shared_sha256": state_digest({k: v for k, v in common.items() if not k.startswith("graph_core.")}),
            "graph_sha256": state_digest({k: v for k, v in common.items() if k.startswith("graph_core.")}),
            "first_update_rng": rng, "anchor_seed": self.model.anchor_seed,
            "anchor_sha256": state_digest({"anchor.weight": self.model.anchor.weight.detach()})}
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != (2328706, 2327542):
            raise ValueError("AHR count mismatch")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=TRAINING["learning_rate"],
                                           betas=tuple(TRAINING["betas"]), eps=TRAINING["eps"],
                                           weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])
        self.selector = ValidationCheckpointSelector()
        self.optimizer_steps, self.epoch, self.best_checkpoint = 0, 0, None
        self.curriculum = CurriculumRuntime.from_training_dataset(
            self.dataset("train"), split="train", bucket_count=7,
            partition_profile=CurriculumPartitionProfile.BALANCED_STABLE_CONTIGUOUS,
            schedule_profile=CurriculumScheduleProfile.OFFICIAL_ONE_BUCKET_PER_EPOCH, enabled=False)
        self.history, self._populations, self._dev_trace, self.f0_pairing = [], {}, None, None
        self.pairing = {"population": {}, "train": {}, "dev": None}
        for split, dataset in data.items():
            rows = [(row["dialogue_id"], tuple(row["utterance_ids"])) for row in dataset]
            self._populations[split] = sorted(rows)
            self.pairing["population"][split] = {"sha256": json_identity(rows), "dialogues": len(rows),
                                                 "utterances": sum(len(ids) for _, ids in rows)}
        self.steps_per_epoch = (len(data["train"]) + BATCH - 1) // BATCH
        self.diagnostic_batch = collate([self.dataset("dev")[0]])
        self.initial_diagnostics = None
        if training_rng_identity(self.device) != rng:
            raise ValueError("construction advanced RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "ahr_checkpoint_v1"}

    def diagnose(self):
        rng = training_rng_identity(self.device)
        batch = self.diagnostic_batch
        modes = {m: m.training for m in self.model.modules()}
        try:
            self.model.eval()
            with torch.random.fork_rng(devices=[]), torch.enable_grad():
                out = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                ce, _ = masked_cross_entropy(out.logits_ta, batch["labels"], out.mask)
                losses, counts = objectives(out, batch["labels"], ce)
                params = [(k.removeprefix("base."), p) for k, p in self.model.named_parameters()]
                gradients = gradient_statistics(losses, params)
                tensors = {**{"p_" + k: v for k, v in out.encoded_modalities.items()},
                           **{"e_" + k: v for k, v in out.factors.items()},
                           **out.interactions, **out.readout_components}
                # Diagnostic batch is canonical synthetic TAV and has full support.
                scale = {}
                for key, value in tensors.items():
                    xs = value.detach()[out.mask]
                    scale[key] = dict(width=xs.size(-1), utterances=len(xs), rms=float(xs.square().mean().sqrt()),
                                      mean_l2=float(xs.norm(dim=-1).mean()))
        finally:
            for module, mode in modes.items():
                module.training = mode
        if training_rng_identity(self.device) != rng:
            raise ValueError("diagnostic advanced RNG")
        return dict(gradient=gradients, scale=scale, denominators=counts, track_readout_applicable=True,
                    utterance_ids=[list(ids) for ids in batch["utterance_ids"]],
                    loss={k: float(v.detach()) for k, v in losses.items()})

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        self.model.validate_state(checkpoint["model_state_dict"])
        opt = checkpoint["optimizer_state_dict"]
        expected = self.optimizer.state_dict()["param_groups"]
        if opt["param_groups"] != expected or checkpoint["epoch_complete"] is not True:
            raise ValueError("wrong AdamW groups or incomplete epoch")
        params = list(self.model.parameters())
        if set(opt["state"]) != set(range(len(params))):
            raise ValueError("missing optimizer parameter")
        for i, p in enumerate(params):
            item = opt["state"][i]
            if (set(item) != {"step", "exp_avg", "exp_avg_sq"} or item["step"].ndim
                    or item["step"].item() != checkpoint["optimizer_steps"]
                    or any(v.shape != p.shape or v.dtype != p.dtype or not torch.isfinite(v).all()
                           for v in (item["exp_avg"], item["exp_avg_sq"]))):
                raise ValueError("invalid optimizer moment")

    def resume(self, path):
        checkpoint = super().resume(path)
        # If Last was Best, torch serialization preserved aliases with live history,
        # pairing and optimizer moments. The selected epoch must remain immutable.
        self.best_checkpoint = deepcopy(self.best_checkpoint)
        return checkpoint


def validate_tape(result, tape):
    previous = json_identity(result["initialization"]["first_update_rng"])
    pairing = result["batch_pairing"]
    if pairing["dev"]["batch_sha256"] != [b["sha256"] for b in tape["dev"]["1"]]:
        raise ValueError("Dev order mismatch")
    count = 0
    for i, row in enumerate(result["history"], 1):
        batches = tape["train"][str(i)]
        if (row["epoch"] != i or len(row["steps"]) != len(batches)
                or pairing["train"][str(i)]["batch_sha256"] != [b["sha256"] for b in batches]):
            raise ValueError("unexpected Train tape")
        for record, batch in zip(row["steps"], batches):
            count += 1
            calls = record["dropout"]
            if (record["step"] != count or record["rng_before_sha256"] != previous
                    or len(calls) != 1 or calls[0]["training"] is not True
                    or len(calls[0]["shape"]) != 3 or calls[0]["shape"][1] < 1
                    or calls[0]["shape"][::2] != [len(batch["dialogue_ids"]), 300]
                    or set(record["denominators"].values()) != {batch["valid_targets"]}
                    or record["valid_targets"] != batch["valid_targets"]):
                raise ValueError("wrong update, denominator, RNG or Dropout")
            previous = record["rng_after_sha256"]
    if count != result["optimizer_steps"] or len(result["history"]) != len(tape["train"]):
        raise ValueError("incomplete trajectory")
    return count
