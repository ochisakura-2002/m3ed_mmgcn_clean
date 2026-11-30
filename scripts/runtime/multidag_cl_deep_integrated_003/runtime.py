"""Candidate construction and objectives with the existing TAV evaluation and E1 transactions."""

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.deep_integrated_003.model import ARMS, BLOCKS, SEEDS, WIDE, DeepIntegrated003
from models.multidag_cl.paper_reimplementation.config import CurriculumPartitionProfile, CurriculumScheduleProfile
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import FusionAuditRuntime, state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.budget import identity_collate
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import (
    ValidationCheckpointSelector, load_checkpoint, save_checkpoint_atomic,
)
from scripts.runtime.multidag_cl_paper_reimplementation.curriculum import CurriculumRuntime
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy, seed_everything
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime, MODEL_INPUTS

from .spec import ENDPOINT, PARAMETERS, SEED, TRAINING

BATCH = TRAINING["batch_size"]


def objectives(output, labels, main_ce):
    losses = {"hard_ce": main_ce, "objective": main_ce}
    counts = {"hard_ce": int(output.mask.sum())}
    masks = {"T": output.availability[..., 2], "AV": output.availability[..., :2].all(-1)}
    for name, logits in output.auxiliary.items():
        mask = masks[name]
        loss, count = (masked_cross_entropy(logits, labels, mask) if mask.any()
                       else (logits[mask].sum(), 0))
        weight = TRAINING["auxiliary_weights"][name]
        key = "text_ce" if name == "T" else "extra_ce"
        losses.update({key: loss, f"weighted_{key}": weight * loss})
        counts[key] = count
        losses["objective"] = losses["objective"] + weight * loss
    return losses, counts


def checked_input(batch, device):
    return {key: batch[key].to(device) for key in MODEL_INPUTS}


def gradient_statistics(losses, named_parameters):
    names, parameters = zip(*named_parameters)
    keys = [key for key in ("hard_ce", "weighted_text_ce", "weighted_extra_ce") if key in losses]
    gradients = [torch.autograd.grad(losses[key], parameters, retain_graph=i + 1 < len(keys), allow_unused=True)
                 for i, key in enumerate(keys)]
    groups = defaultdict(list)
    for name, *values in zip(names, *gradients):
        parts = name.split(".")
        group = ".".join(parts[:2]) if parts[0] in ("encoders", "paper_encoder", "auxiliary_heads") else parts[0]
        groups[group].append(values)
        groups["all"].append(values)
    result = {}
    for group, rows in groups.items():
        norms = [sum(float(g.square().sum()) for g in column if g is not None) ** 0.5 for column in zip(*rows)]
        report = {key: {"norm": norms[i], "tensors": sum(row[i] is not None for row in rows)}
                  for i, key in enumerate(keys)}
        for i, left in enumerate(keys):
            for j, right in enumerate(keys[i + 1:], i + 1):
                dot = sum(float((row[i] * row[j]).sum()) for row in rows
                          if row[i] is not None and row[j] is not None)
                normalization = norms[i] * norms[j]
                report[f"cosine_{left}_{right}"] = dot / normalization if normalization else None
        result[group] = report
    return result


@contextmanager
def observe_dropout(layer):
    calls = []
    handle = layer.register_forward_hook(
        lambda module, args, output: calls.append({"shape": list(args[0].shape), "training": module.training}))
    try:
        yield calls
    finally:
        handle.remove()


class CandidateRuntime(FusionAuditRuntime):
    """Use the frozen methods through their field contract, with an independent constructor."""

    def __init__(self, arm, datasets, *, experiment, data_identity, git_head, device="cpu",
                 synthetic=False, historical_pairing=None):
        self.device = torch.device(device)
        if (arm not in ARMS or set(datasets) != {"train", "dev"} or type(synthetic) is not bool
                or self.device.type != ("cpu" if synthetic else "cuda")
                or not synthetic and historical_pairing is None):
            raise ValueError("candidate runtime requires explicit CPU synthetic or certified CUDA Train/Dev")
        self.arm, self.experiment = arm, deepcopy(experiment)
        self.synthetic_only, self.formal_train_dev = synthetic, not synthetic
        self.dataset_factory, self.data_identity, self.git_head = datasets.__getitem__, deepcopy(data_identity), git_head
        self.train_label_smoothing = 0.0
        seed_everything(self.device, SEED)
        rng = training_rng_identity(self.device)
        self.model = DeepIntegrated003(arm).to(self.device)
        self.model.audit_config = {"schema": "deep_integrated_003_loader_v1",
                                   "training": {"seed": SEED, "curriculum": False}}
        tensors = {name: tensor.detach().cpu() for name, tensor in self.model.named_parameters()}
        self.initialization = {
            "seeds": SEEDS, "all_sha256": state_digest(tensors),
            "shared_sha256": state_digest({k: v for k, v in tensors.items() if not k.startswith("graph_core.")}),
            "graph_sha256": state_digest({k: v for k, v in tensors.items() if k.startswith("graph_core.")}),
            "first_update_rng": rng,
        }
        self.parameter_count = sum(p.numel() for p in tensors.values())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS[arm]:
            raise ValueError("DESIGN_003 parameter enumeration differs from the registered counts")
        recipe = TRAINING
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=recipe["learning_rate"],
                                          betas=tuple(recipe["betas"]), eps=recipe["eps"],
                                          weight_decay=recipe["weight_decay"], foreach=recipe["foreach"])
        self.selector = ValidationCheckpointSelector()
        self.optimizer_steps, self.epoch, self.best_checkpoint = 0, 0, None
        self.curriculum = CurriculumRuntime.from_training_dataset(
            self.dataset("train"), split="train", bucket_count=7,
            partition_profile=CurriculumPartitionProfile.BALANCED_STABLE_CONTIGUOUS,
            schedule_profile=CurriculumScheduleProfile.OFFICIAL_ONE_BUCKET_PER_EPOCH, enabled=False)
        self.history = []
        self._populations, self._dev_trace, populations = {}, None, {}
        for split in ("train", "dev"):
            examples = [(sample["dialogue_id"], tuple(sample["utterance_ids"])) for sample in self.dataset(split)]
            self._populations[split] = sorted(examples)
            populations[split] = {"sha256": json_identity(examples), "dialogues": len(examples),
                                  "utterances": sum(len(ids) for _, ids in examples)}
        self.pairing = {"population": populations, "train": {}, "dev": None}
        self.f0_pairing = None
        if historical_pairing is not None:
            if populations != historical_pairing["population"]:
                raise ValueError("candidate population differs from the frozen F0 population")
            # F0 records RNG digests for the old shape. Match its batch order only.
            self.f0_pairing = {
                "population": populations, "dev": deepcopy(historical_pairing["dev"]),
                "train": {epoch: {k: v for k, v in values.items() if not k.startswith("training_rng_")}
                          for epoch, values in historical_pairing["train"].items()},
            }
        self.steps_per_epoch = (len(datasets["train"]) + BATCH - 1) // BATCH
        self.diagnostic_batch = collate([self.dataset("dev")[0]])
        self.initial_diagnostics = None
        if training_rng_identity(self.device) != rng:
            raise ValueError("construction or diagnostic advanced the training RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "deep_integrated_003_checkpoint_v1",
                "model_identity": self.model.get_extra_state(), "experiment": deepcopy(self.experiment),
                "synthetic_only": self.synthetic_only}

    def forward_batch(self, batch, *, split, active_modalities=None):
        output, ce = AuditRuntime.forward_batch(self, batch, split=split, active_modalities=active_modalities)
        if not torch.equal(output.mask, batch["attention_mask"].to(self.device)):
            raise ValueError("model changed the canonical valid target mask")
        return output, ce

    def evaluate(self, batches=None, *, include_predictions=False, prediction_details=False, **kwargs):
        start = perf_counter()
        result = AuditRuntime.evaluate(self, batches, include_predictions=include_predictions,
                                       prediction_details=prediction_details, **kwargs)
        self.last_eval_seconds = perf_counter() - start
        return result

    def fit_metrics(self):
        batches = torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=BATCH, collate_fn=collate,
                                              num_workers=0, generator=torch.Generator().manual_seed(SEED))
        self.dev_seconds = self.last_eval_seconds
        return self.evaluate(batches)["metrics"]

    def audit_sampler(self, *, epochs=ENDPOINT):
        rng = training_rng_identity(self.device)
        tape = {"train": {}, "dev": {}}
        for split, epochs_to_audit in (("train", range(1, epochs + 1)), ("dev", (1,))):
            for epoch in epochs_to_audit:
                loader = AuditRuntime.loader(self, split, epoch=epoch)
                loader.collate_fn = identity_collate
                batches = [list(zip(batch["dialogue_ids"], batch["utterance_ids"])) for batch in loader]
                hashes = [json_identity(batch) for batch in batches]
                if self.f0_pairing is not None:
                    expected = self.f0_pairing["train"][str(epoch)] if split == "train" else self.f0_pairing["dev"]
                    if hashes != expected["batch_sha256"]:
                        raise ValueError(f"candidate {split} E{epoch} sampler differs from F0")
                if self.formal_train_dev and split == "train" and [len(batch) for batch in batches] != [16] * 6 + [4]:
                    raise ValueError("formal batch size schedule differs from the contract")
                tape[split][str(epoch)] = [{"dialogue_ids": [did for did, _ in batch],
                                            "valid_targets": sum(len(ids) for _, ids in batch),
                                            "sha256": digest} for batch, digest in zip(batches, hashes)]
        if training_rng_identity(self.device) != rng:
            raise ValueError("sampler audit changed global RNG")
        return tape

    def train_step(self, batch):
        if self.optimizer_steps == 0:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        rng_start = json_identity(training_rng_identity(self.device))
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            output, ce = self.forward_batch(batch, split="train")
        expected = [{"shape": [*output.mask.shape, 300], "training": True}]
        if calls != expected:
            raise ValueError("unexpected main classifier dropout call")
        losses, counts = objectives(output, batch["labels"].to(self.device), ce)
        if not self.synthetic_only and len(set(counts.values())) != 1:
            raise ValueError("formal TAV training requires identical main/T/AV denominators")
        if not torch.isfinite(losses["objective"]):
            raise ValueError("nonfinite DESIGN_003 objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{key: float(v.detach()) for key, v in losses.items()},
                "gradient_norm": norm, "clipped": norm > clip, "dropout": calls,
                "rng_before_sha256": rng_start, "rng_after_sha256": json_identity(training_rng_identity(self.device)),
                "update_seconds": perf_counter() - start}

    def diagnose(self):
        batch = self.diagnostic_batch
        devices = [self.device.index or torch.cuda.current_device()] if self.device.type == "cuda" else []
        modes = {module: module.training for module in self.model.modules()}
        rng = training_rng_identity(self.device)
        try:
            self.model.eval()
            # cuDNN needs LSTM training reserves for backward. This one-layer
            # recurrent module has no dropout; the classifier stays in eval.
            if self.arm == WIDE:
                self.model.paper_encoder.text_encoder.train()
            with torch.random.fork_rng(devices=devices), torch.enable_grad():
                output = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                labels = batch["labels"].to(self.device)
                ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
                losses, counts = objectives(output, labels, ce)
                gradients = gradient_statistics(losses, tuple(self.model.named_parameters()))
                values = {**{f"p_{k}": v for k, v in output.encoded_modalities.items()},
                          **{f"e_{k}": v for k, v in output.factors.items()},
                          **output.interactions, **output.readout_components}
                scale = {}
                for name, tensor in values.items():
                    visible = output.mask
                    if name.startswith(("p_", "e_")):
                        visible = output.availability[..., BLOCKS.index(name[-1])]
                    elif name in ("TA", "TV"):
                        visible = output.availability[..., 2] & output.availability[..., BLOCKS.index(name[-1])]
                    xs = tensor.detach()[visible]
                    scale[name] = {"utterances": len(xs), "width": xs.shape[-1],
                                   "rms": float(xs.square().mean().sqrt()) if len(xs) else None,
                                   "mean_l2": float(xs.norm(dim=-1).mean()) if len(xs) else None}
        finally:
            for module, mode in modes.items():
                module.training = mode
        if training_rng_identity(self.device) != rng:
            raise ValueError("diagnostic advanced optimizer RNG")
        return {"utterance_ids": [list(ids) for ids in batch["utterance_ids"]], "scale": scale, "gradient": gradients,
                "denominators": counts, "loss": {k: float(v.detach()) for k, v in losses.items()},
                "track_readout_applicable": bool(output.readout_components)}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        last = self.history[-1]
        start = perf_counter()
        diagnostic = self.diagnose()
        last.update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds,
                    diagnostic=diagnostic, diagnostic_seconds=perf_counter() - start,
                    initial_diagnostic=self.initial_diagnostics if epoch == 1 else None)
        return super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def endpoint_report(self):
        report = self.evaluate(include_predictions=True, prediction_details=True)
        ordered = [(uid, sample["dialogue_id"], speaker, i, label)
                   for sample in self.dataset("dev")
                   for i, (uid, speaker, label) in enumerate(zip(sample["utterance_ids"],
                       sample["speaker_ids_int"].tolist(), sample["labels"].tolist()))]
        if len(ordered) != len(report["predictions"]):
            raise ValueError("endpoint metadata count differs from evaluator output")
        for row, (uid, did, speaker, position, label) in zip(report["predictions"], ordered):
            if (row["utterance_id"], row["dialogue_id"], row["true_label"]) != (uid, did, label):
                raise ValueError("endpoint evaluator order/labels differ from Dev")
            row.update(speaker=speaker, position=position)
        return report

    def checkpoint_payload(self, epoch, *, epoch_complete=True):
        return {**super().checkpoint_payload(epoch, epoch_complete=epoch_complete), **HOLD,
                "history": deepcopy(self.history), "initialization": deepcopy(self.initialization),
                "batch_pairing": deepcopy(self.pairing)}

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        validate_hold(checkpoint)
        epoch = checkpoint["epoch"]
        pairing = checkpoint["batch_pairing"]
        history = checkpoint["history"]
        if (checkpoint["git_head"] != self.git_head or checkpoint["initialization"] != self.initialization
                or checkpoint["optimizer_steps"] != epoch * self.steps_per_epoch
                or list(range(1, epoch + 1)) != [r["epoch"] for r in history]
                or set(pairing["train"]) != {str(e) for e in range(1, epoch + 1)}
                or pairing["population"] != self.pairing["population"] or not pairing["dev"]):
            raise ValueError("candidate checkpoint progress, initialization or population differs")
        if self.f0_pairing is not None and (pairing["dev"] != self.f0_pairing["dev"]
                or any(v != self.f0_pairing["train"][k] for k, v in pairing["train"].items())):
            raise ValueError("candidate checkpoint order differs from the historical sampler")
        selector = ValidationCheckpointSelector()
        for row in history:
            end = row["epoch"] * self.steps_per_epoch
            steps, dev = row["steps"], row["dev"]
            if ([step["step"] for step in steps] != list(range(end - self.steps_per_epoch + 1, end + 1))
                    or sum(step["valid_targets"] for step in steps) != pairing["population"]["train"]["utterances"]
                    or row["fit"]["valid_target_count"] != pairing["population"]["train"]["utterances"]
                    or dev["valid_target_count"] != pairing["population"]["dev"]["utterances"]):
                raise ValueError("candidate checkpoint epoch update or target population differs")
            selector.update(epoch=row["epoch"], val_weighted_f1=dev["weighted_f1"],
                            val_loss=dev["loss"], global_step=end)
        if checkpoint["selector"] != selector.state_dict():
            raise ValueError("candidate checkpoint selector differs from recorded metrics")

    def resume(self, path):
        checkpoint = super().resume(path)
        self.history = checkpoint["history"]
        self.pairing = checkpoint["batch_pairing"]
        return checkpoint

    @torch.no_grad()
    def export_deploy(self, path):
        deployed = self.model.deployment()
        state = cpu_snapshot(deployed.state_dict())
        save_checkpoint_atomic(path, state)
        deployed.load_state_dict(load_checkpoint(path, torch.device("cpu")), strict=True)
        inputs = checked_input(self.diagnostic_batch, self.device)
        mode = self.model.training
        try:
            self.model.eval()
            torch.testing.assert_close(self.model(**inputs).logits_ta, deployed(**inputs).logits_ta, rtol=0, atol=0)
        finally:
            self.model.train(mode)
        return state


def read_completed(runtime, run, *, epochs=ENDPOINT):
    result = read_json(run / "result.json")
    validate_hold(result)
    directory = run / "checkpoints"
    files = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
    if (read_json(run / "run_identity.json") != _epoch_identity(runtime, epochs)
            or result["experiment"] != runtime.experiment or result["initialization"] != runtime.initialization
            or result["synthetic_only"] != runtime.synthetic_only or result["endpoint_epoch"] != epochs
            or result["optimizer_steps"] != epochs * runtime.steps_per_epoch
            or (result["parameter_count"], result["deployment_parameter_count"]) != PARAMETERS[runtime.arm]
            or result["checkpoints"] != {name: sha256_file(directory / name) for name in files}
            or result["checkpoint_paths"] != {name: (directory / name).as_posix() for name in files}):
        raise ValueError("completed candidate result/checkpoint identity differs")
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_checkpoint(last)
    runtime.validate_checkpoint(best)
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != epochs or best["epoch"] != result["best_epoch"] or selected != best["epoch"]
            or last["history"] != result["history"] or last["batch_pairing"] != result["batch_pairing"]
            or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][selected - 1]["dev"] != result["Best"]["metrics"]
            or _state_identity(best["model_state_dict"]) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise ValueError("candidate endpoint or selector differs from committed checkpoint")
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    if _state_identity(cpu_snapshot(runtime.model.deployment().state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the strict main-path projection of Best")
    return result
