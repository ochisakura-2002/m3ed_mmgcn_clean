"""E1 Train/Dev integration with the frozen F0 loader, evaluator and selector."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import os
import time

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.e1.model import E1FusionTAV
from models.multidag_cl.fusion.model import FusionTAV
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.runtime.multidag_cl_fusion.runtime import (
    FusionAuditRuntime, paired_model, shared_state, state_digest, training_rng_identity,
)
from scripts.runtime.multidag_cl_fusion.spec import make_final_config
from scripts.runtime.multidag_cl_group_isolated.budget import identity_collate
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import (
    ValidationCheckpointSelector, load_checkpoint, save_checkpoint_atomic,
)
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import (
    PROTOCOL as F0_TRAINING, cpu_snapshot, masked_cross_entropy, reload_model_checkpoint,
)
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime, MODEL_INPUTS, SyntheticDialogues

from .spec import ADDED_SEED, ARMS, CONTROL, ENDPOINT, EXPECTED_PARAMETERS, EXTRA_WEIGHT, SEED, STEPS, TEXT_WEIGHT


class InvalidRun(ValueError):
    """An E1 execution, identity or numerical gate failed."""


def objectives(output, targets, main_ce):
    """Use the original hard-label CE and identical target mask for all terms."""
    if output.auxiliary is None:
        return {"hard_ce": main_ce, "objective": main_ce}
    text_ce, text_count = masked_cross_entropy(output.auxiliary.text_logits, targets, output.mask)
    extra_ce, extra_count = masked_cross_entropy(output.auxiliary.extra_logits, targets, output.mask)
    if text_count != extra_count or text_count != int(output.mask.sum()):
        raise InvalidRun("auxiliary target denominator differs from primary CE")
    return {"hard_ce": main_ce, "text_ce": text_ce, "extra_ce": extra_ce,
            "objective": main_ce + TEXT_WEIGHT * text_ce + EXTRA_WEIGHT * extra_ce}


def _gradient_sample(losses, named_parameters):
    """Record weighted per-objective norms and cosine to primary CE on updates 1 and 2."""
    names, parameters = zip(*named_parameters)
    main, text, extra = [
        torch.autograd.grad(losses[key] * weight, parameters, retain_graph=True, allow_unused=True)
        for key, weight in (("hard_ce", 1.0), ("text_ce", TEXT_WEIGHT), ("extra_ce", EXTRA_WEIGHT))
    ]
    groups = defaultdict(list)
    for name, gm, gt, ge in zip(names, main, text, extra):
        fields = name.split(".")
        group = ".".join(fields[:2]) if fields[0] in ("paper_encoder", "e1") else fields[0]
        groups[group].append((gm, gt, ge))
    report = {}
    for group, rows in groups.items():
        norms = [sum(float(grad.square().sum()) for grad in grads if grad is not None) ** 0.5
                 for grads in zip(*rows)]
        dots = [sum(float((row[0] * row[index]).sum()) for row in rows
                    if row[0] is not None and row[index] is not None) for index in (1, 2)]
        report[group] = {"main_norm": norms[0], "weighted_text_norm": norms[1],
                         "weighted_extra_norm": norms[2], "text_grad_tensors": sum(row[1] is not None for row in rows),
                         "extra_grad_tensors": sum(row[2] is not None for row in rows),
                         "text_cosine_to_main": dots[0] / (norms[0] * norms[1]) if norms[0] and norms[1] else None,
                         "extra_cosine_to_main": dots[1] / (norms[0] * norms[2]) if norms[0] and norms[2] else None}
    return report


def _norm(gradients):
    return float(torch.linalg.vector_norm(torch.stack([grad.norm() for grad in gradients]))) if gradients else 0.0


def _state_identity(state):
    tensors = {key: value for key, value in state.items() if isinstance(value, torch.Tensor)}
    if set(state) != {*tensors, "_extra_state"}:
        raise InvalidRun("model checkpoint schema has unexpected non-tensor fields")
    return state["_extra_state"], state_digest(tensors)


class E1Runtime(FusionAuditRuntime):
    def __init__(self, raw, datasets, arm, *, experiment, pairing=None, **options):
        if arm not in EXPECTED_PARAMETERS or raw != make_final_config("F0", SEED):
            raise InvalidRun("E1 requires a registered arm and the frozen seed100 F0 recipe")
        synthetic, formal = options.get("synthetic_only") is True, options.get("formal_train_dev") is True
        if set(datasets) != {"train", "dev"} or synthetic == formal:
            raise InvalidRun("expected exactly one explicit mode and a Train/Dev-only dataset mapping")
        if formal and pairing is None:
            raise InvalidRun("formal E1 requires the historical F0 batch and training RNG tape")
        if options.get("train_label_smoothing", 0.0) != 0.0:
            raise InvalidRun("E1 requires the original unsmoothed hard-label objective")
        device = options.get("device", "cpu")
        original, reference, initialization = paired_model(raw, device=device)
        original_rng = training_rng_identity(device)
        model = original
        if arm in ARMS:
            with torch.random.fork_rng(devices=[]):
                model = E1FusionTAV(raw, arm, seed=ADDED_SEED)
            state = model.state_dict()
            added = {key: value for key, value in state.items() if key.startswith("e1.")}
            shared = {key: value for key, value in shared_state(model).items() if not key.startswith("e1.")}
            if not added or shared.keys() != reference.shared.keys():
                raise InvalidRun("candidate shared parameter schema differs from F0")
            state.update(reference.shared)
            model.load_state_dict(state, strict=True)
            current = {key: value for key, value in shared_state(model).items() if not key.startswith("e1.")}
            if state_digest(current) != initialization["shared_initial_state_sha256"]:
                raise InvalidRun("candidate shared initialization differs from F0")
            initialization.update(candidate_initialization_seed=ADDED_SEED, candidate_initial_state_sha256=state_digest(added))
        super().__init__(model, datasets.__getitem__, initialization=initialization, f0_pairing=pairing, **options)
        initialization["training_rng_identity"] = training_rng_identity(device)
        if original_rng != initialization["training_rng_identity"]:
            raise InvalidRun("candidate construction changed the shared training RNG")
        self.arm, self.experiment = arm, deepcopy(experiment)
        self.parameter_count = sum(p.numel() for p in model.parameters())
        self.deployment_parameter_count = EXPECTED_PARAMETERS[CONTROL] if arm in ("B", "B0") else self.parameter_count
        if self.parameter_count != EXPECTED_PARAMETERS[arm]:
            raise InvalidRun("unexpected E1 parameter count")
        self.steps_per_epoch = (len(datasets["train"]) + F0_TRAINING["batch_size"] - 1) // F0_TRAINING["batch_size"]
        self.history = []

    @property
    def identity(self):
        return {**super().identity, "schema": "ct_multidag_e1_checkpoint_v1", "e1_arm": self.arm,
                "e1_experiment": deepcopy(self.experiment), "synthetic_only": self.synthetic_only}

    def forward_batch(self, batch, **options):
        output, loss = super().forward_batch(batch, **options)
        if not torch.equal(output.mask, batch["attention_mask"].to(self.device)):
            raise InvalidRun("canonical valid target mask changed")
        return output, loss

    def train_step(self, batch):
        start = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        output, main_ce = self.forward_batch(batch, split="train")
        if self.arm == CONTROL:
            losses = {"hard_ce": main_ce, "objective": main_ce}
        else:
            if (output.auxiliary is not None) != (self.arm in ("B", "B0")):
                raise InvalidRun("training auxiliary views disagree with the frozen E1 arm")
            losses = objectives(output, batch["labels"].to(self.device), main_ce)
        loss = losses["objective"]
        if not torch.isfinite(loss):
            raise InvalidRun("nonfinite E1 training objective")
        named = tuple(self.model.named_parameters())
        gradients_by_loss = _gradient_sample(losses, named) if "text_ce" in losses and self.optimizer_steps < 2 else None
        loss.backward()
        shared, added = [], []
        for name, parameter in named:
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise InvalidRun(f"missing or nonfinite E1 training gradient: {name}")
            (added if name.startswith("e1.") else shared).append(parameter.grad)
        shared_norm, added_norm = _norm(shared), _norm(added)
        clip = F0_TRAINING["gradient_clip_norm"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": int(output.mask.sum()),
                **{key: float(value.detach()) for key, value in losses.items()}, "gradient_norm": norm,
                "shared_gradient_norm": shared_norm, "added_gradient_norm": added_norm, "clipped": norm > clip,
                "gradient_routing_sample": gradients_by_loss, "update_seconds": time.perf_counter() - start}

    def fit_metrics(self):
        fit = torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=F0_TRAINING["batch_size"],
                                         collate_fn=collate, num_workers=0,
                                         generator=torch.Generator().manual_seed(SEED))
        return self.evaluate(fit)["metrics"]

    def audit_sampler(self, expected, *, epochs=ENDPOINT):
        """Audit the original private loader generator without building tensors or training."""
        rng = training_rng_identity(self.device)
        tape = {"train": {}, "dev": {}}
        for split, indices in (("train", range(1, epochs + 1)), ("dev", (1,))):
            for epoch in indices:
                loader = AuditRuntime.loader(self, split, epoch=epoch)
                loader.collate_fn = identity_collate
                batches = [list(zip(batch["dialogue_ids"], batch["utterance_ids"])) for batch in loader]
                hashes = [json_identity(batch) for batch in batches]
                if expected is not None:
                    ref = expected["train"][str(epoch)] if split == "train" else expected["dev"]
                    if hashes != ref["batch_sha256"]:
                        raise InvalidRun(f"{split} E{epoch} sampler differs from historical F0")
                if split == "train" and not self.synthetic_only and [len(batch) for batch in batches] != [16] * 6 + [4]:
                    raise InvalidRun("frozen Train batch schedule changed")
                tape[split][str(epoch)] = [
                    {"dialogue_ids": [did for did, _ in batch], "valid_targets": sum(len(ids) for _, ids in batch),
                     "dialogue_utterance_sha256": digest} for batch, digest in zip(batches, hashes)]
        if training_rng_identity(self.device) != rng:
            raise InvalidRun("sampler audit changed global training RNG")
        return tape

    def endpoint_report(self):
        """Primary Dev evaluation followed by a distinct, read-only diagnostic pass."""
        rng = training_rng_identity(self.device)
        report = self.evaluate(include_predictions=True, prediction_details=True)
        if self.arm == CONTROL and not self.synthetic_only:
            if training_rng_identity(self.device) != rng:
                raise InvalidRun("endpoint evaluation changed the shared training RNG")
            return report  # The historical shared-OFF certificate compares complete prediction rows.
        predictions = report["predictions"]
        metadata = []
        dev = self.dataset("dev")
        for index in range(len(dev)):
            sample = dev[index]
            metadata.extend((uid, sample["dialogue_id"], speaker, position, label)
                            for position, (uid, speaker, label) in enumerate(zip(
                                sample["utterance_ids"], sample["speaker_ids_int"].tolist(), sample["labels"].tolist())))
        if len(predictions) != len(metadata):
            raise InvalidRun("Dev endpoint metadata population differs from predictions")
        for row, (uid, did, speaker, position, label) in zip(predictions, metadata):
            if (row["utterance_id"], row["dialogue_id"], row["true_label"]) != (uid, did, label):
                raise InvalidRun("Dev endpoint metadata order or labels differ from predictions")
            row.update(speaker=speaker, position=position)
        if self.arm != CONTROL:
            report.update(self._endpoint_diagnostics(predictions))
        if training_rng_identity(self.device) != rng:
            raise InvalidRun("endpoint evaluation changed the shared training RNG")
        return report

    @torch.no_grad()
    def _endpoint_diagnostics(self, predictions):
        mechanism, count, diagnostic_sums = [], 0, defaultdict(float)
        was_training = self.model.training
        self.model.eval()
        try:
            for batch in self.loader("dev"):
                args = {key: batch[key].to(self.device) for key in MODEL_INPUTS}
                output = self.model(**args, collect_mechanism=True)
                uids = [uid for dialogue in batch["utterance_ids"] for uid in dialogue]
                rows = predictions[count:count + len(uids)]
                target = batch["labels"].to(self.device)
                main_ce, size = masked_cross_entropy(output.logits_ta, target, output.mask)
                logits = output.logits_ta[output.mask].cpu()
                if (not torch.equal(output.mask, args["attention_mask"]) or size != len(uids)
                        or [row["utterance_id"] for row in rows] != uids
                        or not torch.equal(logits, logits.new_tensor([row["logits"] for row in rows]))):
                    raise InvalidRun("diagnostic views changed the primary logits, order or mask")
                if (output.auxiliary is not None) != (self.arm in ("B", "B0")):
                    raise InvalidRun("diagnostic auxiliary views disagree with the frozen E1 arm")
                if output.auxiliary is not None:
                    for name, value in objectives(output, target, main_ce).items():
                        diagnostic_sums[name] += float(value) * size
                stats = {}
                for name, tensor in output.mechanism.items():
                    if tensor.shape != output.mask.shape or not torch.isfinite(tensor[output.mask]).all():
                        raise InvalidRun(f"invalid mechanism statistic: {name}")
                    stats[name] = tensor[output.mask].cpu().tolist()
                if not stats:
                    raise InvalidRun("candidate endpoint omitted mechanism statistics")
                mechanism.extend({"utterance_id": uid, **{key: values[i] for key, values in stats.items()}}
                                 for i, uid in enumerate(uids))
                count += size
        finally:
            self.model.train(was_training)
        if count != len(predictions):
            raise InvalidRun("mechanism population differs from Dev evaluator")
        result = {"mechanism": mechanism}
        if diagnostic_sums:
            result["diagnostic_losses"] = {key: total / count for key, total in diagnostic_sums.items()}
        return result

    def checkpoint_payload(self, epoch, *, epoch_complete=True):
        return {**super().checkpoint_payload(epoch, epoch_complete=epoch_complete), **HOLD,
                "history": deepcopy(self.history), "initialization": deepcopy(self.initialization),
                "batch_pairing": deepcopy(self.pairing)}

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        validate_hold(checkpoint)
        epoch = checkpoint["epoch"]
        pairing, history = checkpoint["batch_pairing"], checkpoint["history"]
        if (checkpoint.get("epoch_complete") is not True or checkpoint["git_head"] != self.git_head
                or checkpoint["initialization"] != self.initialization
                or checkpoint["optimizer_steps"] != self.steps_per_epoch * epoch
                or [row["epoch"] for row in history] != list(range(1, epoch + 1))
                or set(pairing["train"]) != {str(i) for i in range(1, epoch + 1)}
                or pairing["population"] != self.pairing["population"] or pairing["dev"] is None):
            raise InvalidRun("checkpoint progress, initialization or population differs")
        if self.f0_pairing is not None and (pairing["dev"] != self.f0_pairing["dev"]
                or any(value != self.f0_pairing["train"][key] for key, value in pairing["train"].items())):
            raise InvalidRun("checkpoint differs from the historical F0 batch/RNG tape")
        selector = ValidationCheckpointSelector()
        for row in history:
            metrics, steps = row["dev"], row["steps"]
            end_step = row["epoch"] * self.steps_per_epoch
            if ([step["step"] for step in steps] != list(range(end_step - self.steps_per_epoch + 1, end_step + 1))
                    or sum(step["valid_targets"] for step in steps) != pairing["population"]["train"]["utterances"]
                    or metrics["valid_target_count"] != pairing["population"]["dev"]["utterances"]
                    or row["fit"]["valid_target_count"] != pairing["population"]["train"]["utterances"]):
                raise InvalidRun("checkpoint epoch steps, Fit or Dev target population differs")
            selector.update(epoch=row["epoch"], val_weighted_f1=metrics["weighted_f1"],
                            val_loss=metrics["loss"], global_step=end_step)
        if (checkpoint["selector"] != selector.state_dict()
                or checkpoint["best_dev_weighted_f1"] != selector.best.val_weighted_f1
                or checkpoint["best_dev_loss"] != selector.best.val_loss):
            raise InvalidRun("checkpoint selector disagrees with its committed trajectory")

    def resume(self, path):
        checkpoint = super().resume(path)
        self.history = checkpoint["history"]
        self.pairing = checkpoint["batch_pairing"]
        return checkpoint

    def export_deploy(self, path):
        f0_deployment = self.arm in ("B", "B0")
        state = cpu_snapshot(self.model.f0_deployment_state() if f0_deployment else self.model.state_dict())
        save_checkpoint_atomic(path, state)
        with torch.random.fork_rng(devices=[]):
            if self.arm == CONTROL or f0_deployment:
                deployed = FusionTAV(self.model.audit_config)
            else:
                deployed = E1FusionTAV(self.model.audit_config, self.arm, seed=ADDED_SEED)
            deployed.load_state_dict(load_checkpoint(path, torch.device("cpu")), strict=True)
        return state


@torch.no_grad()
def device_parity(original, candidates):
    """Check same-device training/eval logits, masks and dropout RNG on synthetic input."""
    sample = SyntheticDialogues("dev")[1]
    batch = collate([sample, SyntheticDialogues("dev")[0]])
    inputs = {key: batch[key].to(original.device) for key in MODEL_INPUTS}
    models = [original.model, *(runtime.model for runtime in candidates)]
    modes = [model.training for model in models]
    devices = list(range(torch.cuda.device_count())) if original.device.type == "cuda" else []
    try:
        for mode in (False, True):
            reference, rng = None, None
            for model in models:
                with torch.random.fork_rng(devices=devices):
                    model.train(mode)
                    output = model(**inputs)
                    after = training_rng_identity(original.device)
                if reference is None:
                    reference, rng = output, after
                elif rng != after or any(not torch.equal(getattr(output, key), getattr(reference, key)) for key in
                                         ("mask", "adjacency", "h_ta", "logits_ta", "prob_ta")):
                    raise InvalidRun("E1 zero-initialization/logits/dropout RNG parity failed on the current device")
    finally:
        for model, mode in zip(models, modes):
            model.train(mode)
    return {"same_shape_zero_init": "EXACT_VALUES", "training_dropout_rng": "EXACT_DIGEST", "synthetic_only": True,
            "device": str(original.device), "dtype": str(reference.logits_ta.dtype)}


def _epoch_identity(runtime, epochs):
    return {"runtime": runtime.identity, "git_head": runtime.git_head, "initialization": runtime.initialization,
            "expected_epochs": epochs, "steps_per_epoch": runtime.steps_per_epoch}


def train_arm(runtime, run, *, epochs=ENDPOINT, resume=False, stop_after=None):
    """Train with atomic committed epoch snapshots and reload Best and E30 from disk."""
    if (type(epochs) is not int or not 1 <= epochs <= ENDPOINT
            or (not runtime.synthetic_only and (os.name != "posix" or runtime.device.type != "cuda"
                                               or runtime.steps_per_epoch != STEPS or epochs != ENDPOINT))
            or (stop_after is not None and (not runtime.synthetic_only or type(stop_after) is not int
                                          or not 1 <= stop_after < epochs))):
        raise InvalidRun("invalid E1 training schedule")
    run = Path(run)
    checkpoints = run / "checkpoints"
    last = checkpoints / "last_model.pt"
    result_file, identity_file = run / "result.json", run / "run_identity.json"
    run_identity = _epoch_identity(runtime, epochs)
    if resume:
        if (not run.is_dir() or run.is_symlink() or result_file.exists()
                or identity_file.is_symlink() or (identity_file.is_file() and read_json(identity_file) != run_identity)):
            raise InvalidRun("resume needs an unfinished run of the identical E1 recipe and source")
        if not identity_file.is_file():
            # The batch owner may have committed RUNNING just before the first atomic identity write.
            temporary = identity_file.with_suffix(".json.tmp")
            if any(path != temporary or not path.is_file() or path.is_symlink() for path in run.iterdir()):
                raise InvalidRun("unidentified E1 run contains evidence that cannot be overwritten")
            write_json_atomic(identity_file, run_identity)
        if last.is_file():
            runtime.resume(last)
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json_atomic(identity_file, run_identity)
    if runtime.epoch > epochs or (stop_after is not None and stop_after < runtime.epoch):
        raise InvalidRun("resume epoch is past the requested endpoint")
    for epoch in range(runtime.epoch + 1, (stop_after or epochs) + 1):
        if runtime.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(runtime.device)
        start = time.perf_counter()
        steps = [runtime.train_step(batch) for batch in runtime.loader("train", epoch=epoch)]
        if (len(steps) != runtime.steps_per_epoch or runtime.optimizer_steps != epoch * runtime.steps_per_epoch
                or sum(row["valid_targets"] for row in steps) != runtime.pairing["population"]["train"]["utterances"]):
            raise InvalidRun("actual Train update schedule or target count differs")
        rng = training_rng_identity(runtime.device)
        dev, fit = runtime.evaluate(), runtime.fit_metrics()
        if (training_rng_identity(runtime.device) != rng
                or dev["metrics"]["valid_target_count"] != runtime.pairing["population"]["dev"]["utterances"]
                or fit["valid_target_count"] != runtime.pairing["population"]["train"]["utterances"]):
            raise InvalidRun("evaluation changed shared RNG or saw the wrong population")
        cuda = runtime.device.type == "cuda"
        runtime.history.append({"epoch": epoch, "dev": dev["metrics"], "fit": fit, "steps": steps,
                                "seconds": time.perf_counter() - start,
                                "gpu_peak_bytes": torch.cuda.max_memory_allocated(runtime.device) if cuda else None,
                                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(runtime.device) if cuda else None})
        runtime.save_epoch(checkpoints, epoch=epoch, dev=dev)
        print(f"{runtime.arm} E{epoch:02d} Dev W-F1={dev['metrics']['weighted_f1']:.9f}", flush=True)
    if stop_after is not None:
        return None

    final = reload_model_checkpoint(runtime.model, last, validate=runtime.validate_checkpoint)
    if final["epoch"] != epochs:
        raise InvalidRun("endpoint does not match the requested epoch")
    end_report = runtime.endpoint_report()
    best_path = checkpoints / "best_model.pt"
    # Last is the committed transaction even if the process stopped between writes.
    save_checkpoint_atomic(best_path, final["best_checkpoint"])
    best = reload_model_checkpoint(runtime.model, best_path, validate=runtime.validate_checkpoint)
    best_report = runtime.endpoint_report()
    if (best_report["metrics"] != runtime.history[best["epoch"] - 1]["dev"]
            or end_report["metrics"] != runtime.history[-1]["dev"]):
        raise InvalidRun("Best/E30 checkpoint reload changed originally evaluated Dev metrics")
    deploy_path = checkpoints / "deploy_state_dict.pt"
    runtime.export_deploy(deploy_path)
    paths = (best_path, last, deploy_path)
    result = {**HOLD, "experiment": runtime.experiment, "parameter_count": runtime.parameter_count,
              "deployment_parameter_count": runtime.deployment_parameter_count,
              "initialization": runtime.initialization, "optimizer_steps": runtime.optimizer_steps,
              "batch_pairing": runtime.pairing, "curriculum_membership_sha256": runtime.curriculum.manifest.membership_sha256,
              "best_epoch": best["epoch"], "Best": best_report, "E30": end_report, "endpoint_epoch": epochs,
              "history": runtime.history, "synthetic_only": runtime.synthetic_only,
              "checkpoints": {path.name: sha256_file(path) for path in paths},
              "checkpoint_paths": {path.name: path.as_posix() for path in paths}}
    write_json_atomic(result_file, result)
    return result


def read_completed_arm(runtime, run, *, epochs=ENDPOINT):
    """Read existing result and validate its committed logs and checkpoint identities."""
    run = Path(run)
    result = read_json(run / "result.json")
    validate_hold(result)
    expected_files = {"last_model.pt", "best_model.pt", "deploy_state_dict.pt"}
    if (read_json(run / "run_identity.json") != _epoch_identity(runtime, epochs)
            or result["experiment"] != runtime.experiment or result["initialization"] != runtime.initialization
            or result["synthetic_only"] != runtime.synthetic_only or result["endpoint_epoch"] != epochs
            or result["optimizer_steps"] != epochs * runtime.steps_per_epoch
            or result["parameter_count"] != runtime.parameter_count
            or result["deployment_parameter_count"] != runtime.deployment_parameter_count
            or set(result["checkpoints"]) != expected_files
            or result["checkpoint_paths"] != {name: (run / "checkpoints" / name).as_posix() for name in expected_files}
            or any(sha256_file(run / "checkpoints" / name) != digest for name, digest in result["checkpoints"].items())):
        raise InvalidRun("completed E1 result/checkpoint identity differs")
    last = load_checkpoint(run / "checkpoints/last_model.pt", torch.device("cpu"))
    runtime.validate_checkpoint(last)
    if (last["epoch"] != epochs or last["history"] != result["history"]
            or last["batch_pairing"] != result["batch_pairing"]
            or last["selector"]["best"]["epoch"] != result["best_epoch"]
            or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][result["best_epoch"] - 1]["dev"] != result["Best"]["metrics"]):
        raise InvalidRun("completed E1 result disagrees with the committed trajectory")
    best = load_checkpoint(run / "checkpoints/best_model.pt", torch.device("cpu"))
    runtime.validate_checkpoint(best)
    best_state = best["model_state_dict"]
    if (best["epoch"] != result["best_epoch"]
            or best["history"] != last["history"][:best["epoch"]]
            or _state_identity(best_state) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise InvalidRun("Best checkpoint differs from the transaction's committed Best")
    deployment = load_checkpoint(run / "checkpoints/deploy_state_dict.pt", torch.device("cpu"))
    if runtime.arm in ("B", "B0"):
        best_state = {key: value for key, value in best_state.items() if not key.startswith("e1.")}
        best_state["_extra_state"] = FusionTAV.get_extra_state(runtime.model)
    if _state_identity(deployment) != _state_identity(best_state):
        raise InvalidRun("deployment state differs from the selected checkpoint's deployable parameters")
    return result
