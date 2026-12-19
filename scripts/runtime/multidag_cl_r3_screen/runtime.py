"""Protocol A seed2026 objectives on the native paired P-Track loop."""

from copy import copy, deepcopy
from math import isfinite
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import (
    ValidationCheckpointSelector, load_checkpoint, save_checkpoint_atomic,
)
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot
from scripts.runtime.multidag_cl_v2_r03.objective import deterministic_classifier, representations, same_predecessors
from scripts.runtime.multidag_cl_v2_r03.runtime import step_rng
from scripts.runtime.multidag_cl_v2_r03_bce.runtime import (
    ReferenceView, add_objective, check_update, reference_statistics,
)

SEED = 2026
ALPHA = 2 ** (-1 / 7)
WEIGHT = 0.1
SCHEMA = "merc_r3_screen_v1"
ARMS = ("l0", "full", "base")


def add_full(losses, model, output, speakers, labels, valid_targets, denominator):
    support = valid_targets & same_predecessors(output, speakers)
    if not support.any():
        return None
    current, same, other = representations(model, output, speakers)
    logits = deterministic_classifier(model.classifier, current[support] + other[support] + same[support])
    targets = labels[support]
    ce = cross_entropy(logits, targets, reduction="none")
    losses["reference_ce"] = ce.sum() / denominator
    losses["objective"] = losses["objective"] + WEIGHT * losses["reference_ce"]
    return ReferenceView(targets, logits, ce)


@torch.no_grad()
def update_ema(shadow, model, updates):
    targets, sources = tuple(shadow.named_parameters()), tuple(model.named_parameters())
    if len(targets) != len(sources):
        raise ValueError("EMA parameter population differs")
    for (name, target), (source_name, source) in zip(targets, sources):
        if name != source_name or target.dtype != torch.float32 or source.dtype != torch.float32:
            raise ValueError("EMA parameter contract differs")
        if updates == 0:
            target.copy_(source)
        else:
            target.mul_(ALPHA).add_(source, alpha=1 - ALPHA)


def rng_digest(device):
    return json_identity(training_rng_identity(device))


def saved_rng_digest(rng):
    name, words, position, has_gauss, cached = rng["numpy"]
    value = {"python": json_identity(rng["python"]),
             "numpy": json_identity([name, np.asarray(words).tolist(), position, has_gauss, cached]),
             "torch_cpu": state_digest({"rng": rng["torch"]})}
    if "cuda" in rng:
        value["torch_cuda"] = state_digest(dict(enumerate(rng["cuda"])))
    return json_identity(value)


def validate_step(row, trajectory, expected, signature, index, *, ema_enabled=True):
    enabled = trajectory != "l0"
    check_update(row, enabled=enabled, expected_support=expected["support"] if enabled else None)
    if (row["step"] != index + 1 or type(row["step"]) is not int
            or row["batch_sha256"] != expected["batch_sha256"]
            or row["valid_targets"] != expected["targets"]
            or set(row["denominators"]) != {"hard_ce", "text_ce", "extra_ce"}
            or set(row["denominators"].values()) != {expected["targets"]}
            or step_rng(row) != signature or not isfinite(row["update_seconds"])
            or row["update_seconds"] < 0 or row["gradient_norm"] < 0
            or row["dropout"] != [{"shape": [len(expected["dialogue_ids"]), expected["max_length"], 300],
                                   "training": True}]):
        raise ValueError("update position, targets, sampler, timing or paired RNG differ")
    if enabled and row["view_weight"] != WEIGHT:
        raise ValueError("view coefficient differs")
    if (type(row["ema_updates"]) is not int
            or row["ema_updates"] != (index + 1 if trajectory == "l0" and ema_enabled else 0)):
        raise ValueError("EMA update count differs")


def select(history, steps_per_epoch):
    selector = ValidationCheckpointSelector()
    for row in history:
        selector.update(epoch=row["epoch"], val_weighted_f1=row["dev"]["weighted_f1"],
                        val_loss=row["dev"]["loss"], global_step=row["epoch"] * steps_per_epoch)
    return selector


class Runtime(PairedRuntime):
    def __init__(self, datasets, *, trajectory, binding, head, data_identity, synthetic, tape,
                 support, rng_chain, journal=None, ema=True):
        if trajectory not in ARMS or (not synthetic and ema is not True):
            raise ValueError("invalid R3 trajectory or EMA switch")
        experiment = {"seed": SEED, "trajectory": trajectory, "binding": binding,
                      "ema": trajectory == "l0" and ema, "schema": SCHEMA}
        super().__init__(PRODUCT, datasets, seed=SEED, experiment=experiment, data_identity=data_identity,
                         git_head=head, synthetic=synthetic, tape=tape)
        self.trajectory, self.support, self.rng_chain, self.journal = trajectory, support, rng_chain, journal
        self.ema = deepcopy(self.model).requires_grad_(False).eval() if experiment["ema"] else None
        if self.ema is not None and list(self.model.buffers()):
            raise ValueError("EMA requires explicit semantics for model buffers")
        self.ema_updates, self.ema_history = 0, []
        self.ema_selector, self.ema_best = ValidationCheckpointSelector(), None
        self.optimizer.register_step_pre_hook(self._before_optimizer)
        if training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise ValueError("EMA setup advanced training RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": SCHEMA, "trajectory": self.trajectory}

    def _require_formal_journal(self):
        # Evidence constructs Runtime during Preflight. The journal is required
        # when an AdamW update is attempted or a formal endpoint is certified.
        from .evidence import TASK, BlockedUpdate, Journal

        limit = TRAINING["epochs"] * TRAINING["steps_per_epoch"]
        journal = self.journal
        if (not isinstance(journal, Journal) or not callable(journal.source_check)
                or self.steps_per_epoch != TRAINING["steps_per_epoch"]
                or journal.limit != limit or len(self.support) != limit or len(self.rng_chain) != limit
                or journal.record.get("task") != TASK or journal.record.get("trajectory") != self.trajectory
                or journal.record.get("recipe_sha256") != self.experiment["binding"]):
            raise BlockedUpdate("formal AdamW requires an authorized Journal bound to this trajectory and budget")

    def _before_optimizer(self, optimizer, args, kwargs):
        if not self.synthetic_only:
            self._require_formal_journal()
        if self.rng_chain and rng_digest(self.device) != self.rng_chain[self.optimizer_steps][1]:
            raise ValueError("pre-AdamW RNG differs from paired reference")
        if self.journal is not None:
            self.journal.intent(self.optimizer_steps + 1)

    def diagnose(self):
        return {**super().diagnose(), "objective_scope": "L0_ONLY"}

    def _view_step(self, batch, expected, before):
        if self.optimizer_steps == 0:
            self.initial_diagnostics = self.diagnose()
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            output, ce = self.forward_batch(batch, split="train")
        after = rng_digest(self.device)
        if [before, after, calls] != self.rng_chain[self.optimizer_steps]:
            raise ValueError("view forward diverged from paired native Dropout")
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(output, labels, ce)
        if set(counts.values()) != {expected["targets"]}:
            raise ValueError("main/Text/AV counts differ")
        add_view = add_full if self.trajectory == "full" else add_objective
        view = add_view(losses, self.model, output, batch["speaker_ids_int"].to(self.device),
                        labels, output.mask, counts["hard_ce"])
        stats = reference_statistics(view)
        if stats["support"] != expected["support"] or rng_digest(self.device) != after:
            raise ValueError("view support or RNG differs")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        row = {"step": self.optimizer_steps + 1, "valid_targets": counts["hard_ce"], "denominators": counts,
               "reference_ce": 0.0, **{k: float(v.detach()) for k, v in losses.items()},
               "reference_support": stats, "view_weight": WEIGHT, "gradient_norm": norm, "clipped": norm > clip,
               "dropout": calls, "rng_before_sha256": before, "rng_after_sha256": after}
        check_update(row, enabled=True, expected_support=expected["support"])
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return row

    def train_step(self, batch):
        index, start = self.optimizer_steps, perf_counter()
        expected, signature = self.support[index], self.rng_chain[index]
        digest = json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"])))
        before = rng_digest(self.device)
        if (batch["split"] != "train" or digest != expected["batch_sha256"] or before != signature[0]
                or list(batch["attention_mask"].shape) != [len(expected["dialogue_ids"]), expected["max_length"]]
                or int(batch["attention_mask"].sum()) != expected["targets"]):
            raise ValueError("actual batch shape, order, targets or RNG differ before update")
        row = super().train_step(batch) if self.trajectory == "l0" else self._view_step(batch, expected, before)
        ema_started = perf_counter()
        if self.ema is not None:
            update_ema(self.ema, self.model, self.ema_updates)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.ema_updates += 1
        row.update(batch_sha256=digest, ema_updates=self.ema_updates,
                   ema_seconds=perf_counter() - ema_started if self.ema is not None else 0.0,
                   update_seconds=perf_counter() - start)
        validate_step(row, self.trajectory, expected, signature, index, ema_enabled=self.ema is not None)
        if rng_digest(self.device) != signature[1]:
            raise ValueError("optimizer, EMA, or diagnostics advanced training RNG")
        if self.journal is not None:
            self.journal.applied(row)
        return row

    def _ema_evaluator(self):
        evaluator = copy(self)
        evaluator.model = self.ema
        evaluator.pairing = deepcopy(self.pairing)
        return evaluator

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        rng = rng_digest(self.device)
        if self.ema is not None:
            if (epoch_complete is not True or self.ema_updates != self.optimizer_steps
                    or self.optimizer_steps != epoch * self.steps_per_epoch or len(self.ema_history) != epoch - 1):
                raise ValueError("EMA epoch boundary, history or update count differs")
            evaluator = self._ema_evaluator()
            metrics, fit = evaluator.evaluate()["metrics"], evaluator.fit_metrics()
            if self.ema_selector.update(epoch=epoch, val_weighted_f1=metrics["weighted_f1"],
                                        val_loss=metrics["loss"], global_step=self.optimizer_steps):
                self.ema_best = cpu_snapshot(self.ema.state_dict())
            self.ema_history.append({"epoch": epoch, "dev": metrics, "fit": fit,
                                     "dev_seconds": evaluator.dev_seconds, "fit_seconds": evaluator.last_eval_seconds})
        start = perf_counter()
        improved = super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        if rng_digest(self.device) != rng:
            raise ValueError("EMA evaluation or native checkpoint changed training RNG")
        if self.journal is not None:
            path = directory / "last_model.pt"
            checkpoint = load_checkpoint(path, torch.device("cpu"))
            self.validate_last(checkpoint)
            self.journal.commit(path, checkpoint, seconds=perf_counter() - start)
        return improved

    def checkpoint_payload(self, epoch, *, epoch_complete=True):
        payload = super().checkpoint_payload(epoch, epoch_complete=epoch_complete)
        if self.ema is not None:
            payload.update(ema_state_dict=cpu_snapshot(self.ema.state_dict()), ema_updates=self.ema_updates,
                           ema_alpha=ALPHA, ema_selector=self.ema_selector.state_dict(),
                           ema_best_state_dict=self.ema_best, ema_best_epoch=self.ema_selector.best.epoch,
                           ema_history=deepcopy(self.ema_history))
        return payload

    def _validate_state(self, state):
        schema = self.model.state_dict()
        if set(state) != set(schema) or state["_extra_state"] != schema["_extra_state"]:
            raise ValueError("checkpoint P-Track tensor or metadata schema differs")
        for key, expected in schema.items():
            if isinstance(expected, torch.Tensor):
                actual = state[key]
                if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                        or actual.dtype != expected.dtype or not torch.isfinite(actual).all()):
                    raise ValueError(f"invalid checkpoint tensor: {key}")

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        count = checkpoint["optimizer_steps"]
        if checkpoint["epoch_complete"] is not True or type(count) is not int or not 1 <= count <= len(self.support):
            raise ValueError("checkpoint is outside a registered epoch boundary")
        raw_best = checkpoint["selector"]["best"]
        if (checkpoint["best_dev_weighted_f1"] != raw_best["val_weighted_f1"]
                or checkpoint["best_dev_loss"] != raw_best["val_loss"]):
            raise ValueError("Raw checkpoint Best metrics differ from the selector")
        rows = [row for epoch in checkpoint["history"] for row in epoch["steps"]]
        for index, row in enumerate(rows):
            validate_step(row, self.trajectory, self.support[index], self.rng_chain[index], index,
                          ema_enabled=self.ema is not None)
        if saved_rng_digest(checkpoint["rng_state"]) != self.rng_chain[count - 1][1]:
            raise ValueError("checkpoint RNG differs from the last applied update")
        self._validate_state(checkpoint["model_state_dict"])
        parameters = list(self.model.parameters())
        opt = checkpoint["optimizer_state_dict"]["state"]
        if set(opt) != set(range(len(parameters))):
            raise ValueError("incomplete AdamW state")
        for index, parameter in enumerate(parameters):
            state = opt[index]
            if (set(state) != {"step", "exp_avg", "exp_avg_sq"} or state["step"].ndim
                    or state["step"].item() != count
                    or any(t.shape != parameter.shape or t.dtype != parameter.dtype or not torch.isfinite(t).all()
                           for t in (state["exp_avg"], state["exp_avg_sq"]))):
                raise ValueError("invalid AdamW moments or counter")
        if self.ema is not None:
            history = checkpoint["ema_history"]
            if (checkpoint["ema_alpha"] != ALPHA or type(checkpoint["ema_updates"]) is not int
                    or checkpoint["ema_updates"] != count
                    or [r["epoch"] for r in history] != list(range(1, checkpoint["epoch"] + 1))
                    or any(r[field]["valid_target_count"] != self.pairing["population"][split]["utterances"]
                           or not 0 <= r[field]["weighted_f1"] <= 1
                           or not isfinite(r[field]["loss"]) or r[field]["loss"] < 0
                           for r in history for field, split in (("fit", "train"), ("dev", "dev")))):
                raise ValueError("EMA checkpoint history, update count or population differs")
            selected = select(history, self.steps_per_epoch)
            if (selected.state_dict() != checkpoint["ema_selector"]
                    or selected.best.epoch != checkpoint["ema_best_epoch"]):
                raise ValueError("EMA checkpoint selector differs from recorded metrics")
            for key in ("ema_state_dict", "ema_best_state_dict"):
                self._validate_state(checkpoint[key])
            if (selected.best.epoch == checkpoint["epoch"]
                    and _state_identity(checkpoint["ema_best_state_dict"]) != _state_identity(checkpoint["ema_state_dict"])):
                raise ValueError("EMA state and selected Best tensors differ for the same epoch")
        elif any(key.startswith("ema_") for key in checkpoint):
            raise ValueError("unexpected EMA checkpoint state")

    def validate_last(self, checkpoint):
        self.validate_checkpoint(checkpoint)
        best = checkpoint["best_checkpoint"]
        self.validate_checkpoint(best)
        if (best["epoch"] != checkpoint["selector"]["best"]["epoch"]
                or best["selector"] != checkpoint["selector"]
                or best["history"] != checkpoint["history"][:best["epoch"]]):
            raise ValueError("Last embedded Raw Best disagrees with selection")
        if (best["epoch"] == checkpoint["epoch"]
                and _state_identity(best["model_state_dict"]) != _state_identity(checkpoint["model_state_dict"])):
            raise ValueError("Last and embedded Raw Best tensors differ for the same epoch")
        if self.ema is not None:
            if best["ema_history"] != checkpoint["ema_history"][:best["epoch"]]:
                raise ValueError("Last embedded Best disagrees with EMA history prefix")
            if (checkpoint["ema_best_epoch"] <= best["epoch"]
                    and (best["ema_selector"] != checkpoint["ema_selector"]
                         or _state_identity(best["ema_best_state_dict"]) != _state_identity(checkpoint["ema_best_state_dict"]))):
                raise ValueError("Last and embedded Best disagree about the same selected EMA tensors")

    def resume(self, path):
        checkpoint = super().resume(path)
        if self.ema is not None:
            self.ema.load_state_dict(checkpoint["ema_state_dict"], strict=True)
            self.ema_updates, self.ema_history = checkpoint["ema_updates"], checkpoint["ema_history"]
            self.ema_selector.load_state_dict(checkpoint["ema_selector"])
            self.ema_best = checkpoint["ema_best_state_dict"]
        self.initial_diagnostics = self.history[0]["initial_diagnostic"]
        return checkpoint

    def validate_ema_endpoint(self, run):
        from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold

        if self.ema is None or self.trajectory != "l0":
            raise ValueError("EMA finalization requires an EMA-enabled Raw trajectory")
        if self.synthetic_only:
            if self.f0_pairing is None:
                raise ValueError("synthetic EMA endpoint requires the fixture sampler schedule")
            epochs, steps = len(self.f0_pairing["train"]), self.steps_per_epoch
        else:
            epochs, steps = TRAINING["epochs"], TRAINING["steps_per_epoch"]
        updates = epochs * steps
        if (not epochs or self.steps_per_epoch != steps or len(self.support) != updates
                or len(self.rng_chain) != updates or read_json(run / "run_identity.json") != _epoch_identity(self, epochs)):
            raise ValueError("EMA endpoint run identity or registered schedule differs")
        path = run / "checkpoints" / "last_model.pt"
        last = load_checkpoint(path, torch.device("cpu"))
        self.validate_last(last)
        if last["epoch"] != epochs or last["optimizer_steps"] != updates or last["ema_updates"] != updates:
            raise ValueError("EMA endpoint requires a completed Raw and EMA update schedule")
        raw = read_json(run / "result.json")
        validate_hold(raw)
        digest = sha256_file(path)
        if (raw["experiment"] != self.experiment or raw["synthetic_only"] is not self.synthetic_only
                or raw["endpoint_epoch"] != epochs or raw["optimizer_steps"] != updates
                or raw["history"] != last["history"] or raw["batch_pairing"] != last["batch_pairing"]
                or raw["checkpoints"][path.name] != digest or raw["checkpoint_paths"][path.name] != path.as_posix()
                or raw["best_epoch"] != last["selector"]["best"]["epoch"]
                or raw["Best"]["metrics"] != last["history"][raw["best_epoch"] - 1]["dev"]
                or raw["E30"]["metrics"] != last["history"][-1]["dev"]):
            raise ValueError("Raw result disagrees with terminal Last, Best or E30")
        if not self.synthetic_only:
            self._require_formal_journal()
        if self.journal is not None:
            record = self.journal.record
            commits = record["commits"]
            if (record["phase"] != "EPOCH_COMMITTED" or record["intent"] is not None
                    or self.journal.rows != [step for row in last["history"] for step in row["steps"]]
                    or [(row["epoch"], row["step"]) for row in commits] != [(e, e * steps) for e in range(1, epochs + 1)]
                    or commits[-1]["last_sha256"] != digest):
                raise ValueError("EMA endpoint requires a Journal committed through terminal Last")
        return last

    def finalize_ema(self, run):
        last = self.validate_ema_endpoint(run)
        directory = run / "checkpoints"
        evaluator = self._ema_evaluator()
        result = {"history": last["ema_history"], "best_epoch": last["ema_best_epoch"],
                  "endpoint_epoch": last["epoch"], "ema_updates": last["ema_updates"],
                  "checkpoints": {}, "checkpoint_paths": {}, "strict_reload": True}
        for endpoint, epoch, key in (("E30", last["epoch"], "ema_state_dict"),
                                      ("Best", last["ema_best_epoch"], "ema_best_state_dict")):
            path = directory / f"ema_{endpoint.lower()}.pt"
            state = last[key]
            save_checkpoint_atomic(path, state)
            loaded = load_checkpoint(path, torch.device("cpu"))
            if _state_identity(state) != _state_identity(loaded):
                raise ValueError("EMA checkpoint bytes do not reproduce the committed tensors")
            evaluator.model.load_state_dict(loaded, strict=True)
            result[endpoint] = evaluator.endpoint_report()
            if result[endpoint]["metrics"] != last["ema_history"][epoch - 1]["dev"]:
                raise ValueError("EMA strict-reload evaluation differs from recorded epoch")
            result["checkpoints"][path.name] = sha256_file(path)
            result["checkpoint_paths"][path.name] = path.as_posix()
        deployed = directory / "ema_deploy_state_dict.pt"
        evaluator.export_deploy(deployed)
        result["checkpoints"][deployed.name] = sha256_file(deployed)
        result["checkpoint_paths"][deployed.name] = deployed.as_posix()
        from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
        result.update(HOLD)
        write_json_atomic(run / "ema_result.json", result)
        return result
