"""Matched graph routing controls with the original update, sampler and selector."""

from math import isclose, isfinite
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_r3_screen.evidence import Journal, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest, saved_rng_digest, validate_step
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from .model import RoleModel
from .transition import transition_penalty

SEED = 2026
WEIGHT = 0.1
ARMS = ("speaker", "transition", "balanced", "parity")


def check_step(row, mode, batch, signature, index):
    base = dict(row)
    if mode == "transition":
        stats = base.pop("transition")
        cost = base.pop("pair_loss")
        require(type(stats["support"]) is int and type(stats["previous_wins"]) is int
                and 0 <= stats["previous_wins"] <= stats["support"] == batch["changes"]
                and isfinite(cost) and cost >= 0 and (stats["support"] or cost == 0)
                and isclose(stats["sum"] / batch["targets"], cost, abs_tol=1e-7, rel_tol=1e-6),
                "transition records differ from causal support")
        base["objective"] -= WEIGHT * cost
    else:
        require("pair_loss" not in row and "transition" not in row, "unexpected loss in control")
    validate_step(base, "l0", batch, signature, index, ema_enabled=False)


def epoch_line(mode, row, epochs):
    """Use the completed full-split evaluations. No additional inference or RNG draws."""
    fit, dev = row["fit"], row["dev"]
    return (f"[{mode}] Epoch {row['epoch']:02d}/{epochs:02d} | "
            f"Train ACC {fit['accuracy']:.2%} | Dev ACC {dev['accuracy']:.2%} | "
            f"Dev weighted F1 {dev['weighted_f1']:.2%}")


class Routing(PairedRuntime):
    modes = ARMS
    model_type = RoleModel
    protocol = "role_history_v1"
    progress_stream = None

    def __init__(self, datasets, mode, *, data, head, synthetic, binding, tape=None,
                 batches=(), signatures=(), journal=None):
        require(mode in self.modes, "unknown routing experiment")
        experiment = {"seed": SEED, "routing": mode, "binding": binding, "protocol": self.protocol}
        super().__init__(PRODUCT, datasets, seed=SEED, experiment=experiment,
                         data_identity=data, git_head=head, synthetic=synthetic, tape=tape)
        self.trajectory = mode
        self.batches, self.signatures, self.journal = batches, signatures, journal
        model = self.model_type(SEED, "speaker" if mode == "transition" else mode).to(self.device)
        model.audit_config = self.model.audit_config
        self.check_pairing(model)
        self.model = model
        # No optimizer state exists yet. Rebind to the matched tensors, including on CUDA.
        self.optimizer = torch.optim.AdamW(model.parameters(), **self.optimizer.defaults)
        self.optimizer.register_step_pre_hook(self._before)
        require(rng_digest(self.device) == json_identity(self.initialization["first_update_rng"]),
                "routing consumed training randomness")

    def check_pairing(self, model):
        original = list(self.model.named_parameters())
        trial = list(model.named_parameters())
        require([k for k, _ in original] == [k for k, _ in trial] and
                all(torch.equal(a, b) for (_, a), (_, b) in zip(original, trial)),
                "paired parameter names, order or initialization changed")
        require(sum(p.numel() for p in model.deployment().parameters()) == self.deployment_parameter_count,
                "deployment parameter count changed")

    def _transition_step(self, batch):
        if not self.optimizer_steps:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        before = rng_digest(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            output, ce = self.forward_batch(batch, split="train")
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(output, labels, ce)
        pair, stats = transition_penalty(output.logits_ta, labels, batch["speaker_ids_int"].to(self.device),
                                         output.mask)
        require(stats["support"] == self.batches[self.optimizer_steps]["changes"]
                and set(counts.values()) == {self.batches[self.optimizer_steps]["targets"]},
                "training change or target population differs")
        losses["objective"] = losses["objective"] + WEIGHT * pair
        require(torch.isfinite(losses["objective"]), "nonfinite loss")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{k: float(v.detach()) for k, v in losses.items()}, "transition": stats,
                "pair_loss": float(pair.detach()), "gradient_norm": norm, "clipped": norm > clip,
                "dropout": calls, "rng_before_sha256": before, "rng_after_sha256": rng_digest(self.device),
                "update_seconds": perf_counter() - start}

    def diagnose(self):
        return {**super().diagnose(), "objective_scope": "original_three_terms_only"}

    def _before(self, optimizer, args, kwargs):
        require(isinstance(self.journal, Journal) and self.journal.limit == len(self.signatures)
                and self.journal.record["recipe_sha256"] == self.experiment["binding"]
                and self.journal.record["trajectory"] == self.trajectory
                and self.journal.record["seed"] == self.experiment["seed"]
                and (self.synthetic_only or callable(self.journal.source_check)),
                "update without a bound optimizer ledger")
        require(rng_digest(self.device) == self.signatures[self.optimizer_steps][1],
                "pre-update random stream differs")
        self.journal.intent(self.optimizer_steps + 1)

    validate_update_row = staticmethod(check_step)

    def _take_step(self, batch):
        return self._transition_step(batch) if self.trajectory == "transition" else super().train_step(batch)

    def train_step(self, batch):
        i = self.optimizer_steps
        expected = self.batches[i]
        order = json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"])))
        require(batch["split"] == "train" and order == expected["batch_sha256"]
                and int(batch["attention_mask"].sum()) == expected["targets"]
                and list(batch["attention_mask"].shape) == [len(expected["dialogue_ids"]), expected["max_length"]]
                and rng_digest(self.device) == self.signatures[i][0], "unpaired training batch")
        row = self._take_step(batch)
        row.update(batch_sha256=order, ema_updates=0)
        self.validate_update_row(row, self.trajectory, expected, self.signatures[i], i)
        self.journal.applied(row)
        return row

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        count = checkpoint["optimizer_steps"]
        require(checkpoint["epoch_complete"] is True and 0 < count <= len(self.batches)
                and checkpoint["experiment"] == self.experiment
                and saved_rng_digest(checkpoint["rng_state"]) == self.signatures[count - 1][1],
                "checkpoint identity, completion or random stream differs")
        self.model.set_extra_state(checkpoint["model_state_dict"]["_extra_state"])
        for i, row in enumerate(step for ep in checkpoint["history"] for step in ep["steps"]):
            self.validate_update_row(row, self.trajectory, self.batches[i], self.signatures[i], i)
        state = checkpoint["optimizer_state_dict"]
        parameters = list(self.model.parameters())
        require(state["param_groups"] == self.optimizer.state_dict()["param_groups"]
                and set(state["state"]) == set(range(len(parameters))), "optimizer population differs")
        for index, p in enumerate(parameters):
            item = state["state"][index]
            require(item["step"].item() == count and
                    all(m.shape == p.shape and m.dtype == p.dtype and torch.isfinite(m).all()
                        for m in (item["exp_avg"], item["exp_avg_sq"])), "invalid optimizer moments")

    def validate_last(self, checkpoint):
        self.validate_checkpoint(checkpoint)
        best = checkpoint["best_checkpoint"]
        self.validate_checkpoint(best)
        require(best["epoch"] == checkpoint["selector"]["best"]["epoch"]
                and best["selector"] == checkpoint["selector"]
                and best["history"] == checkpoint["history"][:best["epoch"]], "invalid embedded best")
        if best["epoch"] == checkpoint["epoch"]:
            require(_state_identity(best["model_state_dict"]) == _state_identity(checkpoint["model_state_dict"]),
                    "same epoch has inconsistent weights")

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        started = perf_counter()
        improved = super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        path = directory / "last_model.pt"
        checkpoint = load_checkpoint(path, torch.device("cpu"))
        self.validate_last(checkpoint)
        self.journal.commit(path, checkpoint, seconds=perf_counter() - started)
        line = epoch_line(self.trajectory, self.history[-1], self.journal.limit // self.steps_per_epoch)
        print(line, flush=True)
        if self.progress_stream is not None:
            print(line, file=self.progress_stream, flush=True)
        return improved

    def resume(self, path):
        result = super().resume(path)
        self.initial_diagnostics = self.history[0]["initial_diagnostic"]
        return result
