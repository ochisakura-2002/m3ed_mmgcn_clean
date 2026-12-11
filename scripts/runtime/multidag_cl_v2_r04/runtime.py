"""R04 reuses the V1 sampler, L0, optimizer recipe and epoch transactions."""

from math import isclose, isfinite
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.experimental.v2_r04.model import NEW_NAMES, PARAMETERS, PRIVATE_SEED, R04
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, objectives, observe_dropout, read_completed
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import TrainDevRuntime, cpu_snapshot
from scripts.runtime.multidag_cl_v2_r03.runtime import step_rng

from .spec import TRAINING, UPDATES


EPSILON = 1e-12


def private_identity(model):
    return {"seed": PRIVATE_SEED, "order": list(NEW_NAMES),
            "sha256": state_digest({name: getattr(model, name).detach().cpu() for name in NEW_NAMES})}


@torch.no_grad()
def learning_statistics(output):
    terms, valid = output.condition, output.mask
    visible = output.availability.any(-1)
    same = terms.same_support.any(-1) & valid
    other = terms.other_support.any(-1) & valid
    current = visible & valid

    def population(values):
        values = values.double()
        return {"count": values.numel(), "mean": float(values.mean()) if values.numel() else None,
                "variance": float(values.var(unbiased=False)) if values.numel() else None}

    def response(values, support):
        values = values[support]
        return {**population(values), "saturation_at_abs_0_99": float((values.abs() >= .99).double().mean())
                if values.numel() else None}

    def norm(values, support):
        return population(values[support].double().norm(dim=-1))

    left, right = terms.injection_s[valid].double(), terms.injection_o[valid].double()
    total = (left + right).norm(dim=-1)
    base = output.base_hidden[valid].double().norm(dim=-1)
    lengths = left.norm(dim=-1) + right.norm(dim=-1)
    nonzero_pair = (left.norm(dim=-1) > 0) & (right.norm(dim=-1) > 0)
    direction = (left[nonzero_pair] * right[nonzero_pair]).sum(-1)
    direction /= left[nonzero_pair].norm(dim=-1) * right[nonzero_pair].norm(dim=-1)
    return {"current_support": int(current.sum()), "same_support": int(same.sum()), "other_support": int(other.sum()),
            "same_modality": terms.same_support[valid].sum(0).tolist(),
            "other_modality": terms.other_support[valid].sum(0).tolist(),
            "current_modality": output.availability[valid].sum(0).tolist(),
            "no_same_nonzero": int(torch.count_nonzero(terms.q_s[~same])),
            "no_other_nonzero": int(torch.count_nonzero(terms.q_o[~other])),
            "no_current_nonzero": int(torch.count_nonzero(terms.q_s[~current]) + torch.count_nonzero(terms.q_o[~current])),
            "u": response(terms.u, current), "d": response(terms.d, same), "e": response(terms.e, other),
            "q_s_norm": norm(terms.q_s, current & same), "q_o_norm": norm(terms.q_o, current & other),
            "injection_s_norm": norm(terms.injection_s, same), "injection_o_norm": norm(terms.injection_o, current & other),
            "total_injection_norm": population(total), "base_norm": population(base),
            "injection_to_base": population(total / (base + EPSILON)), "near_zero_base": int((base <= EPSILON).sum()),
            "ratio_epsilon": EPSILON, "direction_cosine": population(direction),
            "cancellation_fraction": population(1 - total[lengths > 0] / lengths[lengths > 0])}


def check_update(step, *, enabled, expected_support=None):
    n = step["valid_targets"]
    loss = step["hard_ce"] + .10 * step["text_ce"] + .10 * step["extra_ce"]
    if (n <= 0 or step["denominators"]["hard_ce"] != n
            or not all(0 <= count <= n for count in step["denominators"].values())
            or not all(isfinite(step[key]) for key in ("hard_ce", "text_ce", "extra_ce", "objective", "gradient_norm"))
            or not isclose(loss, step["objective"], abs_tol=1e-6, rel_tol=1e-6)
            or step["clipped"] != (step["gradient_norm"] > TRAINING["gradient_clip"])):
        raise ValueError("R04 update does not reproduce the original L0")
    if enabled != ("source_condition" in step):
        raise ValueError("R04 update has the wrong ON/OFF diagnostics")
    if enabled:
        stats = step["source_condition"]
        if (any(not 0 <= stats[key] <= n for key in ("current_support", "same_support", "other_support", "near_zero_base"))
                or expected_support is not None and stats["same_support"] != expected_support
                or any(stats[key] for key in ("no_same_nonzero", "no_other_nonzero", "no_current_nonzero"))
                or stats["ratio_epsilon"] != EPSILON
                or any(set(stats[key]) != set(NEW_NAMES) or any(not isfinite(v) or v < 0 for v in stats[key].values())
                       for key in ("gradient_before_clip", "gradient_after_clip", "weight_after_update"))):
            raise ValueError("R04 source support or gradients differ from the contract")


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, reference=None, support=None):
        if not synthetic and (reference is None or len(support or ()) != UPDATES):
            raise ValueError("formal R04 requires certified V1 and static Train support")
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity, git_head=git_head,
                         device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                         historical_pairing=reference.paired["pairing"] if reference else None)
        new_model = R04().to(self.device)
        new_model.audit_config = self.model.audit_config
        common = {name: p.detach().cpu() for name, p in new_model.named_parameters() if name not in NEW_NAMES}
        if (state_digest(common) != self.initialization["all_sha256"]
                or training_rng_identity(self.device) != self.initialization["first_update_rng"]
                or reference and json_identity(self.initialization) != json_identity(reference.paired["p"]["initialization"])):
            raise ValueError("R04 common initialization or first-update RNG differs from V1")
        self.model = new_model
        self.enabled, self.support = True, support
        self.reference_rng = reference.paired["rng_chain"] if reference else None
        self.condition_initialization = private_identity(self.model)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("R04 parameter enumeration differs")
        self.optimizer = type(self.optimizer)(self.model.parameters(), **self.optimizer.defaults)

    @property
    def identity(self):
        return {**super().identity, "schema": "multidag_cl_v2_r04_checkpoint_v1",
                "source_condition_initialization": self.condition_initialization}

    def train_step(self, batch):
        index = self.optimizer_steps
        if index >= UPDATES:
            raise ValueError("R04 optimizer budget exhausted")
        started = perf_counter()
        before = json_identity(training_rng_identity(self.device))
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            output, ce = self.forward_batch(batch, split="train")
        after = json_identity(training_rng_identity(self.device))
        if (calls != [{"shape": [*output.mask.shape, 300], "training": True}]
                or self.reference_rng is not None and [before, after, calls] != self.reference_rng[index]):
            raise ValueError("R04 Dropout or RNG differs from V1")
        losses, counts = objectives(output, batch["labels"].to(self.device), ce)
        stats = learning_statistics(output)
        expected = self.support[index] if self.support is not None else None
        if expected is not None and (expected["dialogue_ids"] != list(batch["dialogue_ids"])
                or expected["batch_sha256"] != json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"])))
                or expected["targets"] != counts["hard_ce"] or expected["support"] != stats["same_support"]):
            raise ValueError("R04 batch differs from the static Train tape or support")
        if (not all(torch.isfinite(value) for value in losses.values())
                or self.formal_train_dev and len(set(counts.values())) != 1):
            raise ValueError("nonfinite L0 or invalid formal L0 support")
        losses["objective"].backward()
        matrices = {name: getattr(self.model, name) for name in NEW_NAMES}
        stats["gradient_before_clip"] = {name: float(p.grad.detach().norm()) for name, p in matrices.items()}
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        stats["gradient_after_clip"] = {name: float(p.grad.detach().norm()) for name, p in matrices.items()}
        self.optimizer.step()
        stats["weight_after_update"] = {name: float(p.detach().norm()) for name, p in matrices.items()}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if json_identity(training_rng_identity(self.device)) != after:
            raise ValueError("R04 diagnostics, backward or optimizer advanced the frozen RNG")
        record = {"step": index + 1, "valid_targets": counts["hard_ce"], "denominators": counts,
                  **{key: float(value.detach()) for key, value in losses.items()}, "source_condition": stats,
                  "gradient_norm": norm, "clipped": norm > clip, "dropout": calls,
                  "rng_before_sha256": before, "rng_after_sha256": after, "update_seconds": perf_counter() - started}
        check_update(record, enabled=True, expected_support=expected["support"] if expected else None)
        self.optimizer_steps += 1
        return record

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds)
        return TrainDevRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        previous = json_identity(self.initialization["first_update_rng"])
        for epoch in checkpoint["history"]:
            for step in epoch["steps"]:
                index = step["step"] - 1
                check_update(step, enabled=True, expected_support=self.support[index]["support"] if self.support else None)
                if step["rng_before_sha256"] != previous or (self.reference_rng is not None and step_rng(step) != self.reference_rng[index]):
                    raise ValueError("R04 checkpoint RNG continuity differs")
                previous = step["rng_after_sha256"]


def make_runtime(datasets, *, experiment, data_identity, git_head, synthetic, enabled, reference=None, support=None):
    if type(enabled) is not bool:
        raise TypeError("R04 runtime requires a boolean switch")
    common = dict(experiment=experiment, data_identity=data_identity, git_head=git_head, synthetic=synthetic)
    if enabled:
        return Runtime(datasets, **common, reference=reference, support=support)
    if not synthetic:
        raise ValueError("the frozen V1 is the formal comparator")
    runtime = CandidateRuntime(PRODUCT, datasets, **common)
    runtime.enabled = False
    return runtime


def completed(runtime, run, *, epochs):
    if not runtime.enabled:
        return read_completed(runtime, run, epochs=epochs)
    result = read_json(run / "result.json")
    validate_hold(result)
    directory = run / "checkpoints"
    files = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
    if (read_json(run / "run_identity.json") != _epoch_identity(runtime, epochs)
            or result["experiment"] != runtime.experiment or result["initialization"] != runtime.initialization
            or result["synthetic_only"] != runtime.synthetic_only or result["endpoint_epoch"] != epochs
            or result["optimizer_steps"] != epochs * runtime.steps_per_epoch
            or (result["parameter_count"], result["deployment_parameter_count"]) != PARAMETERS
            or result["checkpoints"] != {name: sha256_file(directory / name) for name in files}
            or result["checkpoint_paths"] != {name: (directory / name).as_posix() for name in files}):
        raise ValueError("completed R04 checkpoint identity differs")
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_checkpoint(last)
    runtime.validate_checkpoint(best)
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != epochs or best["epoch"] != result["best_epoch"] or selected != best["epoch"]
            or last["history"] != result["history"] or last["batch_pairing"] != result["batch_pairing"]
            or best["history"] != last["history"][:selected] or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][selected - 1]["dev"] != result["Best"]["metrics"]
            or _state_identity(best["model_state_dict"]) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise ValueError("completed R04 endpoint or selected checkpoint differs")
    runtime.model.load_state_dict(best["model_state_dict"])
    if _state_identity(cpu_snapshot(runtime.model.deployment().state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the strict R04 projection of Best")
    return result
