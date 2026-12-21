"""Pair each training intervention with the unmodified square-root history model."""
from hashlib import sha256
from math import isclose, isfinite
from time import perf_counter

import torch

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.runtime import Routing, check_step
from scripts.runtime.multidag_cl_source_mass import model as baseline
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from .learning import separation
from .spec import ARMS, DROP, PLAN, SEED, WEIGHT


def graph(mode):
    require(mode in ARMS, "unknown representation study arm")
    return "speaker" if mode == "speaker" else "mass"


def meld_model(mode, seed=SEED):
    return baseline.MeldModel(graph(mode), seed=seed)


def locked_inputs(inputs, mode, index, *, meld):
    """One independent feature mask per dialogue and modality, shared across positions.

    Use the original nonzero pattern to preserve missing-modality semantics on MELD.
    A completely erased sparse row falls back to the original observation.
    """
    if mode not in ("locked", "joint"):
        return inputs
    require(type(index) is int and index >= 0, "invalid update index")
    transformed = dict(inputs)
    for name in ("text", "audio", "visual"):
        key = name if meld else name + "_features"
        x = inputs[key]
        token = f"locked/v1/{SEED}/{int(meld)}/{index}/{name}".encode("ascii")
        seed = int.from_bytes(sha256(token).digest()[:8], "little")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        keep = torch.rand((x.size(0), 1, x.size(-1)), generator=generator, device="cpu") >= DROP
        perturbed = x * keep.to(x.device) / (1.0 - DROP)
        transformed[key] = torch.where(perturbed.ne(0).any(-1, keepdim=True), perturbed, x)
    return transformed


def augment(loss, current, labels, valid, mode, classes, index):
    detail = {"index": index, "base": float(loss.detach()), "locked": mode in ("locked", "joint")}
    if mode in ("prototype", "contrast", "neutral", "joint"):
        penalty, support = separation(current, labels, valid, mode, classes)
        detail.update(penalty=float(penalty.detach()), **support)
        loss = loss + WEIGHT * penalty
    return loss, {"representation": detail}


def validate_detail(detail, mode, index, total, classes, targets=None):
    required = {"index", "base", "locked"}
    require(isfinite(total) and total >= 0 and type(detail["index"]) is int and detail["index"] == index
            and detail["locked"] is (mode in ("locked", "joint"))
            and isfinite(detail["base"]) and detail["base"] >= 0, "invalid representation update")
    expected = detail["base"]
    if mode in ("prototype", "contrast", "neutral", "joint"):
        required |= {"penalty", "valid", "eligible"}
        valid, eligible = detail["valid"], detail["eligible"]
        penalty = detail["penalty"]
        require(len(valid) == len(eligible) == classes and sum(valid) > 0 and
                all(type(a) is type(b) is int and 0 <= b <= a for a, b in zip(valid, eligible))
                and (targets is None or sum(valid) == targets) and isfinite(penalty) and penalty >= 0
                and (sum(eligible) > 0 or penalty == 0), "invalid separation support")
        expected += WEIGHT * penalty
    require(set(detail) == required and isclose(total, expected, rel_tol=1e-6, abs_tol=1e-7),
            "objective does not match the registered terms")


def validate_iemo(row, mode, batch, signature, index):
    if mode in ("speaker", "mass"):
        return check_step(row, mode, batch, signature, index)
    native = dict(row)
    detail = native.pop("representation")
    validate_detail(detail, mode, index, row["objective"], 6, batch["targets"])
    native["objective"] = detail["base"]
    check_step(native, mode, batch, signature, index)


def probe_loss(trial, inputs, labels):
    mode = trial.trajectory
    out = trial.model(**locked_inputs(inputs, mode, 0, meld=False))
    ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
    losses, counts = objectives(out, labels, ce)
    return augment(losses["objective"], out.h_ta[..., :trial.model.graph_width],
                   labels, out.mask, mode, 6, 0)[0], counts


class IemoTrial(Routing):
    modes = tuple(ARMS)
    model_type = staticmethod(lambda seed, mode: baseline.Candidate(seed, graph(mode)))
    protocol = PLAN["schema"]
    validate_update_row = staticmethod(validate_iemo)

    def _take_step(self, batch):
        mode, index = self.trajectory, self.optimizer_steps
        if mode in ("speaker", "mass"):
            return super()._take_step(batch)
        if not index:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        before = rng_digest(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            out, ce = self.forward_batch(locked_inputs(batch, mode, index, meld=False), split="train")
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(out, labels, ce)
        require(set(counts.values()) == {self.batches[index]["targets"]}, "unexpected training support")
        losses["objective"], extra = augment(losses["objective"], out.h_ta[..., :self.model.graph_width],
                                             labels, out.mask, mode, 6, index)
        require(torch.isfinite(losses["objective"]), "nonfinite training objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{k: float(v.detach()) for k, v in losses.items()}, **extra, "gradient_norm": norm,
                "clipped": norm > clip, "dropout": calls, "rng_before_sha256": before,
                "rng_after_sha256": rng_digest(self.device), "update_seconds": perf_counter() - start}


def meld_step(model, args, labels, mode, index):
    if mode in ("speaker", "mass"):
        return paired.objective(model(**args), labels, args), {}
    out = model(**locked_inputs(args, mode, index, meld=True), return_current=True)
    loss, detail = augment(paired.objective(out, labels, args), out["current"], labels,
                           args["mask"], mode, 7, index)
    validate_detail(detail["representation"], mode, index, float(loss.detach()), 7, int(args["mask"].sum()))
    return loss, detail
