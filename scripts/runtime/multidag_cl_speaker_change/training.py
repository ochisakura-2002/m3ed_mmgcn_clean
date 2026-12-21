"""Paired classification and soft class overlap on the speaker-origin decoder."""
from math import isclose, isfinite, sqrt
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_representation import training as previous
from scripts.runtime.multidag_cl_role_history.runtime import Routing, check_step
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from .champion import iemocap_epoch
from .model import candidate
from .spec import ARMS, AVERAGES, OVERLAP_ARMS, OVERLAP_WEIGHT, PLAN, extra, parameter_counts


def additional_state(model, mode, *, meld=False):
    extension = [(name, p) for name, p in model.named_parameters() if name.startswith(("decoder.", "change."))]
    count = sum(p.numel() for _, p in extension)
    require(count == extra(mode, meld), "unregistered architecture parameter count")
    return dict(count=count, initial=paired.initial_hash(model))


def paired_backbone(reference, trial):
    expected = list(reference.named_parameters())
    shared = [(k, v) for k, v in trial.named_parameters() if not k.startswith(("decoder.", "change."))]
    require([k for k, _ in shared] == [k for k, _ in expected]
            and all(torch.equal(a, b) for (_, a), (_, b) in zip(shared, expected)),
            "shared backbone parameters do not match the previous model")


def support_overlap(logits, labels, mask):
    """One-vs-rest soft Dice using batch support, not Dev class proportions."""
    z = logits[mask]
    probabilities = z.softmax(-1)
    actual = F.one_hot(labels[mask], num_classes=z.size(1)).to(probabilities.dtype)
    counts = actual.sum(0)
    predicted = probabilities.sum(0)
    hits = (probabilities * actual).sum(0)
    weights = counts.sqrt()
    dice = 2 * hits / (counts + predicted).clamp_min(1)
    value = (1 - (weights * dice).sum() / weights.sum().clamp_min(1)).clamp_min(0)
    return value, {"predicted": predicted.detach().tolist(), "hits": hits.detach().tolist(),
                   "loss": float(value.detach())}


def augmented(mode, parts, logits, labels, mask, index, base, first_ce):
    loss, detail = previous.augment(base, parts["current"], labels, mask, "prototype", logits.size(-1), index)
    terms = dict(first=float(first_ce.detach()))
    if mode in OVERLAP_ARMS:
        penalty, terms["soft_dice"] = support_overlap(logits, labels, mask)
        loss = loss + OVERLAP_WEIGHT * penalty
    detail["decoder"] = terms
    return loss, detail


def validate_terms(row, mode, index, classes, total, targets=None):
    require(mode in ARMS[2:], "unknown role decoder training mode")
    detail = row["representation"]
    expected = detail["base"] + previous.WEIGHT * detail["penalty"]
    previous.validate_detail(detail, "prototype", index, expected, classes, targets)
    terms = row["decoder"]
    fields = {"first"}
    if classes == 7:
        fields.add("text_av_ce")
        aux = terms["text_av_ce"]
        require(isfinite(aux) and aux >= 0 and isclose(
                terms["first"] + PLAN["meld"]["auxiliary_weight"] * aux,
                detail["base"], rel_tol=1e-6, abs_tol=1e-6), "MELD main and auxiliary losses disagree")
    if mode in OVERLAP_ARMS:
        fields.add("soft_dice")
        counts = detail["valid"]
        dice = terms["soft_dice"]
        pred, hits = dice["predicted"], dice["hits"]
        require(set(dice) == {"predicted", "hits", "loss"} and len(pred) == len(hits) == classes
                and all(isfinite(x) and x >= 0 for x in pred + hits)
                and all(n + p - sum(counts) - 1e-4 <= h <= min(n, p) + 1e-4
                        for h, n, p in zip(hits, counts, pred))
                and isclose(sum(pred), sum(counts), rel_tol=1e-6, abs_tol=1e-5),
                "soft confusion counts mismatch")
        weights = [sqrt(n) for n in counts]
        score = sum(2*w*h / (n+p) for w, h, n, p in zip(weights, hits, counts, pred) if n) / sum(weights)
        require(0 <= dice["loss"] <= 1 and isclose(1-score, dice["loss"], abs_tol=1e-6),
                "soft overlap loss does not match probabilities")
        expected += OVERLAP_WEIGHT * dice["loss"]
    require(set(terms) == fields and isfinite(terms["first"]) and terms["first"] >= 0
            and detail["base"] >= terms["first"] - 1e-6
            and isclose(expected, total, abs_tol=1e-6, rel_tol=1e-6), "role decoder objective mismatch")


def validate_iemo(row, mode, batch, signature, index):
    if mode in ("speaker", "prototype"):
        return previous.validate_iemo(row, mode, batch, signature, index)
    validate_terms(row, mode, index, 6, row["objective"], batch["targets"])
    native = dict(row)
    require(native.pop("decoder")["first"] == native["hard_ce"], "wrong primary classification term")
    native["objective"] = native.pop("representation")["base"]
    check_step(native, mode, batch, signature, index)


def probe_loss(trial, inputs, labels):
    if trial.trajectory in ("speaker", "prototype"):
        return previous.probe_loss(trial, inputs, labels)
    out = trial.model(**inputs)
    ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
    losses, counts = objectives(out, labels, ce)
    loss, _ = augmented(trial.trajectory, out.interactions, out.logits_ta,
                        labels, out.mask, 0, losses["objective"], ce)
    return loss, counts


class IemoTrial(previous.IemoTrial):
    modes = tuple(ARMS)
    model_type = staticmethod(candidate)
    protocol = PLAN["schema"]
    validate_update_row = staticmethod(validate_iemo)

    def check_pairing(self, model):
        paired_backbone(self.model, model)
        meta = additional_state(model, self.trajectory)
        self.experiment["architecture"] = meta
        self.registered_parameter_counts = parameter_counts(self.trajectory)
        self.parameter_count = sum(p.numel() for p in model.parameters())
        self.deployment_parameter_count = sum(p.numel() for p in model.deployment().parameters())
        require((self.parameter_count, self.deployment_parameter_count) == self.registered_parameter_counts,
                "role decoder model parameter budget mismatch")

    def diagnose(self):
        # The inherited eval-mode gradient probe differentiates the original
        # three losses w.r.t. live trainable parameters, never the EMA buffers.
        if not getattr(self.model, "averaging", False):
            return super().diagnose()
        self.model.averaging = False
        try:
            return super().diagnose()
        finally:
            self.model.averaging = True

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        if self.trajectory in AVERAGES:
            require(checkpoint["model_state_dict"]["average_steps"].item() == checkpoint["optimizer_steps"],
                    "averaged IEMOCAP checkpoint is stale")

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        improved = super().save_epoch(directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)
        if improved:
            iemocap_epoch(directory.parent, self.trajectory, epoch, self.history[-1]["dev"])
        return improved

    def resume(self, path):
        ck = super().resume(path)
        from scripts.runtime.multidag_cl_e1.runtime import _state_identity
        from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint

        selected = ck["best_checkpoint"]
        best = selected["epoch"]
        published = load_checkpoint(path.parent / "best_model.pt", torch.device("cpu"))
        self.validate_checkpoint(published)
        require(published["epoch"] == best and published["history"] == selected["history"]
                and _state_identity(published["model_state_dict"]) == _state_identity(selected["model_state_dict"]),
                "restored Best differs from committed Last")
        iemocap_epoch(path.parent.parent, self.trajectory, best, self.history[best - 1]["dev"])
        return ck

    def _take_step(self, batch):
        mode, index = self.trajectory, self.optimizer_steps
        if mode in ("speaker", "prototype"):
            return super()._take_step(batch)
        if not index:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        before = rng_digest(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            out, ce = self.forward_batch(batch, split="train")
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(out, labels, ce)
        require(set(counts.values()) == {self.batches[index]["targets"]}, "unexpected training support")
        losses["objective"], extra = augmented(mode, out.interactions, out.logits_ta,
                                              labels, out.mask, index, losses["objective"], ce)
        require(torch.isfinite(losses["objective"]), "nonfinite training objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        self.model.update_average(index, self.steps_per_epoch)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{k: float(v.detach()) for k, v in losses.items()}, **extra, "gradient_norm": norm,
                "clipped": norm > clip, "dropout": calls, "rng_before_sha256": before,
                "rng_after_sha256": rng_digest(self.device), "update_seconds": perf_counter() - start}


def post_step(model, index, steps_per_epoch):
    if getattr(model, "averaging", False):
        model.update_average(index, steps_per_epoch)


def meld_step(model, args, labels, mode, index):
    if mode in ("speaker", "prototype"):
        return previous.meld_step(model, args, labels, mode, index)
    out = model(**args, return_current=True)
    valid = args["mask"]
    first = F.cross_entropy(out["logits"][valid], labels[valid])
    av = valid & (args["audio"].ne(0).any(-1) | args["visual"].ne(0).any(-1))
    text = F.cross_entropy(out["text_logits"][valid], labels[valid])
    extra = (F.cross_entropy(out["av_logits"][av], labels[av]) if av.any()
             else 0 * out["av_logits"].sum())
    auxiliary = text + extra
    base = first + PLAN["meld"]["auxiliary_weight"] * auxiliary
    loss, detail = augmented(mode, out, out["logits"], labels, valid, index, base, first)
    detail["decoder"]["text_av_ce"] = float(auxiliary.detach())
    validate_terms(detail, mode, index, 7, float(loss.detach()), int(valid.sum()))
    return loss, detail


def read_completed(runtime, run, *, epochs):
    """Keep the frozen historical reader intact. Validate all sizes against this architecture."""
    from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
    from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
    from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
    from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
    from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
    from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot

    result = read_json(run / "result.json")
    validate_hold(result)
    expected_sizes = parameter_counts(runtime.trajectory)
    directory = run / "checkpoints"
    files = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
    if (read_json(run / "run_identity.json") != _epoch_identity(runtime, epochs)
            or result["experiment"] != runtime.experiment or result["initialization"] != runtime.initialization
            or result["synthetic_only"] != runtime.synthetic_only or result["endpoint_epoch"] != epochs
            or result["optimizer_steps"] != epochs * runtime.steps_per_epoch
            or (result["parameter_count"], result["deployment_parameter_count"]) != expected_sizes
            or result["checkpoints"] != {name: sha256_file(directory / name) for name in files}
            or result["checkpoint_paths"] != {name: (directory / name).as_posix() for name in files}):
        raise ValueError("completed candidate result/checkpoint identity differs")
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_last(last)
    runtime.validate_checkpoint(best)
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != epochs or best["epoch"] != result["best_epoch"] or selected != best["epoch"]
            or best["history"] != last["history"][:selected]
            or last["history"] != result["history"] or last["batch_pairing"] != result["batch_pairing"]
            or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][selected - 1]["dev"] != result["Best"]["metrics"]
            or _state_identity(best["model_state_dict"]) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise ValueError("candidate endpoint or selector differs from committed checkpoint")
    if runtime.trajectory in AVERAGES:
        # The old routing log's ema_updates belongs to R3's independent shadow.
        # Report the actual R14 buffers from the verified serialized models.
        result["moving_average_steps"] = {
            "selected": int(best["model_state_dict"]["average_steps"].item()),
            "last": int(last["model_state_dict"]["average_steps"].item())}
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    if _state_identity(cpu_snapshot(runtime.model.deployment().state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the strict main-path projection of Best")
    return result
