"""Independent AdamW lanes, matched dropout and a single deployed decision path."""
from math import isclose, isfinite
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_representation import training as previous
from scripts.runtime.multidag_cl_speaker_bands import training as base
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from .champion import iemocap_epoch
from .model import candidate
from .spec import ARMS, CONTROLS, NEW, PAIRED, VIEWS, PLAN, SLOW, extra, parameter_counts


def additional_state(model, mode, *, meld=False):
    count = sum(p.numel() for p in model.parameters()) - parameter_counts("prototype", meld)[0]
    require(count == extra(mode, meld), "unregistered architecture parameter count")
    return dict(count=count, initial=paired.initial_hash(model))


def paired_backbone(reference, trial):
    original = dict(reference.named_parameters())
    actual = dict(trial.named_parameters())
    require(original.keys() <= actual.keys()
            and all(k.startswith(("decoder.", "change.", "peer.")) for k in actual.keys() - original.keys())
            and all(torch.equal(actual[k], v) for k, v in original.items()), "backbone pairing changed")
    if hasattr(trial, "peer"):
        peer = dict(trial.peer.named_parameters())
        require(original.keys() == peer.keys() and all(torch.equal(peer[k], v) for k, v in original.items()),
                "independent backbone differs at initialization")


def rate(mode, index, steps):
    require(mode in ARMS and index >= 0 and steps > 0, "invalid cooling schedule")
    if mode in CONTROLS:
        return base.rate(mode, index, steps)
    schedule = PLAN["cooling"]
    if index < schedule["after_epoch"] * steps:
        return PLAN["meld"]["lr"]
    return schedule["lr"] * (schedule["slow_factor"] if mode in SLOW else 1.)


def optimizer_step(optimizer, mode, index, steps, detail):
    if mode in CONTROLS:
        return base.optimizer_step(optimizer, mode, index, steps, detail)
    lr = rate(mode, index, steps)
    groups = optimizer.param_groups
    initial = TRAINING["learning_rate"]
    require(groups and all(g["lr"] == initial for g in groups), "unexpected initial learning rate")
    try:
        for g in groups:
            g["lr"] = lr
        detail["learning_rate"] = groups[0]["lr"]
        optimizer.step()
    finally:
        for g in groups:
            g["lr"] = initial


def finish_step(model, index, steps):
    if (index + 1) % steps == 0 and hasattr(model, "finish_epoch"):
        model.finish_epoch((index + 1) // steps)


def clip_gradients(model, mode, detail):
    # Joint clipping of the two independent objectives would couple the lanes.
    clip = TRAINING["gradient_clip"]

    def norm(params):
        return torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)

    if mode not in PAIRED and mode != "side":
        return norm(model.parameters())
    prefix = "peer." if mode in PAIRED else "change."
    primary = norm([v for k, v in model.named_parameters() if not k.startswith(prefix)])
    other = norm([v for k, v in model.named_parameters() if k.startswith(prefix)])
    detail["branch"]["clip_norms"] = [float(primary), float(other)]
    return torch.maximum(primary, other)


def _loss(mode, out, labels, mask, index, *, meld, args=None, ce=None):
    if meld:
        logits = out["logits"]
        ce = F.cross_entropy(logits[mask], labels[mask])
        av = mask & (args["audio"].ne(0).any(-1) | args["visual"].ne(0).any(-1))
        text = F.cross_entropy(out["text_logits"][mask], labels[mask])
        extra_ce = (F.cross_entropy(out["av_logits"][av], labels[av]) if av.any()
                    else 0 * out["av_logits"].sum())
        auxiliary = text + extra_ce
        losses, counts, features = {"objective": ce + PLAN["meld"]["auxiliary_weight"] * auxiliary}, {}, out
    else:
        if ce is None:
            ce, _ = masked_cross_entropy(out.logits_ta, labels, mask)
        logits, features = out.logits_ta, out.interactions
        losses, counts = objectives(out, labels, ce)
    label = mode if mode in CONTROLS else "delta"
    losses["objective"], details = base.augmented(label, features, logits, labels, mask, index,
                                                  losses["objective"], ce)
    if meld:
        details["decoder"]["text_av_ce"] = float(auxiliary.detach())
    return losses, counts, details


def _alternate(model, mode, args):
    if mode not in VIEWS + PAIRED:
        return None
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        return model.alternate(**args)


def _combine(mode, primary, secondary, labels, mask, index, *, meld, args=None, ce=None):
    losses, counts, details = _loss(mode, primary, labels, mask, index, meld=meld, args=args, ce=ce)
    if secondary is None:
        return losses, counts, details
    main = losses["objective"]
    branch = details["branch"] = dict(primary=float(main.detach()))
    if mode == "side":
        logits = secondary["logits"] if meld else secondary.logits_ta
        aux = F.cross_entropy(logits[mask], labels[mask])
    else:
        second, other_counts, terms = _loss(mode, secondary, labels, mask, index, meld=meld, args=args)
        require(counts == other_counts, "secondary support differs")
        aux = second["objective"]
        branch["terms"] = terms
    branch["alternate"] = float(aux.detach())
    losses["objective"] = (main + aux) * (0.5 if mode == "shared" else 1.)
    return losses, counts, details


def _unpack(row, mode, index, classes, field, targets=None):
    native = dict(row)
    if mode in PAIRED + VIEWS:
        branch = native.pop("branch")
        first, second = branch["primary"], branch["alternate"]
        fields = {"primary", "alternate"}
        if mode != "side":
            fields.add("terms")
            base.validate_terms(branch["terms"], "delta", index, classes, second, targets)
            for key in ("valid", "eligible"):
                require(branch["terms"]["representation"][key] == row["representation"][key],
                        "unpaired class support")
        if mode != "shared":
            fields.add("clip_norms")
            norms = branch["clip_norms"]
            require(len(norms) == 2 and max(norms) == row["gradient_norm"]
                    and all(isfinite(x) and x >= 0 for x in norms), "invalid independent clipping")
        scale = 0.5 if mode == "shared" else 1.0
        require(set(branch) == fields and isfinite(second) and second >= 0 and
                isclose(row[field], (first + second) * scale, rel_tol=1e-6, abs_tol=1e-6),
                "inconsistent joint objective")
        native[field] = first
    else:
        require("branch" not in row, "unexpected extra branch")
    return native


def validate_iemo(row, mode, batch, signature, index):
    native = _unpack(row, mode, index, 6, "objective", batch["targets"])
    base.validate_iemo(native, mode if mode in CONTROLS else "delta", batch, signature, index)


def validate_meld(row, mode, index):
    native = _unpack(row, mode, index, 7, "loss")
    base.validate_terms(native, mode if mode in CONTROLS else "delta", index, 7, native["loss"])


def probe_loss(trial, inputs, labels):
    if trial.trajectory in CONTROLS:
        return base.probe_loss(trial, inputs, labels)
    other = _alternate(trial.model, trial.trajectory, inputs)
    out = trial.model(**inputs)
    losses, counts, _ = _combine(trial.trajectory, out, other, labels, out.mask, 0, meld=False)
    return losses["objective"], counts


def meld_step(model, args, labels, mode, index):
    if mode in CONTROLS:
        return base.meld_step(model, args, labels, mode, index)
    other = _alternate(model, mode, dict(args, return_current=True))
    out = model(**args, return_current=True)
    losses, _, detail = _combine(mode, out, other, labels, args["mask"], index, meld=True, args=args)
    return losses["objective"], detail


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
                "causal graph parameter budget mismatch")

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        if self.trajectory in ("merge", "guard"):
            from .audit import record_pair
            record_pair(self, directory, epoch)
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
        self.model.train()
        other = _alternate(self.model, mode, checked_input(batch, self.device))
        with observe_dropout(self.model.classifier[4]) as calls:
            out, ce = self.forward_batch(batch, split="train")
        labels = batch["labels"].to(self.device)
        losses, counts, extra = _combine(mode, out, other, labels, out.mask, index, meld=False, ce=ce)
        require(set(counts.values()) == {self.batches[index]["targets"]}, "unexpected training support")
        require(torch.isfinite(losses["objective"]), "nonfinite training objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(clip_gradients(self.model, mode, extra))
        optimizer_step(self.optimizer, mode, index, self.steps_per_epoch, extra)
        finish_step(self.model, index, self.steps_per_epoch)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{k: float(v.detach()) for k, v in losses.items()}, **extra, "gradient_norm": norm,
                "clipped": norm > clip, "dropout": calls, "rng_before_sha256": before,
                "rng_after_sha256": rng_digest(self.device), "update_seconds": perf_counter() - start}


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
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    if _state_identity(cpu_snapshot(runtime.model.deployment().state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the strict main-path projection of Best")
    return result
