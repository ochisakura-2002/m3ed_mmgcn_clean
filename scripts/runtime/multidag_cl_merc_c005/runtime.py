"""C005 objective, optimizer binding and endpoint evidence in the native runtime."""

from math import isclose
from time import perf_counter

import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.merc_c005.model import ARM, CONDITIONAL_WEIGHT, PARAMETERS, gather_previous, make_model
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    CandidateRuntime, checked_input, objectives, observe_dropout,
)
from scripts.runtime.multidag_cl_deep_integrated_003.spec import ENDPOINT, TRAINING
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import FusionAuditRuntime, state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_merc_c004.runtime import Runtime as C004Runtime, signature
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy


def edge_losses(output, labels, *, include_joint=False):
    edges = output.has_previous
    current = labels[edges]
    previous = gather_previous(labels, output.previous)[edges]
    index = torch.arange(current.numel(), device=current.device)
    # The current unary is constant down the selected column. Omit it here so
    # the reverse conditional has no direct gradient into the current unary.
    reverse_scores = (output.previous_unary[edges] + output.potential[edges][index, :, current])
    conditional = -reverse_scores.log_softmax(-1)[index, previous]
    if not include_joint:
        return conditional, None
    scores = output.pair_scores[edges]
    joint = scores.flatten(-2).log_softmax(-1).reshape_as(scores)
    return conditional, -joint[index, previous, current]


def joint_objective(output, labels, hard_ce):
    losses, counts = objectives(output, labels, hard_ce)
    conditional, _ = edge_losses(output, labels)
    n = counts["hard_ce"]
    conditional_ce = conditional.sum() / n
    weighted = CONDITIONAL_WEIGHT * conditional_ce
    losses.update(conditional_ce=conditional_ce, weighted_conditional_ce=weighted,
                  objective=losses["objective"] + weighted)
    counts.update(conditional_ce=n, edge_support=conditional.numel())
    return losses, counts


def endpoint_rows(batch, output):
    mask, edges = output.mask, output.has_previous
    labels = batch["labels"].to(mask.device)
    conditional, joint = edge_losses(output, labels, include_joint=True)
    main = F.cross_entropy(output.logits_ta[mask], labels[mask], reduction="none")
    edge_main = F.cross_entropy(output.logits_ta[edges], labels[edges], reduction="none")
    pair_probability = output.pair_scores[edges].flatten(-2).softmax(-1).reshape(-1, 6, 6)
    fields = {"u": output.unary, "u_r": output.previous_unary, "availability": output.availability,
              "edge_support": output.edge_support, "coefficients": output.coefficients,
              "potential": output.potential, "correction": output.correction, "z": output.logits_ta,
              **output.interactions}
    values = {name: value[mask].cpu().tolist() for name, value in fields.items()}
    values.update(main_nll=main.cpu().tolist())
    # Current and strictly earlier graph contributions are kept separate, in
    # the native concatenated readout order for all four layers.
    for name in ("current", "strict"):
        readout = output.readout_components[name][mask].unflatten(-1, (4, 384))
        values[f"{name}_readout_norm_by_layer"] = readout.norm(dim=-1).cpu().tolist()
    previous_positions = output.previous[mask].cpu().tolist()
    edge_values = iter(zip(pair_probability.cpu().tolist(), conditional.cpu().tolist(), joint.cpu().tolist(),
                           (joint - edge_main - conditional).cpu().tolist()))
    rows = []
    denominator = int(mask.sum())
    for did, uids, y, speakers in zip(batch["dialogue_ids"], batch["utterance_ids"], batch["labels"].tolist(),
                                      batch["speaker_ids_int"].tolist()):
        slots = {}
        for position, (uid, label, speaker) in enumerate(zip(uids, y, speakers)):
            i = len(rows)
            r = previous_positions[i] - 1
            fields = {k: v[i] for k, v in values.items()}
            pi, cond, pair, residual = next(edge_values) if r >= 0 else (None, None, None, None)
            fields.update(previous_position=r if r >= 0 else None, previous_utterance_id=uids[r] if r >= 0 else None,
                          previous_label=y[r] if r >= 0 else None, has_previous=r >= 0, valid=True,
                          main_denominator=denominator, pi=pi, conditional_nll=cond, joint_nll=pair,
                          chain_residual=residual)
            rows.append({"dialogue_id": did, "utterance_id": uid, "position": position, "speaker": speaker,
                         "slot": slots.setdefault(speaker, len(slots)), "true_label": label, "c005": fields})
    return rows


class Runtime(C004Runtime):
    def __init__(self, data, *, experiment, data_identity, git_head, synthetic, reference=None, ledger=None):
        CandidateRuntime.__init__(self, PRODUCT, data, experiment=experiment, data_identity=data_identity,
                                  git_head=git_head, device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                                  historical_pairing=reference.paired["pairing"] if reference else None)
        self.reference_rng = reference.paired["rng_chain"] if reference else None
        native_init = self.initialization
        if reference and json_identity(native_init) != json_identity(reference.paired["p"]["initialization"]):
            raise ValueError("V1 initialization or first-update RNG differs")
        if experiment.get("arm") != ARM or experiment.get("enabled") is not True:
            raise ValueError("C005 runtime requires the enabled C005 configuration")
        native = self.model
        original = list(native.named_parameters())
        self.model = make_model(enabled=True, native=native)
        self.model.audit_config = native.audit_config
        self.arm = ARM
        named = list(self.model.named_parameters())
        shared, extra = named[:len(original)], named[len(original):]
        if ([(k, id(p)) for k, p in original] != [(k, id(p)) for k, p in shared]
                or [k for k, _ in extra] != ["association.weight", "association.bias"]
                or any(torch.count_nonzero(p) for _, p in extra)):
            raise ValueError("C005 changed the native parameter prefix or zero initialization")
        config = TRAINING
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config["learning_rate"],
                                          betas=tuple(config["betas"]), eps=config["eps"],
                                          weight_decay=config["weight_decay"], foreach=config["foreach"])
        self.check_optimizer()
        self.parameter_count = sum(p.numel() for _, p in named)
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("C005 parameter enumeration differs from the scientific contract")
        tensors = {k: p.detach().cpu() for k, p in named}
        self.initialization = {**native_init, "native_all_sha256": native_init["all_sha256"],
                               "all_sha256": state_digest(tensors),
                               "association_sha256": state_digest({k: tensors[k] for k, _ in extra})}
        if (state_digest({k: tensors[k] for k, _ in original}) != native_init["all_sha256"]
                or training_rng_identity(self.device) != native_init["first_update_rng"]
                or self.optimizer.state or self.optimizer_steps):
            raise ValueError("C005 changed shared initialization, optimizer progress or RNG")
        self.diagnostic_batch = collate([self.dataset("train")[0]])
        self.ledger, self.deadline, self._endpoint_rows = ledger, None, None

    @property
    def identity(self):
        return {**super().identity, "schema": "merc_c005_checkpoint_v1"}

    def check_optimizer(self):
        expected = [id(p) for p in self.model.parameters()]
        actual = [id(p) for group in self.optimizer.param_groups for p in group["params"]]
        if len(self.optimizer.param_groups) != 1 or actual != expected or len(set(actual)) != len(expected):
            raise ValueError("C005 AdamW parameter identities or order differ")

    def update_objective(self, batch, *, match_rng=True):
        before = json_identity(training_rng_identity(self.device))
        with observe_dropout(self.model.classifier[4]) as calls:
            output, ce = self.forward_batch(batch, split="train")
        losses, counts = joint_objective(output, batch["labels"].to(self.device), ce)
        after = json_identity(training_rng_identity(self.device))
        receipt = [before, after, calls]
        if (calls != [{"shape": [*output.mask.shape, 300], "training": True}]
                or match_rng and self.reference_rng is not None and receipt != self.reference_rng[self.optimizer_steps]
                or not self.synthetic_only and any(count != counts["hard_ce"] for key, count in counts.items()
                                                   if key != "edge_support")):
            raise ValueError("C005 dropout, historical RNG or objective denominators differ")
        if not all(torch.isfinite(loss) for loss in losses.values()):
            raise ValueError("nonfinite C005 objective")
        return losses, counts, receipt

    def train_step(self, batch):
        start = perf_counter()
        if self.deadline is not None and start >= self.deadline:
            raise ValueError("user-approved GPU budget exhausted")
        if self.optimizer_steps == 0:
            self.initial_diagnostics = self.diagnose()
        self.optimizer.zero_grad(set_to_none=True)
        losses, counts, (before, after, calls) = self.update_objective(batch)
        edges = counts.pop("edge_support")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        if self.ledger is not None:
            write_json_atomic(self.ledger, {"recipe": json_identity(self.experiment), "step": self.optimizer_steps + 1})
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                "edge_support": edges, **{key: float(value.detach()) for key, value in losses.items()},
                "gradient_norm": norm, "clipped": norm > clip, "dropout": calls, "rng_before_sha256": before,
                "rng_after_sha256": after, "update_seconds": perf_counter() - start}

    def diagnose(self):
        batch = self.diagnostic_batch
        rng, training = training_rng_identity(self.device), self.model.training
        try:
            self.model.eval()
            with torch.enable_grad():
                output = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                labels = batch["labels"].to(self.device)
                ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
                losses, counts = joint_objective(output, labels, ce)
                keys = ("hard_ce", "weighted_text_ce", "weighted_extra_ce", "weighted_conditional_ce")
                gradient = {}
                named = tuple(self.model.named_parameters())
                for key in keys:
                    values = torch.autograd.grad(losses[key], tuple(p for _, p in named),
                                                 retain_graph=key != keys[-1], allow_unused=True)
                    squares = {}
                    for (name, _), grad in zip(named, values):
                        group = name.split(".", 1)[0]
                        squares.setdefault(group, [])
                        if grad is not None:
                            squares[group].append(float(grad.detach().square().sum()))
                    gradient[key] = {g: {"norm": sum(v) ** .5 if v else None, "tensors": len(v)}
                                     for g, v in squares.items()}
        finally:
            self.model.train(training)
        if training_rng_identity(self.device) != rng:
            raise ValueError("C005 diagnostics changed training RNG")
        return {"population": "Train", "utterance_ids": [list(ids) for ids in batch["utterance_ids"]],
                "gradient": gradient, "denominators": counts, "loss": {k: float(v.detach()) for k, v in losses.items()}}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds,
                                initial_diagnostic=self.initial_diagnostics if epoch == 1 else None)
        return FusionAuditRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def validate_checkpoint(self, checkpoint):
        CandidateRuntime.validate_checkpoint(self, checkpoint)
        self.model.set_extra_state(checkpoint["model_state_dict"].get("_extra_state"))
        previous = json_identity(self.initialization["first_update_rng"])
        for epoch in checkpoint["history"]:
            for row in epoch["steps"]:
                before, after, _ = signature(row)
                if (before != previous or self.reference_rng is not None
                        and signature(row) != self.reference_rng[row["step"] - 1]):
                    raise ValueError("checkpoint RNG chain differs")
                expected = row["hard_ce"] + row["weighted_text_ce"] + row["weighted_extra_ce"]
                counts, n = row["denominators"], row["valid_targets"]
                if (set(counts) != {"hard_ce", "text_ce", "extra_ce", "conditional_ce"}
                        or counts["conditional_ce"] != n or type(row["edge_support"]) is not int
                        or not 0 <= row["edge_support"] <= n
                        or not isclose(row["weighted_conditional_ce"], CONDITIONAL_WEIGHT * row["conditional_ce"], rel_tol=1e-6)
                        or not isclose(row["objective"], expected + row["weighted_conditional_ce"], rel_tol=1e-6)):
                    raise ValueError("checkpoint C005 objective, denominator or edge count differs")
                previous = after
            if self.formal_train_dev and sum(row["edge_support"] for row in epoch["steps"]) != 4630:
                raise ValueError("formal Train same-speaker edge population differs")

    def resume(self, path):
        checkpoint = super().resume(path)
        self.check_optimizer()
        return checkpoint

    def forward_batch(self, batch, *, split, active_modalities=None):
        output, ce = CandidateRuntime.forward_batch(self, batch, split=split, active_modalities=active_modalities)
        if self._endpoint_rows is not None:
            self._endpoint_rows.extend(endpoint_rows(batch, output))
        return output, ce

    def endpoint_report(self):
        report = super().endpoint_report()
        with torch.no_grad():
            static = self.model.association.potential(self.model.association.bias).cpu().tolist()
        return {**report, "static_potential": static}


def read_completed(runtime, run, *, epochs=ENDPOINT):
    # Same committed checkpoint transaction as DESIGN_003, with C005 counts.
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
        raise ValueError("completed C005 result/checkpoint identity differs")
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_checkpoint(last)
    runtime.validate_checkpoint(best)
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != epochs or best["epoch"] != result["best_epoch"] or selected != best["epoch"]
            or last["history"] != result["history"] or last["batch_pairing"] != result["batch_pairing"]
            or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][selected - 1]["dev"] != result["Best"]["metrics"]
            or _state_identity(best["model_state_dict"]) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise ValueError("C005 endpoint or selector differs from committed checkpoint")
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    projected = runtime.model.deployment()
    if _state_identity(cpu_snapshot(projected.state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the strict C005 projection of Best")
    projected.load_state_dict(deploy, strict=True)
    return result
