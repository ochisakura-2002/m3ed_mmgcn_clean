"""Native I007 V1-LS runtime and persisted endpoint transaction."""

from copy import deepcopy
from shutil import disk_usage
from time import perf_counter

import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import TAVAuditDataset, collate
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    CandidateRuntime, checked_input, observe_dropout,
)
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import FusionAuditRuntime, training_rng_identity
from scripts.runtime.multidag_cl_merc_a006.binding import (
    snapshot_digest, verify_adam, verify_completed, verify_endpoints, verify_parameter_binding,
)
from scripts.runtime.multidag_cl_merc_c004.runtime import Runtime as NativeUpdate
from scripts.runtime.multidag_cl_merc_i007.binding import (
    V1_RNG_SHA, calibration, displacement, endpoint_rows, gradient_evidence, optimizer_groups,
    parameter_sha, validate_batch, validate_snapshot,
)
from scripts.runtime.multidag_cl_merc_i007.recipe import h0_only, objective, recipe, verify_step
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime, BATCH_FIELDS, SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.reference import decode


ARM = "V1-LS"
KEY = "v1ls"
IS_CONTROL = ARM.startswith("V1-")
PARAMETERS = (2326402, 2325238)
V1_SHA = "7c2bb07cebcc4e4425fabb83ad3921f8f863f1b75350cb2b218b66dec5a25c59"


class Runtime(NativeUpdate):
    def __init__(self, data, *, experiment, data_identity, git_head, synthetic, reference=None, ledger=None):
        expected_type = SyntheticDialogues if synthetic else TAVAuditDataset
        if (type(synthetic) is not bool or synthetic != (reference is None) or set(data) != {"train", "dev"}
                or any(type(ds) is not expected_type or ds.split != key for key, ds in data.items())
                or experiment["arm"] != ARM or experiment["enabled"] is not True or experiment["seed"] != 100
                or experiment["schema"] != f"merc_i007_{KEY}_v1"
                or experiment["endpoint_epoch"] not in ((2, 30) if synthetic else (30,))):
            raise ValueError("I007 requires the exact arm and an isolated Train/Dev population")
        historical = reference.paired["pairing"] if reference is not None else None
        CandidateRuntime.__init__(self, PRODUCT, data, experiment=experiment, data_identity=data_identity,
                                  git_head=git_head, device="cpu" if synthetic else "cuda:0",
                                  synthetic=synthetic, historical_pairing=historical)
        validate_hold(experiment)
        native, native_initialization = self.model, deepcopy(self.initialization)
        if reference is not None and (native_initialization["all_sha256"] != V1_SHA
                                      or native_initialization != reference.paired["p"]["initialization"]):
            raise ValueError("I007 frozen PRODUCT initialization differs")
        self.arm = ARM
        self.model = native
        named = self._named()
        self._groups = deepcopy(self.optimizer.state_dict()["param_groups"])
        self.parameter_count = sum(value.numel() for _, value in named)
        self.deployment_parameter_count = sum(value.numel() for value in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("I007 train/deploy parameter count differs")
        self.gradient_keys = {self._group(name) for name, _ in named}
        state = self.model.state_dict()
        self.initialization = {
            "native": native_initialization, "all_sha256": parameter_sha(named),
            "historical_product_sha256": V1_SHA,
            "historical_product_bytes": ("MATCH" if native_initialization["all_sha256"] == V1_SHA
                                         else "REMOTE_REQUIRED"),
            "first_update_rng": native_initialization["first_update_rng"],
            "parameters": [{"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
                            "sha256": parameter_sha([(name, value)]), "group": self._group(name),
                            "source": "PRODUCT_factory" if IS_CONTROL else experiment["model"]["initialization"]}
                           for name, value in named],
            "buffers": {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                               "sha256": parameter_sha([(name, value)])}
                        for name, value in self.model.named_buffers()},
            "architecture": deepcopy(state["_extra_state"]),
            "deployment_keys": list(self.model.deployment().state_dict()),
            "gradient_keys": sorted(self.gradient_keys),
        }
        self.ledger, self.deadline = ledger, None
        self.disk_budget_bytes = None
        self.diagnostic_batch = collate([self.dataset("train")[0]])
        self._update = None
        self._evaluation = "epoch"
        self._population = "dev"
        self._endpoint_rows = None
        self._calibration = {}
        self._times = {}
        self.tape = self.audit_sampler(epochs=experiment["endpoint_epoch"])
        self.rng_chain = self.audit_rng(self.tape)
        if reference is not None:
            if self.tape != reference.paired["tape"]:
                raise ValueError("I007 historical tape differs")
            if IS_CONTROL or ARM == "P-R":
                if self.rng_chain != reference.paired["rng_chain"] or json_identity(self.rng_chain) != V1_RNG_SHA:
                    raise ValueError("I007 historical Dropout chain differs")
        if training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise ValueError("I007 initialization advanced the training RNG")
        self.check_optimizer()

    @property
    def identity(self):
        return {**CandidateRuntime.identity.fget(self), "schema": f"merc_i007_{KEY}_checkpoint_v1"}

    def _named(self):
        return list(self.model.named_parameters(remove_duplicate=False))

    def _group(self, name):
        parts = name.split(".")
        if parts[0] in ("encoders", "auxiliary_heads", "classifier"):
            return ".".join(parts[:2])
        if parts[0] == "graph_core":
            return ".".join(parts[:3])
        return parts[0]

    def _dropout(self):
        return self.model.classifier[4]

    def check_optimizer(self):
        named = self._named()
        verify_parameter_binding(named, self.optimizer.param_groups, device=self.device)
        verify_adam(named, self.optimizer.state_dict(),
                    expected_groups=optimizer_groups(self._groups, ARM, self.optimizer_steps),
                    steps=self.optimizer_steps, device=self.device)

    def audit_rng(self, tape):
        if self.optimizer_steps != 0 or training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise ValueError("I007 RNG replay must start at initialization")
        train = self.dataset("train")
        lengths = {train[i]["dialogue_id"]: len(train[i]["utterance_ids"]) for i in range(len(train))}
        devices = [] if self.device.type == "cpu" else [self.device]
        layer = self._dropout()
        width = self.experiment["model"]["dropout_width"]
        signatures = []
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            for epoch in range(1, len(tape["train"]) + 1):
                for row in tape["train"][str(epoch)]:
                    ids = row["dialogue_ids"]
                    shape = [len(ids), max(lengths[key] for key in ids), width]
                    before = json_identity(training_rng_identity(self.device))
                    F.dropout(torch.ones(shape, dtype=torch.float32, device=self.device), layer.p, training=True)
                    after = json_identity(training_rng_identity(self.device))
                    signatures.append([before, after, [{"shape": shape, "training": True}]])
        if training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise ValueError("I007 RNG replay changed a training generator")
        return signatures

    def _v1_capture(self, inputs, active_modalities):
        captures, handles = [], []
        try:
            for layer in self.model.graph_core.readouts:
                handles.append(layer.register_forward_pre_hook(lambda _layer, args: captures.append(args[0])))
            output = self.model(**inputs, active_modalities=active_modalities, collect_mechanism=False)
        finally:
            for handle in handles:
                handle.remove()
        if len(captures) != 4:
            raise ValueError("I007 V1 capture must read exactly four native projections")
        mask = output.mask
        x = output.layer_states[0]
        relations = SpeakerRelationBuilder.build(inputs["speaker_ids_int"], mask)
        has_same = (output.adjacency & relations.same_speaker).any(-1)
        has_other = (output.adjacency & relations.different_speaker).any(-1)
        times = torch.arange(1, x.shape[1] + 1, dtype=x.dtype, device=x.device)[None, :, None]
        diagonal = 1.
        sources = []
        for raw in captures:
            diagonal = diagonal / times + .1
            current = diagonal * x
            same, other = raw.chunk(2, -1)
            sources.append((current, (same - current) * has_same[..., None], other * has_other[..., None]))
        views = {"z_h0": h0_only(self.model, output), "z11": output.logits_ta}
        for bs, bo in ((0, 0), (0, 1), (1, 0), (1, 1)):
            states = [layer(torch.cat((current + bs * same, bo * other), dim=-1))
                      for layer, (current, same, other) in zip(self.model.graph_core.readouts, sources)]
            reconstructed = self.model.classifier(torch.cat((x, *states), dim=-1)) * mask[..., None]
            if bs and bo:
                torch.testing.assert_close(reconstructed, output.logits_ta, rtol=1e-5, atol=1e-5)
                if not torch.equal(reconstructed[mask].argmax(-1), output.logits_ta[mask].argmax(-1)):
                    raise ValueError("I007 V1 full view changes a predicted class")
            else:
                disabled = ((~has_same if not bs else mask) & (~has_other if not bo else mask))
                if not bs and bo:
                    canonical = ~has_same
                elif bs and not bo:
                    canonical = ~has_other
                else:
                    canonical = disabled
                views[f"z{bs}{bo}"] = torch.where(canonical[..., None], output.logits_ta, reconstructed)
        heads = self.model.auxiliary_heads
        auxiliary = {"T": heads["T"](output.factors["T"]) * mask[..., None],
                     "AV": heads["AV"](torch.cat((output.factors["A"], output.factors["V"]), -1)) * mask[..., None]}
        return output, views, auxiliary

    def forward_batch(self, batch, *, split, active_modalities=None):
        validate_batch(batch, split, BATCH_FIELDS)
        if self.formal_train_dev and active_modalities is not None:
            raise ValueError("I007 formal execution requires FULL")
        if self._endpoint_rows is None:
            output, ce = CandidateRuntime.forward_batch(self, batch, split=split, active_modalities=active_modalities)
        else:
            if split != "dev" or torch.is_grad_enabled():
                raise ValueError("I007 endpoint views require no-grad evaluation")
            self.model.eval()
            inputs = checked_input(batch, self.device)
            if IS_CONTROL:
                output, views, auxiliary = self._v1_capture(inputs, active_modalities)
            else:
                output = self.model(**inputs, active_modalities=active_modalities, collect_mechanism=True)
                views, auxiliary = self.model.views(output), output.auxiliary
            labels = batch["labels"].to(self.device)
            ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
            self._endpoint_rows.extend(endpoint_rows(batch, output, views, auxiliary))
        if self.formal_train_dev and not torch.equal(
                output.availability, output.mask[..., None].expand_as(output.availability)):
            raise ValueError("I007 FULL availability differs")
        return output, ce

    def diagnose(self):
        return {"source": "I007 first update backward", "population": "Train", "stage": "pre_clip"}

    def update_objective(self, batch, *, match_rng=True):
        before = json_identity(training_rng_identity(self.device))
        with observe_dropout(self._dropout()) as calls:
            output, hard_ce = self.forward_batch(batch, split="train")
        after = json_identity(training_rng_identity(self.device))
        labels = batch["labels"].to(self.device)
        losses, denominators, metadata = objective(ARM, self.optimizer_steps + 1, self.model,
                                                   output, labels, hard_ce)
        expected_shape = [*output.mask.shape, self.experiment["model"]["dropout_width"]]
        signature = [before, after, calls]
        if (calls != [{"shape": expected_shape, "training": True}] or
                match_rng and signature != self.rng_chain[self.optimizer_steps]):
            raise ValueError("I007 Dropout signature differs from the replay")
        if self._update is not None:
            self._update.update(metadata)
        return losses, denominators, signature

    def training_parameters(self):
        if self._update is not None:
            evidence = gradient_evidence(self._named(), self._group)
            if set(evidence) != self.gradient_keys:
                raise ValueError("I007 derivative grouping differs")
            self._update.update(gradient_groups=evidence, gradient_none=[])
        return self.model.parameters()

    def _set_model_step(self, step):
        if ARM == "A-N":
            self.model.set_recipe_step(step)

    def audit_probe(self, batch, *, match_rng):
        if self.optimizer_steps or self.optimizer.state or self._update is not None:
            raise ValueError("I007 preflight is zero-update and starts at initialization")
        named = self._named()
        before = _state_identity(cpu_snapshot(self.model.state_dict()))
        generators = training_rng_identity(self.device)
        training = self.model.training
        devices = [] if self.device.type == "cpu" else [self.device]
        self._update = {}
        self.optimizer.zero_grad(set_to_none=True)
        try:
            self._set_model_step(1)
            with torch.random.fork_rng(devices=devices):
                losses, counts, signature = self.update_objective(batch, match_rng=match_rng)
                losses["objective"].backward()
                norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), 5.0, error_if_nonfinite=True))
                clipped_norm = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for _, p in named])))
            return {**self._update, **{key: float(value.detach()) for key, value in losses.items()},
                    "shape": list(batch["attention_mask"].shape), "targets": counts["hard_ce"],
                    "denominators": counts, "signature": signature, "gradient_norm": norm,
                    "raw_gradient_norm": norm / self._update["backward_scale"], "post_clip_norm": clipped_norm,
                    "clipped": norm > 5, "optimizer_updates": 0}
        finally:
            self._update = None
            self._set_model_step(0)
            self.optimizer.zero_grad(set_to_none=True)
            self.model.train(training)
            if (_state_identity(cpu_snapshot(self.model.state_dict())) != before
                    or training_rng_identity(self.device) != generators or self.optimizer.state):
                raise ValueError("I007 zero-update probe changed persisted model or generator state")

    def train_step(self, batch):
        start = perf_counter()
        self.check_optimizer()
        named = self._named()
        step = self.optimizer_steps + 1
        epoch, within = divmod(step - 1, self.steps_per_epoch)
        if epoch >= self.experiment["endpoint_epoch"]:
            raise ValueError("I007 optimizer budget exhausted")
        sealed = self.tape["train"][str(epoch + 1)][within]
        batch_sha = json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"])))
        if batch_sha != sealed["sha256"] or int(batch["lengths"].sum()) != sealed["valid_targets"]:
            raise ValueError("I007 attempted a batch outside the frozen tape")
        if self.deadline is not None and start >= self.deadline:
            raise ValueError("I007 update exceeds the approved time budget")
        if self.ledger is not None:
            if self.optimizer_steps:
                committed = {"recipe": json_identity(self.experiment), "step": self.optimizer_steps}
                if decode(self.ledger.read_bytes()) != committed:
                    raise ValueError("I007 previous ledger does not match the committed update")
            elif self.ledger.exists():
                raise ValueError("I007 scope already contains a possible optimizer update")
        self._update = {}
        self.optimizer.param_groups[0]["lr"] = recipe(ARM, step, sealed["valid_targets"])["lr"]
        self._set_model_step(step)
        try:
            # Keep the native C004 zero-grad, one backward, global clip,
            # atomic ledger, one update, synchronize and increment order.
            self.optimizer.zero_grad(set_to_none=True)
            losses, counts, (rng_before, rng_after, calls) = self.update_objective(batch)
            losses["objective"].backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                self.training_parameters(), 5., error_if_nonfinite=True,
            ))
            clipped_norm = float(torch.linalg.vector_norm(torch.stack([value.grad.norm() for _, value in named])))
            before_sha = parameter_sha(named)
            before = {name: value.detach().clone() for name, value in named}
            if self.disk_budget_bytes is not None:
                run = self.ledger.parent
                used = sum(path.stat().st_size for path in run.rglob("*") if path.is_file())
                remaining = self.disk_budget_bytes - used
                if remaining <= 0 or disk_usage(run).free < remaining:
                    raise ValueError("I007 update exceeds the remaining disk budget")
            if self.deadline is not None and perf_counter() >= self.deadline:
                raise ValueError("I007 time budget expired before the possible update")
            if self.ledger is not None:
                write_json_atomic(self.ledger, {"recipe": json_identity(self.experiment), "step": step})
            self.optimizer.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.optimizer_steps += 1
            before_norm, update_l2 = displacement(before, named)
            current = {
                **{key: float(value.detach()) for key, value in losses.items()}, **self._update,
                "step": step, "valid_targets": counts["hard_ce"], "denominators": counts,
                "dropout": calls, "rng_before_sha256": rng_before, "rng_after_sha256": rng_after,
                "gradient_norm": gradient_norm, "post_clip_norm": clipped_norm, "clipped": gradient_norm > 5,
                "epoch": epoch + 1, "step_in_epoch": within + 1,
                "B": batch["attention_mask"].shape[0], "L": batch["attention_mask"].shape[1],
                "batch_sha256": batch_sha, "dropout_p": self._dropout().p, "dropout_dtype": "torch.float32",
                "dropout_layer": "classifier.4" if IS_CONTROL else "dropout",
                "raw_gradient_norm": gradient_norm / self._update["backward_scale"],
                "before_norm": before_norm, "update_l2": update_l2,
                "update_relative": update_l2 / max(before_norm, 1e-12),
                "parameter_before_sha256": before_sha, "parameter_after_sha256": parameter_sha(named),
                "update_seconds": perf_counter() - start,
            }
            verify_step(ARM, current)
            self.check_optimizer()
            return current
        finally:
            self._update = None

    def _fit_loader(self):
        return torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=16, collate_fn=collate,
                                          num_workers=0, generator=torch.Generator().manual_seed(100))

    def evaluate(self, batches=None, *, include_predictions=False, prediction_details=False, **kwargs):
        start = perf_counter()
        report = AuditRuntime.evaluate(self, batches, include_predictions=True, prediction_details=True, **kwargs)
        if self._evaluation == "epoch":
            summary = calibration(report["predictions"])
            summary["native_hard_ce_residual"] = report["metrics"]["loss"] - summary["nll"]
            self._calibration[self._population] = summary
            self._times[self._population] = perf_counter() - start
        if not include_predictions:
            return {"metrics": report["metrics"]}
        if not prediction_details:
            report["predictions"] = [{key: row[key] for key in ("utterance_id", "true_label", "predicted_label")}
                                     for row in report["predictions"]]
        return report

    def fit_metrics(self):
        self._population = "fit"
        try:
            return self.evaluate(self._fit_loader())["metrics"]
        finally:
            self._population = "dev"

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        if set(self._calibration) != {"fit", "dev"} or set(self._times) != {"fit", "dev"}:
            raise ValueError("I007 epoch must record independent Fit and Dev calibration")
        self.history[-1].update(calibration=self._calibration, fit_seconds=self._times["fit"],
                                dev_seconds=self._times["dev"])
        self._calibration, self._times = {}, {}
        return FusionAuditRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def checkpoint_payload(self, epoch, *, epoch_complete=True):
        checkpoint = CandidateRuntime.checkpoint_payload(self, epoch, epoch_complete=epoch_complete)
        last = checkpoint["history"][-1]["steps"][-1]
        checkpoint["schedule"] = {"version": "I007.1", **recipe(ARM, self.optimizer_steps, last["valid_targets"])}
        checkpoint["previous_best_sha256"] = self.best_checkpoint["snapshot_sha256"] if self.best_checkpoint else None
        checkpoint["snapshot_sha256"] = snapshot_digest(checkpoint, cuda=self.device.type == "cuda")
        return checkpoint

    def validate_checkpoint(self, checkpoint):
        context = self.identity
        if checkpoint["batch_pairing"]["population"] != self.pairing["population"]:
            raise ValueError("I007 checkpoint populations differ")
        validate_snapshot(checkpoint, identity=context, initialization=self.initialization, groups=self._groups,
                          gradients=self.gradient_keys, tape=self.tape, rng_chain=self.rng_chain,
                          steps_per_epoch=self.steps_per_epoch, git_head=self.git_head,
                          model_state=self.model.state_dict(), cuda=self.device.type == "cuda")
        if "best_checkpoint" in checkpoint:
            self.validate_checkpoint(checkpoint["best_checkpoint"])

    def validate_last(self, checkpoint):
        if "best_checkpoint" not in checkpoint:
            raise ValueError("I007 Last requires its committed Best")
        self.validate_checkpoint(checkpoint)

    def resume(self, path):
        self.validate_last(load_checkpoint(path, torch.device("cpu")))
        checkpoint = NativeUpdate.resume(self, path)
        self.check_optimizer()
        expected = self.history[-1]["steps"][-1]["rng_after_sha256"]
        if json_identity(training_rng_identity(self.device)) != expected:
            raise ValueError("I007 resume RNG differs from the committed epoch")
        return checkpoint

    def _endpoint_population(self, batches=None):
        self._endpoint_rows = []
        try:
            report = self.evaluate(batches, include_predictions=True, prediction_details=True)
            details = self._endpoint_rows
        finally:
            self._endpoint_rows = None
        rows = report["predictions"]
        if len(rows) != len(details):
            raise ValueError("I007 endpoint population is incomplete")
        for row, detail in zip(rows, details):
            keys = ("utterance_id", "dialogue_id", "true_label")
            if any(row[key] != detail[key] for key in keys):
                raise ValueError("I007 mechanism evidence is out of order")
            row.update(detail)
        return report

    @torch.no_grad()
    def _deployment_parity(self, deployed, batches, reference):
        observed = 0
        for batch in batches:
            output = deployed(**checked_input(batch, self.device))
            n = int(output.mask.sum())
            expected = reference[observed:observed + n]
            ids = [uid for dialogue in batch["utterance_ids"] for uid in dialogue]
            logits = output.logits_ta[output.mask]
            if ids != [row["utterance_id"] for row in expected]:
                raise ValueError("I007 deployment population changed")
            target = logits.new_tensor([row["logits"] for row in expected])
            torch.testing.assert_close(logits, target, rtol=0., atol=0.)
            predictions = [row["predicted_label"] for row in expected]
            if logits.argmax(-1).tolist() != predictions:
                raise ValueError("I007 deployment prediction changed")
            observed += n
        if observed != len(reference):
            raise ValueError("I007 deployment omitted real rows")
        return observed

    def endpoint_report(self):
        generators = training_rng_identity(self.device)
        self._evaluation = "endpoint"
        try:
            dev = self._endpoint_population()
            fit = self._endpoint_population(self._fit_loader())
            target = self.model.deployment()
            deployment = {"dev": self._deployment_parity(target, self.loader("dev"), dev["predictions"]),
                          "fit": self._deployment_parity(target, self._fit_loader(), fit["predictions"])}
            evidence = {}
            if ARM == "C-N":
                evidence["prototypes"] = self.model.prototype_evidence()
            if ARM == "A-N":
                evidence["recipe_step"] = int(self.model.recipe_step)
                evidence["gamma"] = recipe(ARM, max(1, evidence["recipe_step"]), 1)["gamma"]
            return {**dev, "fit_predictions": fit["predictions"], "fit_metrics": fit["metrics"],
                    "deployment_parity": deployment, **evidence}
        finally:
            self._evaluation = "epoch"
            if generators != training_rng_identity(self.device):
                raise ValueError("I007 endpoint evaluation advanced a training generator")

    def export_deploy(self, path):
        target = self.model.deployment()
        state = cpu_snapshot(target.state_dict())
        save_checkpoint_atomic(path, state)
        loaded = load_checkpoint(path, torch.device("cpu"))
        target.load_state_dict(loaded, strict=True)
        if _state_identity(state) != _state_identity(loaded):
            raise ValueError("I007 persisted deployment differs from Best")
        return state


def read_completed(runtime, run, *, epochs=30):
    result = decode((run / "result.json").read_bytes())
    identity = decode((run / "run_identity.json").read_bytes())
    directory = run / "checkpoints"
    files = verify_completed(result, identity, directory, identity=_epoch_identity(runtime, epochs),
                             epochs=epochs, steps_per_epoch=runtime.steps_per_epoch, parameters=PARAMETERS)
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_last(last)
    runtime.validate_checkpoint(best)
    verify_endpoints(last, best, result)
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    projection = runtime.model.deployment()
    if _state_identity(cpu_snapshot(projection.state_dict())) != _state_identity(deploy):
        raise ValueError("I007 completed deployment is not the selected Best projection")
    projection.load_state_dict(deploy, strict=True)
    return result
