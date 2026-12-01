"""Thin CIE adapter over the frozen DESIGN_003 L0 and epoch runtime."""

from contextlib import contextmanager
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.experimental.multidag_cl_design005_cie import ARM, PRIVATE_SEED, build_model
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input, objectives
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime


PARAMETERS = (2383006, 2381842)


class PairingMismatch(ValueError):
    """The update RNG diverged before mutation and the trajectory is invalid."""


@contextmanager
def dropout_trace(layer, *, capture_mask):
    trace = []

    def observe(module, args, output):
        trace.append({"shape": list(output.shape), "training": module.training})
        if capture_mask:
            # A zero input hides the mask bit. Distinguish those coordinates.
            bits = torch.where(args[0] != 0, (output != 0).to(torch.uint8), 2)
            trace[-1]["visible_mask_sha256"] = state_digest({"mask": bits.detach().cpu()})
    handle = layer.register_forward_hook(observe)
    try:
        yield trace
    finally:
        handle.remove()


def update_signature(runtime, batch, *, capture_mask=False):
    before = json_identity(training_rng_identity(runtime.device))
    with dropout_trace(runtime.model.classifier[4], capture_mask=capture_mask) as calls:
        output, ce = runtime.forward_batch(batch, split="train")
    if [{k: v for k, v in call.items() if k != "visible_mask_sha256"} for call in calls] != [
            {"shape": [*output.mask.shape, 300], "training": True}]:
        raise ValueError("expected one original 300-wide training dropout")
    after = json_identity(training_rng_identity(runtime.device))
    return output, ce, [before, after, calls]


def historical_signature(signature):
    before, after, calls = signature
    return [before, after, [{k: v for k, v in call.items() if k != "visible_mask_sha256"} for call in calls]]


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, history=None):
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity, git_head=git_head,
                         device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                         historical_pairing=history["pairing"] if history else None)
        self.reference_initialization = self.initialization
        self.rng_chain = history["rng_chain"] if history else None
        self.first_update_signature = None
        self.arm = ARM
        self.model = build_model(enabled=True).to(self.device)
        # Preserve the frozen loader's seed and CL-off behavior.
        self.model.audit_config = {"schema": "design005_cie_loader_v1",
                                   "training": {"seed": TRAINING["seed"], "curriculum": False}}
        tensors = {key: value.detach().cpu() for key, value in self.model.named_parameters()}
        original = {key: value for key, value in tensors.items()
                    if not key.startswith(("cie.", "history_to_classifier."))}
        if state_digest(original) != self.reference_initialization["all_sha256"]:
            raise ValueError("CIE shared initialization differs from P")
        self.initialization = {**self.reference_initialization, "all_sha256": state_digest(tensors),
                               "reference_p_sha256": state_digest(original), "cie_seed": PRIVATE_SEED}
        self.parameter_count = sum(p.numel() for p in tensors.values())
        self.deployment_parameter_count = self.parameter_count - sum(p.numel() for p in self.model.auxiliary_heads.parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("CIE training/deployment parameter budget differs")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), **self.optimizer.defaults)
        if training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise ValueError("CIE construction consumed training RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "design005_cie_checkpoint_v1",
                "historical_sampler_sha256": json_identity(self.f0_pairing),
                "historical_rng_chain_sha256": json_identity(self.rng_chain)}

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        if self.first_update_signature is not None:
            first = checkpoint["history"][0]["steps"][0]
            before, after, calls = self.first_update_signature
            if (first["rng_before_sha256"], first["rng_after_sha256"], first["dropout_visible_mask_sha256"]) != (
                    before, after, calls[0]["visible_mask_sha256"]):
                raise ValueError("CIE checkpoint first dropout differs from preflight")
        if self.rng_chain is not None:
            actual = [[s["rng_before_sha256"], s["rng_after_sha256"], s["dropout"]]
                      for row in checkpoint["history"] for s in row["steps"]]
            if actual != self.rng_chain[:len(actual)]:
                raise ValueError("CIE checkpoint RNG chain differs from historical P")

    def train_step(self, batch):
        if self.optimizer_steps == 0:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        output, ce, signature = update_signature(self, batch, capture_mask=self.optimizer_steps == 0)
        before, after, calls = historical_signature(signature)
        if self.optimizer_steps == 0 and self.first_update_signature is not None and signature != self.first_update_signature:
            raise PairingMismatch("CIE first update dropout differs from preflight before the optimizer step")
        if self.rng_chain is not None and [before, after, calls] != self.rng_chain[self.optimizer_steps]:
            raise PairingMismatch("CIE update RNG differs from historical P before the optimizer step")
        losses, counts = objectives(output, batch["labels"].to(self.device), ce)
        if not self.synthetic_only and len(set(counts.values())) != 1:
            raise ValueError("formal CIE TAV loss denominators differ")
        if not torch.isfinite(losses["objective"]):
            raise ValueError("nonfinite CIE objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        if json_identity(training_rng_identity(self.device)) != after:
            raise ValueError("CIE optimizer consumed training RNG")
        samples = list(zip(batch["dialogue_ids"], batch["utterance_ids"]))
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{key: float(value.detach()) for key, value in losses.items()},
                "dropout": calls, "dropout_visible_mask_sha256": signature[2][0].get("visible_mask_sha256"),
                "rng_before_sha256": before, "rng_after_sha256": after,
                "dialogue_ids_json": list(batch["dialogue_ids"]),
                "utterance_ids_json": [list(ids) for ids in batch["utterance_ids"]],
                "batch_sha256": json_identity(samples), "gradient_norm": norm, "clipped": norm > clip,
                "update_seconds": perf_counter() - start}

    def diagnose(self, batch=None):
        batch = self.diagnostic_batch if batch is None else batch
        mode = self.model.training
        rng = training_rng_identity(self.device)
        try:
            self.model.eval()
            with torch.enable_grad():
                output = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                labels = batch["labels"].to(self.device)
                ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
                losses, counts = objectives(output, labels, ce)
                head = self.model.history_to_classifier.weight
                gradient, = torch.autograd.grad(ce, head)
            with torch.no_grad():
                scale = {name: {"utterances": int(output.mask.sum()), "width": tensor.shape[-1],
                                "rms": float(tensor[output.mask].square().mean().sqrt())}
                         for name, tensor in output.readout_components.items()}
                support = {}
                for name, values in output.history_diagnostics.items():
                    support[name] = {key: values[key] for key in ("zero", "one", "multi")}
                    for key in ("kernel_multiplier", "mean_delta_rms"):
                        stats = values[key]
                        support[name][key] = ({"mean": float(stats.mean()), "min": float(stats.min()),
                                               "max": float(stats.max())} if stats.numel() else None)
                original_rms = scale["original_first"]["rms"]
                relative_rms = scale["history_first"]["rms"] / original_rms if original_rms else None
        finally:
            self.model.train(mode)
        if training_rng_identity(self.device) != rng:
            raise ValueError("CIE diagnostic consumed training RNG")
        return {"utterance_ids": [list(ids) for ids in batch["utterance_ids"]],
                "scale": scale, "gradient": {"history_to_classifier": {"hard_ce": {"norm": float(gradient.norm()),
                                                                                  "tensors": 1}}},
                "history_to_classifier_norm": float(head.detach().norm()), "direction_support": support,
                "history_to_original_first_rms": relative_rms,
                "denominators": counts, "loss": {k: float(v.detach()) for k, v in losses.items()},
                "track_readout_applicable": True}

    def endpoint_report(self):
        first_fit = next(iter(AuditRuntime.loader(self, "train", epoch=1)))
        return {**super().endpoint_report(), "mechanism": {"fixed_fit": self.diagnose(first_fit),
                                                           "fixed_dev": self.diagnose()}}
