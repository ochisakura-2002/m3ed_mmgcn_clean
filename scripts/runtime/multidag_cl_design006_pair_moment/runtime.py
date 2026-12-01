"""Adapt PM to the frozen Train/Dev loader, L0, selector and epoch transactions."""

from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.multidag_cl_design006_pair_moment import (
    ARM, BLOCKS, PARAMETERS, PRIVATE_SEED, PRODUCT, SHARED, PairMoment,
)
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    CandidateRuntime, checked_input, gradient_statistics, objectives,
)
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_design005_cie.runtime import dropout_trace
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime


class IdentityMismatch(ValueError):
    """An observed training input or RNG state diverged from the approved run."""


def rms_summary(values):
    if not values.numel():
        return {"count": 0, "rms": None, "p10": None, "p50": None, "p90": None}
    x = values.detach().cpu().reshape(-1)
    p10, p50, p90 = x.quantile(x.new_tensor([.1, .5, .9])).tolist()
    return {"count": x.numel(), "rms": float(x.square().mean().sqrt()), "p10": p10, "p50": p50, "p90": p90}


def observe_update(runtime, batch, *, first):
    before = json_identity(training_rng_identity(runtime.device))
    with dropout_trace(runtime.model.classifier[4], capture_mask=first) as calls:
        output, ce = runtime.forward_batch(batch, split="train")
    after = json_identity(training_rng_identity(runtime.device))
    expected = [{"shape": [*output.mask.shape, 512], "training": True}]
    if [{k: v for k, v in call.items() if k != "visible_mask_sha256"} for call in calls] != expected:
        raise IdentityMismatch("expected one 512-wide PM training dropout")
    return output, ce, [before, after, calls]


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, history=None):
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity, git_head=git_head,
                         device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                         historical_pairing=history["pairing"] if history else None)
        self.reference_initialization = self.initialization
        if history is not None and self.reference_initialization != history["p"]["initialization"]:
            raise IdentityMismatch("same-environment P initialization differs from the historical certificate")
        reference = self.model
        self.arm = ARM
        self.model = PairMoment(reference=reference).to(self.device)
        self.model.audit_config = {"schema": "design006_pm_loader_v1",
                                   "training": {"seed": TRAINING["seed"], "curriculum": False}}
        tensors = {k: v.detach().cpu() for k, v in self.model.named_parameters()}
        shared = {k: v for k, v in tensors.items() if k.startswith(SHARED)}
        expected = {k: v.detach().cpu() for k, v in reference.named_parameters() if k.startswith(SHARED)}
        if set(shared) != set(expected) or any(not torch.equal(shared[k], expected[k]) for k in expected):
            raise IdentityMismatch("PM shared initialization differs from reconstructed P")
        self.initialization = {"all_sha256": state_digest(tensors), "shared_sha256": state_digest(shared),
                               "reference_p_all_sha256": self.reference_initialization["all_sha256"],
                               "private_seed": PRIVATE_SEED,
                               "first_update_rng": self.reference_initialization["first_update_rng"]}
        self.parameter_count = sum(v.numel() for v in tensors.values())
        self.deployment_parameter_count = sum(v.numel() for k, v in tensors.items()
                                              if not k.startswith("auxiliary_heads."))
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise IdentityMismatch("PM parameter count differs from the design")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=TRAINING["learning_rate"],
                                          betas=tuple(TRAINING["betas"]), eps=TRAINING["eps"],
                                          weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])
        if training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise IdentityMismatch("PM construction advanced the training RNG")
        self.first_update_signature = None
        self.approved_tape = None

    @property
    def identity(self):
        return {**super().identity, "schema": "design006_pm_checkpoint_v1",
                "historical_sampler_sha256": json_identity(self.f0_pairing)}

    @staticmethod
    def signature_from_row(row):
        return [row["rng_before_sha256"], row["rng_after_sha256"],
                [{**row["dropout"][0], "visible_mask_sha256": row["dropout_visible_mask_sha256"]}]]

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        steps = [step for row in checkpoint["history"] for step in row["steps"]]
        if self.first_update_signature is not None and (
                not steps or self.signature_from_row(steps[0]) != self.first_update_signature):
            raise IdentityMismatch("PM checkpoint first update differs from its preflight")
        if any(a["rng_after_sha256"] != b["rng_before_sha256"] for a, b in zip(steps, steps[1:])):
            raise IdentityMismatch("PM checkpoint has a discontinuous training RNG chain")
        if self.approved_tape is not None:
            expected = [batch for epoch in range(1, checkpoint["epoch"] + 1)
                        for batch in self.approved_tape["train"][str(epoch)]]
            if [(s["batch_sha256"], s["dialogue_ids_json"], s["valid_targets"]) for s in steps] != [
                    (b["sha256"], b["dialogue_ids"], b["valid_targets"]) for b in expected]:
                raise IdentityMismatch("PM checkpoint steps differ from its preflight tape")

    def train_step(self, batch):
        first = self.optimizer_steps == 0
        if first:
            self.initial_diagnostics = self.diagnose()
        epoch, index = divmod(self.optimizer_steps, self.steps_per_epoch)
        ids = list(batch["dialogue_ids"])
        utterances = [list(row) for row in batch["utterance_ids"]]
        batch_sha = json_identity(list(zip(ids, utterances)))
        if self.approved_tape is not None:
            approved = self.approved_tape["train"][str(epoch + 1)][index]
            if (batch_sha, ids, sum(map(len, utterances))) != (
                    approved["sha256"], approved["dialogue_ids"], approved["valid_targets"]):
                raise IdentityMismatch("PM batch differs from the approved tape before optimizer step")
        start = perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        output, ce, signature = observe_update(self, batch, first=first)
        if first and self.first_update_signature is not None and signature != self.first_update_signature:
            raise IdentityMismatch("PM first update differs from preflight before optimizer step")
        losses, counts = objectives(output, batch["labels"].to(self.device), ce)
        if counts["hard_ce"] != sum(map(len, utterances)) or (
                not self.synthetic_only and len(set(counts.values())) != 1):
            raise IdentityMismatch("PM loss denominators differ from the batch contract")
        if not torch.isfinite(losses["objective"]):
            raise ValueError("nonfinite PM objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        before, after, calls = signature
        if json_identity(training_rng_identity(self.device)) != after:
            raise IdentityMismatch("PM backward advanced the training RNG")
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        if json_identity(training_rng_identity(self.device)) != after:
            raise IdentityMismatch("PM optimizer advanced the training RNG")
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{key: float(value.detach()) for key, value in losses.items()},
                "dropout": [{k: v for k, v in calls[0].items() if k != "visible_mask_sha256"}],
                "dropout_visible_mask_sha256": calls[0].get("visible_mask_sha256"),
                "rng_before_sha256": before, "rng_after_sha256": after, "batch_sha256": batch_sha,
                "dialogue_ids_json": ids, "utterance_ids_json": utterances, "gradient_norm": norm,
                "clipped": norm > clip, "update_seconds": perf_counter() - start}

    def diagnose(self, batch=None):
        batch = self.diagnostic_batch if batch is None else batch
        mode = self.model.training
        rng = training_rng_identity(self.device)
        try:
            self.model.eval()
            with torch.enable_grad():
                out = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                labels = batch["labels"].to(self.device)
                ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
                losses, counts = objectives(out, labels, ce)
                gradients = gradient_statistics(losses, tuple(self.model.named_parameters()))
            with torch.no_grad():
                scale = {f"e_{m}": rms_summary(v[out.availability[..., BLOCKS.index(m)]])
                         for m, v in out.factors.items()}
                for name, product in out.interactions.items():
                    visible = out.availability[..., 2] & out.availability[..., BLOCKS.index(name[1])]
                    for modality in name:
                        scale[f"{name}_factor_{modality}"] = rms_summary(out.factors[modality][visible])
                    scale[name] = rms_summary(product[visible])
                cells, support = out.history["cells"], out.history["supported"]
                for relation, axis in enumerate(("same", "other")):
                    for depth in range(cells.size(3)):
                        name = f"{axis}_{depth + 1}"
                        has = support[:, :, relation, depth, 0][out.mask]
                        scale[f"{name}_output"] = {**rms_summary(cells[:, :, relation, depth][out.mask]),
                                                   "empty_fraction": float((~has).float().mean())}
                        for kind in (*BLOCKS, "TA", "TV"):
                            stats = out.history[kind]
                            mass = stats["mass"][:, :, relation, depth, 0][out.mask]
                            scale[f"{name}_{kind}_mass"] = {**rms_summary(mass),
                                                             "empty_fraction": float((mass == 0).float().mean())}
                            for field in stats.keys() - {"mass"}:
                                values = stats[field][:, :, relation, depth][out.mask]
                                scale[f"{name}_{kind}_{field}"] = rms_summary(values[mass > 0])
        finally:
            self.model.train(mode)
        if training_rng_identity(self.device) != rng:
            raise IdentityMismatch("PM diagnostics advanced the training RNG")
        return {"utterance_ids": [list(ids) for ids in batch["utterance_ids"]],
                "scale": scale, "gradient": gradients, "denominators": counts,
                "loss": {k: float(v.detach()) for k, v in losses.items()}, "track_readout_applicable": True}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds,
                                diagnostic=None, diagnostic_seconds=0.,
                                initial_diagnostic=self.initial_diagnostics if epoch == 1 else None)
        return AuditRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def endpoint_report(self):
        return {**super().endpoint_report(), "mechanism": {"fixed_dev": self.diagnose(),
                                                            "fixed_fit": self.diagnose(self.fixed_fit())}}

    def fixed_fit(self):
        return collate([self.dataset("train")[0]])
