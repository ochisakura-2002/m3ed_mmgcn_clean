"""A006-A native L0 runtime, parameter binding and committed endpoint evidence."""

from collections import defaultdict
from copy import deepcopy

import torch

from datasets.iemocap.tav_full_audit_dataset import TAVAuditDataset, collate
from models.experimental.merc_a006_a.model import ARM, ABS_SEED, PARAMETERS, make_model
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import ENDPOINT, TRAINING
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import FusionAuditRuntime, state_digest, training_rng_identity
from scripts.runtime.multidag_cl_merc_a006.binding import (
    snapshot_digest, verify_adam, verify_completed, verify_embedded_best, verify_endpoints,
    verify_parameter_binding, verify_snapshot,
)
from scripts.runtime.multidag_cl_merc_c004.runtime import Runtime as C004Runtime
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.reference import decode


def mapped_source(name, value, original):
    """Audit each inherited block, including both speaker-source offsets."""
    old = original[name]
    if name.startswith("graph_core."):
        blocks = value.view(448, 2, 448)
        if (not torch.equal(blocks[:384, :, :384], old.view(384, 2, 384))
                or blocks[:384, :, 384:].count_nonzero() or blocks[384:, :, :384].count_nonzero()
                or not blocks[384:, :, 384:].count_nonzero()):
            raise ValueError("A006-A source-column embedding or cross-block zeros differ")
        return "V1 same[0:384] other[448:832] + seeded abs rows"
    if name == "classifier.0.weight":
        blocks = value.view(300, 5, 448)
        if not torch.equal(blocks[:, :, :384], old.view(300, 5, 384)) or blocks[:, :, 384:].count_nonzero():
            raise ValueError("A006-A first-layer depth embedding differs")
        return "V1 five depth blocks + zero abs columns"
    if not torch.equal(value, old):
        raise ValueError(f"unexpected initialization change in {name}")
    return "V1"


def gradient_parts(name, tensor):
    if name.startswith("graph_core."):
        columns = tensor.view(448, 2, 448)
        prefix = f"R{int(name.split('.')[2]) + 1}"
        return {prefix + ".private": columns[:, :, :320], prefix + ".signed": columns[:, :, 320:384],
                prefix + ".abs": columns[:, :, 384:]}
    if name == "classifier.0.weight":
        columns = tensor.view(300, 5, 448)
        return {"W.current.x": columns[:, 0, :384], "W.current.abs": columns[:, 0, 384:],
                "W.depth.x": columns[:, 1:, :384], "W.depth.abs": columns[:, 1:, 384:]}
    return {".".join(name.split(".")[:2]): tensor}


def endpoint_rows(batch, output):
    mask = output.mask
    n = int(mask.sum())
    fields = {"availability": output.availability, **output.readout_components}
    if not output.readout_components or any(t.shape[:2] != mask.shape for t in fields.values()):
        raise ValueError("A006-A endpoint shape or mechanism fields differ")
    values = {k: v[mask].detach().cpu() for k, v in fields.items()}
    if any(len(v) != n or not torch.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite or misaligned endpoint evidence")
    values = {k: v.tolist() for k, v in values.items()}
    rows = []
    for i, did in enumerate(batch["dialogue_ids"]):
        uids, slots = batch["utterance_ids"][i], {}
        if len(uids) != int(mask[i].sum()):
            raise ValueError("utterance IDs do not cover this dialogue")
        for pos, uid in enumerate(uids):
            speaker, label = int(batch["speaker_ids_int"][i, pos]), int(batch["labels"][i, pos])
            extra = {k: v[len(rows)] for k, v in values.items()}
            rows.append({"dialogue_id": did, "utterance_id": uid, "position": pos, "speaker": speaker,
                         "slot": slots.setdefault(speaker, len(slots)), "true_label": label,
                         "a006_a": {**extra, "valid": True, "main_denominator": n}})
    keys = ("dialogue_id", "position", "utterance_id", "speaker", "slot", "true_label")
    if len(rows) != n or len({tuple(r[k] for k in keys) for r in rows}) != n:
        raise ValueError("duplicate or incomplete endpoint keys")
    return rows


class Runtime(C004Runtime):
    def __init__(self, data, *, experiment, data_identity, git_head, synthetic, reference=None, ledger=None):
        dataset_type = SyntheticDialogues if synthetic else TAVAuditDataset
        if (type(synthetic) is not bool or synthetic != (reference is None) or set(data) != {"train", "dev"}
                or any(type(ds) is not dataset_type or ds.split != split for split, ds in data.items())):
            raise ValueError("require synthetic fixtures or a certified Train/Dev projection with a reference")
        if (experiment.get("arm") != ARM or experiment.get("enabled") is not True
                or experiment.get("schema") != "merc_a006_a_sol_001_v1" or experiment.get("seed") != 100):
            raise ValueError("requires enabled A006-A seed100 configuration")
        CandidateRuntime.__init__(self, PRODUCT, data, experiment=experiment, data_identity=data_identity,
                                  git_head=git_head, device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                                  historical_pairing=reference.paired["pairing"] if reference else None)
        self.reference_rng = deepcopy(reference.paired["rng_chain"]) if reference else None
        native, provenance = self.model, deepcopy(self.initialization)
        if reference and json_identity(provenance) != json_identity(reference.paired["p"]["initialization"]):
            raise ValueError("V1 initialization or first-update RNG differs")
        original = {name: p.detach().cpu() for name, p in native.named_parameters()}
        self.arm = ARM
        self.model = make_model(enabled=True, native=native)
        self.model.audit_config = deepcopy(native.audit_config)
        named = list(self.model.named_parameters(remove_duplicate=False))
        config = TRAINING
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config["learning_rate"],
                                          betas=tuple(config["betas"]), eps=config["eps"],
                                          weight_decay=config["weight_decay"], foreach=config["foreach"])
        self._groups = deepcopy(self.optimizer.state_dict()["param_groups"])
        verify_parameter_binding(named, self.optimizer.param_groups, device=self.device, native=native.parameters())
        self.check_optimizer()
        self.parameter_count = sum(p.numel() for _, p in named)
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("A006-A training or deployment parameter count differs")
        tensors = {name: p.detach().cpu() for name, p in named}
        parameters = [{"name": k, "shape": list(v.shape), "sha256": state_digest({k: v}),
                       "source": mapped_source(k, v, original)} for k, v in tensors.items()]
        self.gradient_keys = {key for name, value in tensors.items() for key in gradient_parts(name, value)}
        self.initialization = {
            "native": provenance, "native_all_sha256": provenance["all_sha256"],
            "all_sha256": state_digest(tensors), "first_update_rng": deepcopy(provenance["first_update_rng"]),
            "graph_sha256": state_digest({k: v for k, v in tensors.items() if k.startswith("graph_core.")}),
            "shared_sha256": state_digest({p["name"]: tensors[p["name"]] for p in parameters if p["source"] == "V1"}),
            "mapped_sha256": state_digest({p["name"]: tensors[p["name"]] for p in parameters if p["source"] != "V1"}),
            "mapping": {"seed": ABS_SEED, "width": 448, "old_input_offsets": [0, 448], "depth_blocks": 5},
            "parameters": parameters, "gradient_keys": sorted(self.gradient_keys),
        }
        self.diagnostic_batch = collate([self.dataset("train")[0]])
        self.ledger, self.deadline, self._endpoint_rows = ledger, None, None
        self._pre_clip = None
        if (training_rng_identity(self.device) != provenance["first_update_rng"]
                or self.optimizer.state or self.optimizer_steps):
            raise ValueError("A006-A initialization changed RNG or optimizer progress")

    @property
    def identity(self):
        return {**super().identity, "schema": "merc_a006_a_checkpoint_v1"}

    def check_optimizer(self):
        named = list(self.model.named_parameters(remove_duplicate=False))
        verify_parameter_binding(named, self.optimizer.param_groups, device=self.device)
        verify_adam(named, self.optimizer.state_dict(), expected_groups=self._groups,
                    steps=self.optimizer_steps, device=self.device)

    def update_objective(self, batch, *, match_rng=True):
        before = json_identity(training_rng_identity(self.device))
        with observe_dropout(self.model.classifier[4]) as calls:
            output, hard_ce = self.forward_batch(batch, split="train")
        losses, counts = objectives(output, batch["labels"].to(self.device), hard_ce)
        receipt = [before, json_identity(training_rng_identity(self.device)), calls]
        if (calls != [{"shape": [*output.mask.shape, 300], "training": True}]
                or match_rng and self.reference_rng is not None and receipt != self.reference_rng[self.optimizer_steps]
                or counts != dict.fromkeys(("hard_ce", "text_ce", "extra_ce"), int(output.mask.sum()))
                or not all(torch.isfinite(value) for value in losses.values())):
            raise ValueError("A006-A L0, dropout or historical RNG mismatch")
        return losses, counts, receipt

    def diagnose(self):
        return {"source": "L0.backward", "stage": "pre_clip"}

    def training_parameters(self):
        # The inherited C004 update calls this immediately after backward, before
        # clipping or writing the step ledger. No second forward, VJP or mutation.
        if self._pre_clip is not None:
            groups = defaultdict(list)
            for name, p in self.model.named_parameters():
                if p.grad is None:
                    raise ValueError(f"missing L0 gradient for {name}")
                for key, part in gradient_parts(name, p.grad.detach()).items():
                    groups[key].append(part.square().sum())
            values = torch.stack([torch.stack(entries).sum().sqrt() for entries in groups.values()])
            if set(groups) != self.gradient_keys or not torch.isfinite(values).all():
                raise ValueError("incomplete or nonfinite pre-clip gradient groups")
            self._pre_clip.update(gradient_groups=dict(zip(groups, values.cpu().tolist())), gradient_none=[])
        return super().training_parameters()

    def train_step(self, batch):
        self.check_optimizer()
        self._pre_clip = {}
        try:
            step = super().train_step(batch)
            self.check_optimizer()
            return {**step, **self._pre_clip}
        finally:
            self._pre_clip = None

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds,
                                initial_diagnostic=self.initial_diagnostics if epoch == 1 else None)
        return FusionAuditRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def checkpoint_payload(self, epoch, *, epoch_complete=True):
        checkpoint = super().checkpoint_payload(epoch, epoch_complete=epoch_complete)
        checkpoint["previous_best_sha256"] = self.best_checkpoint["snapshot_sha256"] if self.best_checkpoint else None
        checkpoint["snapshot_sha256"] = snapshot_digest(checkpoint, cuda=self.device.type == "cuda")
        return checkpoint

    def validate_checkpoint(self, checkpoint):
        CandidateRuntime.validate_checkpoint(self, checkpoint)
        verify_snapshot(checkpoint, identity=self.identity, initialization=self.initialization,
                        expected_groups=self._groups, gradient_keys=self.gradient_keys, reference_rng=self.reference_rng,
                        clip=TRAINING["gradient_clip"], cuda=self.device.type == "cuda")
        if "best_checkpoint" in checkpoint:
            best = checkpoint["best_checkpoint"]
            verify_embedded_best(checkpoint, best)
            self.validate_checkpoint(best)

    def validate_last(self, checkpoint):
        if "best_checkpoint" not in checkpoint:
            raise ValueError("Last is missing its historical Best")
        self.validate_checkpoint(checkpoint)

    def resume(self, path):
        self.validate_last(load_checkpoint(path, torch.device("cpu")))
        checkpoint = super().resume(path)
        self.check_optimizer()
        if json_identity(training_rng_identity(self.device)) != self.history[-1]["steps"][-1]["rng_after_sha256"]:
            raise ValueError("restored generator states differ from the committed RNG chain")
        return checkpoint

    def forward_batch(self, batch, *, split, active_modalities=None):
        output, ce = CandidateRuntime.forward_batch(self, batch, split=split, active_modalities=active_modalities)
        if self.formal_train_dev and not torch.equal(output.availability, output.mask[..., None].expand_as(output.availability)):
            raise ValueError("FULL requires all modalities on all valid rows")
        if self._endpoint_rows is not None:
            self._endpoint_rows.extend(endpoint_rows(batch, output))
        return output, ce

    def endpoint_report(self):
        with self.model.endpoint_cache():
            return super().endpoint_report()


def read_completed(runtime, run, *, epochs=ENDPOINT):
    result = decode((run / "result.json").read_bytes())
    identity = decode((run / "run_identity.json").read_bytes())
    directory = run / "checkpoints"
    files = verify_completed(result, identity, directory, identity=_epoch_identity(runtime, epochs), epochs=epochs,
                             steps_per_epoch=runtime.steps_per_epoch, parameters=PARAMETERS)
    last, best, deploy = (load_checkpoint(directory / name, torch.device("cpu")) for name in files)
    runtime.validate_last(last)
    runtime.validate_checkpoint(best)
    verify_endpoints(last, best, result)
    runtime.model.load_state_dict(best["model_state_dict"], strict=True)
    projected = runtime.model.deployment()
    if _state_identity(cpu_snapshot(projected.state_dict())) != _state_identity(deploy):
        raise ValueError("deployment is not the A006-A projection of Best")
    projected.load_state_dict(deploy, strict=True)
    return result
