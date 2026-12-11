"""R05 objectives and audit adapters for the frozen V1 epoch transactions."""

from math import isclose, isfinite
from time import perf_counter

import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import require_split
from models.experimental.v2_r05.model import CURRENT_WEIGHT, PARAMETERS, RATE, R05
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import (
    CandidateRuntime, objectives as v1_objectives, observe_dropout, read_completed,
)
from scripts.runtime.multidag_cl_e1.runtime import _epoch_identity, _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import TrainDevRuntime, cpu_snapshot
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import BATCH_FIELDS, MODEL_INPUTS

from .spec import TRAINING, UPDATES


def main_ce(output, labels):
    return F.nll_loss(output.logits_ta[output.mask], labels[output.mask])


def objectives(output, labels, final_ce):
    losses, counts = v1_objectives(output, labels, final_ce)
    losses["current_ce"] = F.nll_loss(output.log_p[output.mask], labels[output.mask])
    losses["objective"] = losses["objective"] + CURRENT_WEIGHT * losses["current_ce"]
    return losses, counts


def split_initialization(model, v1):
    source = dict(v1.named_parameters())
    actual = dict(model.named_parameters())
    slices = {"classifier.0.weight": source["classifier.0.weight"][:, :384],
              "history_head.0.weight": source["classifier.0.weight"][:, 384:]}
    shared = {name: slices.get(name, weight) for name, weight in source.items()}
    shared["history_head.0.weight"] = slices["history_head.0.weight"]
    if any(not torch.equal(actual[name], expected) for name, expected in shared.items()):
        raise ValueError("R05 V1 initialization slices differ")
    if torch.count_nonzero(model.history_head[0].bias):
        raise ValueError("R05 history first bias is nonzero")
    private = {key: val.detach().cpu() for key, val in actual.items() if key not in shared}
    return {"history_seed": model.history_seed, "private_sha256": state_digest(private),
            "all_sha256": state_digest({key: val.detach().cpu() for key, val in actual.items()}),
            "common_and_slices_exact": True}


@torch.no_grad()
def stats(output):
    valid = output.mask
    lp, lt = output.log_p[valid], output.log_t[valid]
    available = output.past_available[valid]
    p, t = lp.exp(), lt.exp()
    flow = (RATE * available[:, None, None] * p[..., :, None] * t).masked_fill(
        torch.eye(6, dtype=torch.bool, device=t.device), 0.)
    tv = (output.prob_ta[valid] - p).abs().sum(-1) * .5
    return p, t, flow, tv


def norm(parameters):
    return sum(float(p.grad.detach().double().square().sum()) for p in parameters if p.grad is not None) ** .5


def signature(step):
    return [step["rng_before_sha256"], step["rng_after_sha256"], step["dropout"]]


def check_update(step, *, enabled, expected_support=None):
    n = step["valid_targets"]
    counts = step["denominators"]
    keys = ("hard_ce", "text_ce", "extra_ce", "objective", "gradient_norm")
    goal = step["hard_ce"] + .1 * step["text_ce"] + .1 * step["extra_ce"]
    if enabled:
        goal += CURRENT_WEIGHT * step["current_ce"]
        keys += ("current_ce",)
    if (n <= 0 or set(counts) != {"hard_ce", "text_ce", "extra_ce"}
            or counts["hard_ce"] != n or not all(0 <= count <= n for count in counts.values())
            or not all(isfinite(step[key]) and step[key] >= 0 for key in keys)
            or not isclose(step["objective"], goal, abs_tol=1e-6, rel_tol=1e-6)
            or step["clipped"] != (step["gradient_norm"] > TRAINING["gradient_clip"])):
        raise ValueError("R05 objective or denominators differ")
    if enabled:
        record = step["transport"]
        support = record["past_available"]
        if (not 0 <= support <= n or expected_support is not None and support != expected_support
                or not 0 <= record["tv_max"] <= RATE + 1e-6
                or any(not isfinite(v) or v < 0 for group in ("gradient_before_clip", "gradient_after_clip")
                       for v in record[group].values())):
            raise ValueError("R05 transport support, TV or gradients differ")


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, reference=None, support=None):
        if not synthetic and (reference is None or len(support or ()) != UPDATES):
            raise ValueError("formal R05 needs certified V1, tape and strict past support")
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity, git_head=git_head,
                         device="cpu" if synthetic else "cuda:0", synthetic=synthetic,
                         historical_pairing=reference.paired["pairing"] if reference else None)
        original = self.model
        self.model = R05().to(self.device)
        self.model.audit_config = original.audit_config
        self.transport_initialization = split_initialization(self.model, original)
        if (training_rng_identity(self.device) != self.initialization["first_update_rng"] or
                reference and json_identity(self.initialization) != json_identity(reference.paired["p"]["initialization"])):
            raise ValueError("R05 construction changed original RNG or initialization lineage")
        self.enabled, self.support = True, support
        self.reference_rng = reference.paired["rng_chain"] if reference else None
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("R05 enumerated parameter sizes differ")
        self.optimizer = type(self.optimizer)(self.model.parameters(), **self.optimizer.defaults)

    @property
    def identity(self):
        return {**super().identity, "schema": "multidag_cl_v2_r05_checkpoint_v1",
                "transport_initialization": self.transport_initialization}

    def forward_batch(self, batch, *, split, active_modalities=None):
        require_split(split)
        if set(batch) != BATCH_FIELDS or batch["split"] != split or (split == "train" and active_modalities is not None):
            raise ValueError("invalid R05 split, batch or modality selector")
        inputs = {key: batch[key].to(self.device) for key in MODEL_INPUTS}
        labels = batch["labels"].to(self.device)
        mask = inputs["attention_mask"]
        if labels.dtype != torch.int64 or labels.shape != mask.shape or ((labels[mask] < 0) | (labels[mask] >= 6)).any():
            raise ValueError("invalid R05 valid targets")
        self.model.train(split == "train")
        output = self.model(**inputs, active_modalities=active_modalities)
        if (not torch.equal(output.mask, mask) or (labels[~output.mask] != -100).any()
                or not all(torch.isfinite(value).all() for value in (output.logits_ta, output.log_p, output.log_t))):
            raise ValueError("invalid R05 output or padded targets")
        return output, main_ce(output, labels)

    @torch.no_grad()
    def transport_report(self):
        mode = self.model.training
        predictions = []
        try:
            for batch in self.loader("dev"):
                output, _ = self.forward_batch(batch, split="dev")
                valid = output.mask
                p, t, flow, tv = (x.cpu().tolist() for x in stats(output))
                lp = output.log_p[valid].cpu().tolist()
                past = output.past_available[valid].cpu().tolist()
                pi = output.prob_ta[valid].cpu().tolist()
                final_log = output.logits_ta[valid].cpu().tolist()
                gold = batch["labels"][valid.cpu()].tolist()
                ids = [uid for dialogue in batch["utterance_ids"] for uid in dialogue]
                if not len(ids) == len(p) == len(gold):
                    raise ValueError("R05 diagnostic population disagrees with the batch")
                predictions.extend({"utterance_id": uid, "true_label": y, "p": a, "log_p": b, "T": c, "flow": d,
                                    "pi": e, "log_pi": f, "tv": v, "past_available": h}
                                   for uid, y, a, b, c, d, e, f, v, h in
                                   zip(ids, gold, p, lp, t, flow, pi, final_log, tv, past))
        finally:
            self.model.train(mode)
        return predictions

    def endpoint_report(self):
        report = super().endpoint_report()
        report["transport"] = self.transport_report()
        return report

    def expected_support(self, index):
        if self.support is None:
            return None
        row = self.support[index]
        return row["targets"] - len(row["dialogue_ids"])

    def train_step(self, batch):
        index = self.optimizer_steps
        if index >= UPDATES:
            raise ValueError("R05 optimizer budget exhausted")
        started = perf_counter()
        before = json_identity(training_rng_identity(self.device))
        if index == 0:
            self.initial_diagnostics = self.transport_report()
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as calls:
            output, ce = self.forward_batch(batch, split="train")
        after = json_identity(training_rng_identity(self.device))
        if (calls != [{"shape": [*output.mask.shape, 300], "training": True}]
                or self.reference_rng is not None and [before, after, calls] != self.reference_rng[index]):
            raise ValueError("R05 Dropout or update RNG differs from V1")
        losses, counts = objectives(output, batch["labels"].to(self.device), ce)
        if self.support is not None:
            expected = self.support[index]
            digest = json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"])))
            if digest != expected["batch_sha256"] or counts["hard_ce"] != expected["targets"]:
                raise ValueError("R05 batch differs from the audited tape")
        if (not all(torch.isfinite(x) for x in losses.values()) or
                self.formal_train_dev and len(set(counts.values())) != 1):
            raise ValueError("nonfinite R05 loss or wrong formal TAV support")
        available = output.past_available[output.mask]
        p, t, flow, tv = stats(output)
        transport = {"past_available": int(available.sum()), "mean_source_p": p.mean(0).tolist(),
                     "mean_T": t[available].mean(0).tolist() if available.any() else None,
                     "flow_by_source_and_target": flow.sum(0).tolist(),
                     "total_flow": float(flow.sum()), "tv_mean": float(tv.mean()), "tv_max": float(tv.max())}
        losses["objective"].backward()
        branches = {"current_head": self.model.classifier, "history_head": self.model.history_head,
                    "history_readouts": self.model.graph_core.readouts}
        transport["gradient_before_clip"] = {name: norm(layer.parameters()) for name, layer in branches.items()}
        clip = TRAINING["gradient_clip"]
        grad = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        transport["gradient_after_clip"] = {name: norm(layer.parameters()) for name, layer in branches.items()}
        record = {"step": index + 1, "valid_targets": counts["hard_ce"], "denominators": counts,
                  **{name: float(value.detach()) for name, value in losses.items()}, "gradient_norm": grad,
                  "clipped": grad > clip, "transport": transport, "dropout": calls,
                  "rng_before_sha256": before, "rng_after_sha256": after}
        check_update(record, enabled=True, expected_support=self.expected_support(index))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if json_identity(training_rng_identity(self.device)) != after:
            raise ValueError("R05 diagnostics, backward or optimizer advanced the original RNG")
        self.optimizer_steps += 1
        return {**record, "update_seconds": perf_counter() - started}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds)
        if epoch == 1:
            self.history[-1]["initial_transport"] = self.initial_diagnostics
        return TrainDevRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        previous = json_identity(self.initialization["first_update_rng"])
        for epoch in checkpoint["history"]:
            for step in epoch["steps"]:
                index = step["step"] - 1
                check_update(step, enabled=True, expected_support=self.expected_support(index))
                if (step["rng_before_sha256"] != previous or
                        self.reference_rng is not None and signature(step) != self.reference_rng[index]):
                    raise ValueError("R05 checkpoint RNG continuity differs")
                previous = step["rng_after_sha256"]


def make_runtime(datasets, *, experiment, data_identity, git_head, synthetic, enabled, reference=None, support=None):
    options = dict(experiment=experiment, data_identity=data_identity, git_head=git_head, synthetic=synthetic)
    if enabled is True:
        return Runtime(datasets, reference=reference, support=support, **options)
    if enabled is not False or not synthetic:
        raise ValueError("OFF uses the original V1 and is local synthetic only")
    runtime = CandidateRuntime(PRODUCT, datasets, **options)
    runtime.enabled = False
    return runtime


def completed(runtime, run, *, epochs):
    if not runtime.enabled:
        return read_completed(runtime, run, epochs=epochs)
    result = read_json(run / "result.json")
    validate_hold(result)
    files = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
    paths = {name: run / "checkpoints" / name for name in files}
    if (read_json(run / "run_identity.json") != _epoch_identity(runtime, epochs)
            or result["experiment"] != runtime.experiment or result["initialization"] != runtime.initialization
            or result["synthetic_only"] != runtime.synthetic_only or result["endpoint_epoch"] != epochs
            or result["optimizer_steps"] != epochs * runtime.steps_per_epoch
            or (result["parameter_count"], result["deployment_parameter_count"]) != PARAMETERS
            or result["checkpoints"] != {name: sha256_file(path) for name, path in paths.items()}):
        raise ValueError("R05 completed run identity differs")
    last, best, deploy = (load_checkpoint(paths[name], torch.device("cpu")) for name in files)
    for checkpoint in (last, best):
        runtime.validate_checkpoint(checkpoint)
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != epochs or best["epoch"] != selected or result["best_epoch"] != selected
            or last["history"] != result["history"] or last["batch_pairing"] != result["batch_pairing"]
            or best["history"] != last["history"][:selected] or last["history"][-1]["dev"] != result["E30"]["metrics"]
            or last["history"][selected - 1]["dev"] != result["Best"]["metrics"]
            or _state_identity(best["model_state_dict"]) != _state_identity(last["best_checkpoint"]["model_state_dict"])):
        raise ValueError("R05 selected checkpoint or trajectory differs")
    runtime.model.load_state_dict(best["model_state_dict"])
    if _state_identity(cpu_snapshot(runtime.model.deployment().state_dict())) != _state_identity(deploy):
        raise ValueError("R05 deployment is not the strict Best projection")
    return result
