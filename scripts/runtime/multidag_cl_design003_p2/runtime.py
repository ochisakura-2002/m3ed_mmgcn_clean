"""Adapt the frozen DESIGN_003 sampler, checkpoint transaction and evaluator."""

from collections import defaultdict
from copy import deepcopy
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.experimental.multidag_cl_p2 import ARMS, DELTA, K, Q, TAU, P2Model, radial
from models.multidag_cl.deep_integrated_003.model import BLOCKS, SEEDS
from models.multidag_cl.paper_reimplementation.config import CurriculumPartitionProfile, CurriculumScheduleProfile
from scripts.analysis.models.multidag_cl.original_dev_analysis import FitView
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import BATCH, CandidateRuntime, checked_input, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import SEED, TRAINING
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector
from scripts.runtime.multidag_cl_paper_reimplementation.curriculum import CurriculumRuntime
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy, seed_everything
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime

PARAMETERS = (2326402, 2325238)


def objectives(output, labels, main_ce):
    losses = {"hard_ce": main_ce, "objective": main_ce}
    counts = {"hard_ce": int(output.mask.sum())}
    available = output.availability
    for name, mask in (("T", available[..., 2]),
                       ("AV", available.all(-1) if output.learning == "L1" else available[..., :2].all(-1))):
        logits = output.auxiliary[name]
        loss, count = masked_cross_entropy(logits, labels, mask) if mask.any() else (logits[mask].sum(), 0)
        key = "text_ce" if name == "T" else "extra_ce"
        total = TRAINING["auxiliary_weights"][name] * loss
        losses.update({key: loss, f"weighted_{key}": total, "objective": losses["objective"] + total})
        counts[key] = count
    return losses, counts


def summarize(values):
    values = values.detach().flatten().double().cpu()
    if not values.numel():
        return {"utterances": 0, "rms": None}
    quantiles = values.quantile(values.new_tensor([0, .1, .5, .9, .99, 1])).tolist()
    return {"utterances": values.numel(), "rms": float(values.square().mean().sqrt()),
            **dict(zip(("min", "p10", "p50", "p90", "p99", "max"), quantiles))}


def visible_for(output, name):
    if name in ("TA", "TV", "direction_TA", "direction_TV"):
        return output.availability[..., 2] & output.availability[..., BLOCKS.index(name[-1])]
    if name.startswith(("p_", "e_", "u_")):
        return output.availability[..., BLOCKS.index(name[-1])]
    return output.mask


def mechanism(output):
    logits = output.logits_ta
    values = {**{f"p_{k}": v for k, v in output.encoded_modalities.items()},
              **{f"e_{k}": v for k, v in output.factors.items()},
              **output.interactions, **output.readout_components,
              "centered_logits": logits - logits.mean(-1, keepdim=True)}
    return {name: radial(tensor.detach()[visible_for(output, name)]).flatten().cpu()
            for name, tensor in values.items()}


def describe(values):
    result = {}
    for name, vector in values.items():
        row = summarize(vector)
        if len(vector) and name.startswith("e_"):
            row.update(below_delta=int((vector < DELTA).sum()), at_or_below_delta=int((vector <= DELTA).sum()),
                       ge_3tau=int((vector >= 3 * TAU).sum()))
        if name == "y" and len(vector):
            row["above_Q"] = int((vector > Q).sum())
        result[name] = row
    return result


@torch.no_grad()
def weights(model, effective):
    raw = model.interaction.weight.detach().double().cpu()
    applied = effective.detach().double().cpu()
    return {"raw_fro": float(raw.norm()), "raw_fro_over_K": float(raw.norm()) / K,
            "effective_fro": float(applied.norm()), "effective_spectral": float(torch.linalg.matrix_norm(applied, ord=2))}


def gradient_statistics(output, losses, named_parameters):
    names, params = zip(*named_parameters)
    keys = ("hard_ce", "text_ce", "extra_ce")
    pairs = [(key, losses[key]) for key in keys]
    rows = {}
    factors = tuple(output.factors.values())
    pair_names = tuple(name for name in ("TA", "TV", "direction_TA", "direction_TV") if name in output.interactions)
    interactions = tuple(output.interactions[name] for name in pair_names)
    gradients = [torch.autograd.grad(loss, (*params, *factors, *interactions),
                                    allow_unused=True, retain_graph=i < 2)
                 for i, (_, loss) in enumerate(pairs)]

    def norm(grad):
        return float(grad.detach().double().square().sum()) if grad is not None else 0.0

    groups = defaultdict(list)
    for i, name in enumerate(names):
        parts = name.split(".")
        group = ".".join(parts[:2]) if parts[0] in ("encoders", "auxiliary_heads") else parts[0]
        groups[group].append(i)
        groups["all"].append(i)
    for group, indices in groups.items():
        report = {}
        for i, name in enumerate(keys):
            total = sum(norm(gradients[i][p]) for p in indices) ** .5
            report[name] = {"norm": total, "weighted_norm": total * (1 if i == 0 else .10),
                            "tensors": sum(gradients[i][p] is not None for p in indices)}
            for j in range(i):
                shared = [(gradients[j][p].detach().double(), gradients[i][p].detach().double()) for p in indices
                          if gradients[j][p] is not None and gradients[i][p] is not None]
                denom = (sum(norm(a) for a, _ in shared) * sum(norm(b) for _, b in shared)) ** .5
                dot = sum(float((a * b).sum()) for a, b in shared)
                report[f"cosine_{keys[j]}_{name}"] = dot / denom if denom else None
                report[f"shared_tensors_{keys[j]}_{name}"] = len(shared)
        rows[group] = report
    for m, factor, *grads in zip(output.factors, factors, *(g[len(params):] for g in gradients)):
        value = factor.detach().double()
        length = value.norm(dim=-1, keepdim=True)
        direction = value / torch.where(length > 0, length, 1)
        report = {}
        for key, grad in zip(keys, grads):
            if grad is not None:
                grad = grad.detach().double()
                along = (direction * grad).sum(dim=-1, keepdim=True) * direction
                above = (length[..., 0] / factor.shape[-1] ** .5 >= DELTA)
                tangent = grad - along
                report[key] = {"radial_norm": norm(along) ** .5, "tangential_norm": norm(tangent) ** .5,
                               "above_delta_radial": norm(along[above]) ** .5,
                               "above_delta_tangential": norm(tangent[above]) ** .5,
                               "below_delta_radial": norm(along[~above]) ** .5,
                               "below_delta_tangential": norm(tangent[~above]) ** .5}
        rows[f"factor_{m}"] = report
    for j, name in enumerate(pair_names):
        rows[f"pair_{name}"] = {key: {"norm": norm(g[len(params) + len(factors) + j]) ** .5,
                                     "connected": g[len(params) + len(factors) + j] is not None}
                                for key, g in zip(keys, gradients)}
    return rows


class Runtime(CandidateRuntime):
    def __init__(self, arm, datasets, *, experiment, data_identity, git_head, synthetic,
                 historical_pairing=None, rng_chain=None):
        if (arm not in ARMS or set(datasets) != {"train", "dev"} or type(synthetic) is not bool
                or not synthetic and (historical_pairing is None or rng_chain is None)):
            raise ValueError("P2 requires explicit synthetic CPU or certified formal CUDA Train/Dev")
        self.device = torch.device("cpu" if synthetic else "cuda:0")
        self.arm, self.experiment = arm, deepcopy(experiment)
        self.synthetic_only, self.formal_train_dev = synthetic, not synthetic
        self.dataset_factory, self.data_identity, self.git_head = datasets.__getitem__, data_identity, git_head
        self.train_label_smoothing = 0.0
        seed_everything(self.device, SEED)
        rng = training_rng_identity(self.device)
        self.model = P2Model(arm).to(self.device)
        self.model.audit_config = {"schema": "merc_design003_p2_loader_v1",
                                   "training": {"seed": SEED, "curriculum": False}}
        tensors = {name: tensor.detach().cpu() for name, tensor in self.model.named_parameters()}
        self.initialization = {"seeds": SEEDS, "all_sha256": state_digest(tensors),
            "shared_sha256": state_digest({k: v for k, v in tensors.items() if not k.startswith("graph_core.")}),
            "graph_sha256": state_digest({k: v for k, v in tensors.items() if k.startswith("graph_core.")}),
            "first_update_rng": rng}
        self.parameter_count = sum(t.numel() for t in tensors.values())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != PARAMETERS:
            raise ValueError("P2 training/deployment parameter identity differs")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=TRAINING["learning_rate"],
            betas=tuple(TRAINING["betas"]), eps=TRAINING["eps"], weight_decay=TRAINING["weight_decay"],
            foreach=TRAINING["foreach"])
        self.selector, self.optimizer_steps, self.epoch, self.best_checkpoint = ValidationCheckpointSelector(), 0, 0, None
        self.curriculum = CurriculumRuntime.from_training_dataset(
            self.dataset("train"), split="train", bucket_count=7,
            partition_profile=CurriculumPartitionProfile.BALANCED_STABLE_CONTIGUOUS,
            schedule_profile=CurriculumScheduleProfile.OFFICIAL_ONE_BUCKET_PER_EPOCH, enabled=False)
        self.history, self._populations, self._dev_trace = [], {}, None
        populations = {}
        for split, dataset in datasets.items():
            examples = [(row["dialogue_id"], tuple(row["utterance_ids"])) for row in dataset]
            self._populations[split] = sorted(examples)
            populations[split] = {"sha256": json_identity(examples), "dialogues": len(examples),
                                  "utterances": sum(len(ids) for _, ids in examples)}
        self.pairing = {"population": populations, "train": {}, "dev": None}
        self.f0_pairing = deepcopy(historical_pairing)
        self.rng_chain = rng_chain
        if self.f0_pairing and populations != self.f0_pairing["population"]:
            raise ValueError("P2 population differs from frozen P")
        self.steps_per_epoch = (len(datasets["train"]) + BATCH - 1) // BATCH
        self.diagnostic_batch = collate([self.dataset("dev")[0]])
        self.initial_diagnostics = None
        if training_rng_identity(self.device) != rng:
            raise ValueError("runtime construction consumed training RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "merc_design003_p2_checkpoint_r2_v1",
                "sampler_binding_sha256": json_identity(self.f0_pairing)}

    def train_step(self, batch):
        if self.optimizer_steps == 0:
            self.initial_diagnostics = self.diagnose()
        start = perf_counter()
        rng = json_identity(training_rng_identity(self.device))
        self.optimizer.zero_grad(set_to_none=True)
        with observe_dropout(self.model.classifier[4]) as dropout:
            output, ce = self.forward_batch(batch, split="train")
        if dropout != [{"shape": [*output.mask.shape, 300], "training": True}]:
            raise ValueError("unexpected P2 dropout call")
        after_dropout = json_identity(training_rng_identity(self.device))
        if self.rng_chain is not None and self.rng_chain[self.optimizer_steps] != [rng, after_dropout, dropout]:
            raise ValueError("current update RNG/Dropout differs from historical P before optimizer step")
        losses, counts = objectives(output, batch["labels"].to(self.device), ce)
        if not self.synthetic_only and len(set(counts.values())) != 1:
            raise ValueError("formal TAV denominators must coincide")
        if not torch.isfinite(losses["objective"]):
            raise ValueError("nonfinite P2 objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_steps += 1
        after = json_identity(training_rng_identity(self.device))
        if after != after_dropout:
            raise ValueError("optimizer update unexpectedly consumed Dropout RNG")
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{key: float(value.detach()) for key, value in losses.items()},
                "dropout": dropout, "rng_before_sha256": rng,
                "rng_after_sha256": after,
                "dialogue_ids_json": list(batch["dialogue_ids"]),
                "utterance_ids_json": [list(row) for row in batch["utterance_ids"]],
                "batch_sha256": json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"]))),
                "gradient_norm": norm, "clipped": norm > clip, "update_seconds": perf_counter() - start}

    def diagnose(self):
        devices = [self.device.index] if self.device.type == "cuda" else []
        modes = {module: module.training for module in self.model.modules()}
        rng = training_rng_identity(self.device)
        batch = self.diagnostic_batch
        weights_sha = tuple(p.grad for p in self.model.parameters())
        try:
            self.model.eval()
            with torch.random.fork_rng(devices=devices), torch.enable_grad():
                torch.random.default_generator.manual_seed(SEED * 100000 + 307)
                if devices:
                    torch.cuda.default_generators[devices[0]].manual_seed(SEED * 100000 + 307)
                output = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                labels = batch["labels"].to(self.device)
                ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
                losses, counts = objectives(output, labels, ce)
                gradients = gradient_statistics(output, losses, tuple(self.model.named_parameters()))
                scales = describe(mechanism(output))
                scales["W"] = weights(self.model, output.effective_weight)
        finally:
            for module, mode in modes.items():
                module.training = mode
        if (training_rng_identity(self.device) != rng
                or any(p.grad is not prior for p, prior in zip(self.model.parameters(), weights_sha))):
            raise ValueError("diagnostics changed training RNG or gradients")
        return {"utterance_ids": [list(ids) for ids in batch["utterance_ids"]],
                "scale": scales, "gradient": gradients, "denominators": counts,
                "loss": {key: float(val.detach()) for key, val in losses.items()},
                "track_readout_applicable": True}

    @torch.no_grad()
    def distributions(self, *, e0_fit_batch=False):
        rng = training_rng_identity(self.device)
        mode = self.model.training
        result = {}
        try:
            self.model.eval()
            for split in (("E0_Fit_batch",) if e0_fit_batch else ("Fit", "Dev")):
                if split == "E0_Fit_batch":
                    batches = [next(iter(AuditRuntime.loader(self, "train", epoch=1)))]
                elif split == "Fit":
                    batches = torch.utils.data.DataLoader(FitView(self.dataset("train")), batch_size=BATCH,
                        collate_fn=collate, num_workers=0, generator=torch.Generator().manual_seed(SEED))
                else:
                    batches = AuditRuntime.loader(self, "dev")
                values, uids = defaultdict(list), []
                weight_summary = None
                for batch in batches:
                    output = self.model(**checked_input(batch, self.device), collect_mechanism=True)
                    quantities = mechanism(output)
                    for name, vector in quantities.items():
                        values[name].append(vector)
                    uids.extend(uid for dialogue in batch["utterance_ids"] for uid in dialogue)
                    if weight_summary is None:
                        weight_summary = weights(self.model, output.effective_weight)
                result[split] = {"count": len(uids), "ids_sha256": json_identity(uids),
                                 "W": weight_summary,
                                 "scale": describe({name: torch.cat(chunks) for name, chunks in values.items()})}
        finally:
            self.model.train(mode)
        if training_rng_identity(self.device) != rng:
            raise ValueError("distribution pass consumed training RNG")
        return result

    def endpoint_report(self):
        return {**super().endpoint_report(), "distributions": self.distributions(), "fixed": self.diagnose()}
