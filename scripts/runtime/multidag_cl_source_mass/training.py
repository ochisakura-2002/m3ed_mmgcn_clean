"""Frozen graph or training-only class adjustment. Never apply both."""
from functools import partial

import torch

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_role_history.runtime import Routing
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from .model import Candidate, MeldModel
from .spec import ARMS, BATCH_SIZE, MELD_MODES, PLAN, SEED


def histogram(training, classes):
    counts = torch.zeros(classes, dtype=torch.long)
    for row in training:
        labels = row["labels"]
        require(labels.ndim == 1 and labels.dtype == torch.long and labels.numel() > 0
                and 0 <= int(labels.min()) and int(labels.max()) < classes, "invalid training labels")
        counts += torch.bincount(labels.cpu(), minlength=classes)
    require(counts.min().item() > 0, "training split lacks a class")
    return counts.tolist()


def prior_offset(counts, device):
    """Menon et al., 2021, Eq. (10). Empirical class frequencies of this training set only."""
    values = torch.tensor(counts, dtype=torch.float32)
    require(values.ndim == 1 and values.numel() in (6, 7) and values.min() > 0, "invalid training counts")
    return (PLAN["train_prior_scale"] * (values / values.sum()).log()).to(device)


class IemoTrial(Routing):
    modes = tuple(ARMS)
    model_type = Candidate
    protocol = PLAN["schema"]

    def __init__(self, datasets, mode, **options):
        super().__init__(datasets, mode, **options)
        self.offset = prior_offset(histogram(datasets["train"], 6), self.device) if mode == "prior" else None

    def forward_batch(self, batch, *, split, active_modalities=None):
        output, loss = super().forward_batch(batch, split=split, active_modalities=active_modalities)
        if self.offset is not None and split == "train":
            # Keep raw outputs, diagnostic probes, evaluation and auxiliary heads unchanged.
            loss, _ = masked_cross_entropy(output.logits_ta + self.offset, batch["labels"].to(self.device),
                                          output.mask)
        return output, loss


def meld_objective(output, labels, args, *, offset=None):
    if offset is not None:
        output = dict(output, logits=output["logits"] + offset)
    return paired.objective(output, labels, args)


def fit(mode, data, receipt, folder, *, pause_at=None):
    require(mode in receipt["meld"]["modes"] and mode in MELD_MODES, "unregistered MELD fit")
    counts = histogram(data["train"], 7)
    require(counts == receipt["train_counts"]["meld"], "training class frequencies changed")
    device = torch.device("cpu" if receipt["synthetic"] else "cuda:0")
    offset = prior_offset(counts, device) if mode == "prior" else None
    return paired.fit_arm(mode, data, receipt, folder, model_type=MeldModel,
                          loss_fn=partial(meld_objective, offset=offset), pause_at=pause_at)


def qualify_meld(device, counts, modes):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
        for mode in modes:
            model = MeldModel(mode, seed=SEED).to(device).train()
            n = BATCH_SIZE if device.type == "cuda" else 2
            ids = torch.arange(24, device=device).expand(n, -1) % 9
            args = dict(speakers=ids, mask=ids.ge(0), **{key: torch.randn(n, 24, dim, device=device)
                        for key, dim in (("text", 600), ("audio", 300), ("visual", 342))})
            offset = prior_offset(counts, device) if mode == "prior" else None
            loss = meld_objective(model(**args), ids % 7, args, offset=offset)
            loss.backward()
            require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()), "MELD synthetic backward failed")
            del model, loss
    peak = 0
    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved(device)
        require(peak <= torch.cuda.get_device_properties(device).total_memory * .8, "MELD memory budget exceeded")
    return {"modes": list(modes), "synthetic_only": True, "peak_reserved_bytes": peak}
