"""Same dialogue batches, data masks and optimizer for both sides of each comparison."""
from time import perf_counter

import torch
from torch.nn import functional as F

from datasets.iemocap.tav_full_audit_dataset import collate
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_parallel_study.meld_model import MeldModel
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.model import RoleModel
from scripts.runtime.multidag_cl_speaker_bands.training import augmented
from scripts.runtime.multidag_cl_speaker_bridge import training as bridge
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from . import ablation, baselines
from .spec import ARMS, PLAN, SEED


def build(mode, meld):
    if mode in baselines.BASELINES:
        return baselines.model_for(mode, meld=meld, seed=SEED)
    if mode == "track_matched":
        return MeldModel("speaker", SEED) if meld else RoleModel(SEED, "speaker")
    name = "shared" if mode in ("single_delta", "hard_ce") else mode
    return ablation.model_for(name, meld=meld, seed=SEED)


def logits(out):
    if torch.is_tensor(out):
        return out
    return out["logits"] if isinstance(out, dict) else out.logits_ta


def objective(model, mode, inputs, labels, meld, index):
    mask = inputs["mask" if meld else "attention_mask"]
    if mode not in ARMS:
        out = model(**inputs)
        if mode == "track_matched" and meld:
            return mr.objective(out, labels, inputs)
        ce = F.cross_entropy(logits(out)[mask], labels[mask])
        return objectives(out, labels, ce)[0]["objective"] if mode == "track_matched" else ce
    args = dict(inputs, return_current=True) if meld else inputs
    if mode in ("half_delta", "single_delta"):
        out = model.alternate(**args)
        return bridge._loss("shared", out, labels, mask, index, meld=meld, args=inputs)[0]["objective"]
    # Execute the corrected view first and restore the dropout stream for the primary view.
    second = bridge._alternate(model, "shared", args)
    first = model(**args)
    if mode not in ("no_prototype", "no_aux", "hard_ce"):
        return bridge._combine("shared", first, second, labels, mask, index,
                               meld=meld, args=inputs)[0]["objective"]

    def term(out):
        z = logits(out)
        ce = F.cross_entropy(z[mask], labels[mask])
        if mode == "no_prototype":
            return mr.objective(out, labels, inputs) if meld else objectives(out, labels, ce)[0]["objective"]
        if mode == "hard_ce":
            return ce
        return augmented("delta", out if meld else out.interactions, z, labels, mask, index, ce, ce)[0]

    return (term(first) + term(second)) * .5


def batches(ds, data, receipt, device, split, epoch=None):
    require(split in ("train", "dev") and (split == "train" or epoch is None), "invalid split or epoch")
    if ds == "meld":
        for chunk, x, y in mr.batches(data[split], receipt["meld"]["batch_size"], device, epoch):
            yield [item["id"] for item in chunk], x, y
    else:
        corpus = {item["dialogue_id"]: item for item in data[split]}
        if epoch is None:
            ids = list(corpus)
            if split == "dev":
                ids = [d for b in receipt["tape"]["dev"]["1"] for d in b["dialogue_ids"]]
            groups = [ids[j:j+16] for j in range(0, len(ids), 16)]
        else:
            groups = [b["dialogue_ids"] for b in receipt["tape"][split][str(epoch)]]
        require(sorted(sum(groups, [])) == sorted(corpus), "dialogue population changed")
        for ids in groups:
            batch = collate([corpus[k] for k in ids])
            yield ids, checked_input(batch, device), batch["labels"].to(device)


def metrics(y, scores, classes):
    z = torch.as_tensor(scores, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.int64)
    require(z.shape == (len(y), classes) and len(y) > 0 and torch.isfinite(z).all()
            and y.min() >= 0 and y.max() < classes, "invalid scores or targets")
    pred = z.argmax(1)
    matrix = torch.bincount(y * classes + pred, minlength=classes ** 2).view(classes, classes)
    tp = matrix.diag().double()
    support = matrix.sum(1)
    f1 = 2 * tp / (matrix.sum(0) + support).clamp_min(1)
    return dict(correct=int(tp.sum()), n=len(y), accuracy=float(tp.sum()/len(y)),
                weighted_f1=float((f1 * support).sum()/len(y)), macro_f1=float(f1.mean()),
                loss=float(F.cross_entropy(z, y)), confusion=matrix.tolist(),
                recall=(tp/support.clamp_min(1)).tolist(), class_f1=f1.tolist())


@torch.no_grad()
def evaluate(model, ds, data, receipt, device, split="dev", zero=""):
    model.eval()
    targets, outputs = [], []
    for _, args, labels in batches(ds, data, receipt, device, split):
        for name in zero:
            field = {"A": "audio", "T": "text", "V": "visual"}[name]
            if ds == "iemocap":
                field += "_features"
            args[field] = torch.zeros_like(args[field])
        mask = labels.ge(0)
        z = logits(model(**args))
        require(z.shape[:2] == labels.shape, "invalid batch logits")
        targets.extend(labels[mask].cpu().tolist())
        outputs.extend(z[mask].cpu().tolist())
    score = metrics(targets, outputs, PLAN[ds]["classes"])
    require(score["n"] == receipt[ds]["counts"][split][1], "missing predictions")
    return score, outputs


def population(ds, data, receipt):
    """Ordered keys for pairing. Exclude all training labels from the exported table."""
    rows, previous = [], {}
    for ids, args, labels in batches(ds, data, receipt, torch.device("cpu"), "dev"):
        mel = ds == "meld"
        speakers = args["speakers" if mel else "speaker_ids_int"]
        visual = args["visual" if mel else "visual_features"]
        for i, did in enumerate(ids):
            for j in range(int(labels[i].ge(0).sum())):
                sp = int(speakers[i, j])
                y = int(labels[i, j])
                last = previous.get((did, sp))
                shift = "first" if last is None else "same" if y == last else "shift"
                rows.append([did, j, sp, y, shift, bool(visual[i, j].ne(0).any())])
                previous[did, sp] = y
    return rows


def train_epoch(model, optimizer, ds, mode, data, rec, epoch, device):
    mel = ds == "meld"
    if mel:
        seed_everything(device, SEED + epoch)
    lr = PLAN["lr"] if epoch <= 8 else PLAN["lr_after_epoch8"]
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    steps = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    count = rec[ds]["steps"]
    for ids, args, labels in batches(ds, data, rec, device, "train", epoch):
        index = (epoch - 1) * count + len(steps)
        before = rng_digest(device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, mode, args, labels, mel, index)
        require(torch.isfinite(loss), f"{ds}/{mode} nonfinite objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PLAN["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        after = rng_digest(device)
        if mode in ARMS and not mel:
            require([before, after] == rec["signatures"][index][:2], "IEMOCAP dropout RNG mismatch")
        steps.append(dict(batch=mr.digest(ids), targets=int(labels.ge(0).sum()), loss=float(loss.detach()),
                          grad_norm=float(norm), rng_in=before, rng_out=after))
    require(len(steps) == count and sum(x["targets"] for x in steps) == rec[ds]["counts"]["train"][1],
            "training coverage mismatch")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    fit, _ = evaluate(model, ds, data, rec, device, "train")
    dev, scores = evaluate(model, ds, data, rec, device)
    peak = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    return dict(epoch=epoch, lr=lr, steps=steps, seconds=seconds, reserved_bytes=peak,
                fit=fit, dev=dev, predicted=torch.tensor(scores).argmax(1).tolist()), scores
