"""MELD R36. Each text arm changes one setting of the R35 focus model."""
import math

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_r35 import text as r35
from scripts.runtime.multidag_cl_r35.text import (
    EFFECTIVE_BATCH, EPOCHS, FOCUS_POWER, HEAD_LR, LR, MICRO_BATCH, NUM_LABELS, WARMUP, WEIGHT_DECAY, build,
)

MODES = ("no_weight", "recent6", "long192")
MAX_TOKENS = 192
LIMITS = {"no_weight": r35.MAX_TOKENS, "recent6": r35.MAX_TOKENS, "long192": MAX_TOKENS}


def _recent(tokenizer, past, speaker, budget):
    """Keep all R35 relationship cues. Only recency determines the budget order."""
    kept = []
    for name, tokens in reversed(past[-6:]):
        tag = "Same " if name == speaker else "Other "
        marker = tokenizer.encode(tag + name + ":", add_special_tokens=False)
        room = budget - len(marker) - bool(kept)
        if room < 1:
            break
        entry = marker + tokens[-room:]
        budget -= len(entry) + bool(kept)
        kept.append(entry)
    context = []
    for entry in reversed(kept):
        if context:
            context.append(tokenizer.eos_token_id)
        context.extend(entry)
    return context


def encode(tokenizer, rows, mode):
    """Reserve the target first. Traverse by dialogue and utterance ID, retaining input order."""
    if mode not in MODES or not rows:
        raise ValueError("Expected a registered R36 mode and nonempty split")
    if mode == "no_weight":
        return r35.encode(tokenizer, rows, "focus")
    limit = LIMITS[mode]
    bos, sep, pad = tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
    ids = torch.full((len(rows), limit), pad, dtype=torch.long, device="cpu")
    mask = torch.zeros_like(ids)
    order = [(int(r["Dialogue_ID"]), int(r["Utterance_ID"]), i) for i, r in enumerate(rows)]
    previous, past = None, []
    for dialogue, pos, i in sorted(order):
        if min(dialogue, pos) < 0 or previous == (dialogue, pos):
            raise ValueError("Invalid or duplicate MELD utterance ID")
        if previous is None or dialogue != previous[0]:
            past.clear()
        previous = (dialogue, pos)
        utterance = r35._field(rows[i], "Utterance")
        speaker = r35._field(rows[i], "Speaker")
        target = tokenizer.encode(utterance, add_special_tokens=False)[:limit-2]
        if not target:
            raise ValueError("Current utterance has no tokens")
        cue = tokenizer.encode("Target " + speaker + ":", add_special_tokens=False) + [sep]
        if len(cue) + len(target) + 2 <= limit:
            target = cue + target
        budget = limit - len(target) - 4
        if mode == "recent6":
            history = _recent(tokenizer, past, speaker, budget)
        else:
            history = r35._history(tokenizer, past, speaker, True, budget)
        if history:
            target = history + [sep, sep] + target
        seq = [bos] + target + [sep]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device="cpu")
        mask[i, :len(seq)] = 1
        past.append((speaker, tokenizer.encode(" " + utterance, add_special_tokens=False)))
    return {"input_ids": ids, "attention_mask": mask}


def _size(batch, limit):
    # R35's size check hardcodes a 128-token ceiling, including for padded inputs.
    if set(batch) != {"input_ids", "attention_mask"}:
        raise ValueError("Unexpected text input fields")
    ids, mask = batch["input_ids"], batch["attention_mask"]
    if (ids.ndim != 2 or not 0 < ids.shape[1] <= limit or ids.shape[0] == 0
            or any(t.device.type != "cpu" or t.dtype != torch.long or t.shape != ids.shape
                   for t in batch.values())
            or not ((mask == 0) | (mask == 1)).all() or not mask[:, 0].all()
            or (mask[:, 1:] > mask[:, :-1]).any()):
        raise ValueError("Expected nonempty CPU long token IDs and a valid prefix mask")
    return ids.shape[0]


def epoch(model, optimizer, batch, labels, seed, epoch_id, device, mode, epochs=EPOCHS):
    """Keep sampler, dropout seed, LR schedule and gradient accumulation fixed across arms."""
    if mode not in MODES:
        raise ValueError("Unknown R36 mode")
    n = _size(batch, LIMITS[mode])
    if (type(epochs) is not int or type(epoch_id) is not int or not 1 <= epoch_id <= epochs
            or labels.device.type != "cpu" or labels.dtype != torch.long
            or labels.shape != (n,) or int(labels.min()) < 0 or int(labels.max()) >= NUM_LABELS):
        raise ValueError("Invalid R36 epoch or labels")
    steps = math.ceil(n/EFFECTIVE_BATCH)
    stream = seed*100000 + epoch_id
    torch.manual_seed(stream)
    generator = torch.Generator(device="cpu").manual_seed(stream)
    order = torch.randperm(n, generator=generator, device="cpu")
    power = 0. if mode == "no_weight" else FOCUS_POWER
    weights = torch.bincount(labels, minlength=NUM_LABELS).clamp_min(1).float().pow(power)
    sample_weights = weights[labels]
    total = torch.zeros((), dtype=torch.float64, device=device)
    model.train()
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    for update, group in enumerate(order.split(EFFECTIVE_BATCH), 1):
        scale = r35._factor((epoch_id-1)*steps + update, epochs*steps)
        for params in optimizer.param_groups:
            params["lr"] = params["initial_lr"] * scale
        optimizer.zero_grad(set_to_none=True)
        normalizer = sample_weights[group].sum().to(device)
        for idx in group.split(MICRO_BATCH):
            scores = r35._forward(model, batch, idx, device)
            losses = F.cross_entropy(scores, labels[idx].to(device), reduction="none")
            loss = (losses * sample_weights[idx].to(device)).sum()
            (loss/normalizer).backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    avg = total.item() / sample_weights.double().sum().item()
    if not math.isfinite(avg):
        raise FloatingPointError("Nonfinite R36 training loss")
    return dict(loss=avg, steps=steps, lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[-1]["lr"])


@torch.no_grad()
def logits(model, batch, device):
    n = _size(batch, MAX_TOKENS)
    model.eval()
    out = torch.cat([r35._forward(model, batch, slice(i, i+MICRO_BATCH), device).cpu()
                     for i in range(0, n, MICRO_BATCH)], dim=0)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite R36 evaluation logits")
    return out
