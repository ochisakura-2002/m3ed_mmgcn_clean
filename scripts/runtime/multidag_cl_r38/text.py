"""Three isolated MELD text variants of R36 long192. No extra parameters."""
import math

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_r35 import text as r35
from scripts.runtime.multidag_cl_r35.text import (
    EFFECTIVE_BATCH, EPOCHS, FOCUS_POWER, HEAD_LR, LR, MICRO_BATCH, NUM_LABELS, WARMUP, WEIGHT_DECAY, build,
)
from scripts.runtime.multidag_cl_r36 import text as r36

MODES = ("target_first", "wide256", "surprise_aux")
MAX_TOKENS = 256
WIDE_TURNS = 12
LIMITS = {"target_first": 192, "wide256": MAX_TOKENS, "surprise_aux": 192}
SURPRISE = 1
AUX_WEIGHT = 0.3


def _wide_history(tokenizer, past, speaker, budget):
    """Reserve space by priority, then restore chronological order in the actual model input."""
    priority = list(range(len(past)-1, -1, -1))
    same = next((i for i in priority if past[i][0] == speaker), None)
    if same is not None:
        priority = [same] + [i for i in priority if i != same]
    kept = []
    for i in priority[:WIDE_TURNS]:
        name, tokens = past[i]
        tag = "Same " if name == speaker else "Other "
        marker = tokenizer.encode(tag + name + ":", add_special_tokens=False)
        room = budget - len(marker) - bool(kept)
        if room < 1:
            break
        entry = marker + tokens[-room:]
        budget -= len(entry) + bool(kept)
        kept.append((i, entry))
    context = []
    for _, entry in sorted(kept):
        if context:
            context.append(tokenizer.eos_token_id)
        context.extend(entry)
    return context


def encode(tokenizer, rows, mode):
    """Reserve the target first. Traverse by dialogue and utterance ID, retaining input order."""
    if mode not in MODES or not rows:
        raise ValueError("Expected a registered R38 mode and nonempty split")
    if mode == "surprise_aux":
        return r36.encode(tokenizer, rows, "long192")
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
        if mode == "target_first":
            history = r35._history(tokenizer, past, speaker, True, budget)
            if history:
                target = target + [sep, sep] + history
        else:
            history = _wide_history(tokenizer, past, speaker, budget)
            if history:
                target = history + [sep, sep] + target
        seq = [bos] + target + [sep]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device="cpu")
        mask[i, :len(seq)] = 1
        past.append((speaker, tokenizer.encode(" " + utterance, add_special_tokens=False)))
    return {"input_ids": ids, "attention_mask": mask}


def _losses(scores, labels, mode):
    """BCE uses the log odds from the existing seven logits, without a new head."""
    ce = F.cross_entropy(scores, labels, reduction="none")
    if mode != "surprise_aux":
        return ce
    others = torch.cat((scores[:, :SURPRISE], scores[:, SURPRISE+1:]), dim=1)
    odds = scores[:, SURPRISE] - torch.logsumexp(others, dim=1)
    aux = F.binary_cross_entropy_with_logits(odds, (labels == SURPRISE).to(odds.dtype), reduction="none")
    return ce + AUX_WEIGHT * aux


def epoch(model, optimizer, batch, labels, seed, epoch_id, device, mode, epochs=EPOCHS):
    """Keep sampler, dropout seed, LR schedule and gradient accumulation fixed across arms."""
    if mode not in MODES:
        raise ValueError("Unknown R38 mode")
    n = r36._size(batch, LIMITS[mode])
    if (type(epochs) is not int or type(epoch_id) is not int or not 1 <= epoch_id <= epochs
            or labels.device.type != "cpu" or labels.dtype != torch.long
            or labels.shape != (n,) or int(labels.min()) < 0 or int(labels.max()) >= NUM_LABELS):
        raise ValueError("Invalid R38 epoch or labels")
    steps = math.ceil(n/EFFECTIVE_BATCH)
    stream = seed*100000 + epoch_id
    torch.manual_seed(stream)
    generator = torch.Generator(device="cpu").manual_seed(stream)
    order = torch.randperm(n, generator=generator, device="cpu")
    weights = torch.bincount(labels, minlength=NUM_LABELS).clamp_min(1).float().pow(FOCUS_POWER)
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
            losses = _losses(scores, labels[idx].to(device), mode)
            loss = (losses * sample_weights[idx].to(device)).sum()
            (loss/normalizer).backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    avg = total.item() / sample_weights.double().sum().item()
    if not math.isfinite(avg):
        raise FloatingPointError("Nonfinite R38 training loss")
    return dict(loss=avg, steps=steps, lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[-1]["lr"])


@torch.no_grad()
def logits(model, batch, device):
    n = r36._size(batch, MAX_TOKENS)
    model.eval()
    out = torch.cat([r35._forward(model, batch, slice(i, i+MICRO_BATCH), device).cpu()
                     for i in range(0, n, MICRO_BATCH)], dim=0)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite R38 evaluation logits")
    return out
