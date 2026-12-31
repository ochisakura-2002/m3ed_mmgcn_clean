"""R35 text-only MELD controls. One isolated split per encoding call."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


MODES = ("current", "prefix", "focus")
MAX_TOKENS = 128
MICRO_BATCH = 4
EFFECTIVE_BATCH = 16
NUM_LABELS = 7
EPOCHS = 5
LR = 2e-5
HEAD_LR = 5e-5
WEIGHT_DECAY = .01
WARMUP = .1
FOCUS_POWER = -.15


def build(root: Path, seed: int, device: torch.device):
    """Use only the verified local R21 encoder and initialize a new seven-way classifier."""
    root = Path(root).absolute()
    files = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
    if (root.resolve() != root or not root.is_dir() or (root/"adapter_config.json").exists()
            or any(not (root/f).is_file() or (root/f).resolve() != root/f for f in files)):
        raise ValueError("Expected the local RoBERTa-base safetensors snapshot")
    config = json.loads((root/"config.json").read_bytes())
    expected = dict(model_type="roberta", hidden_size=768, num_hidden_layers=12,
                    num_attention_heads=12, intermediate_size=3072, vocab_size=50265,
                    max_position_embeddings=514, type_vocab_size=1)
    if any(config.get(k) != v for k, v in expected.items()) or config.get("auto_map"):
        raise ValueError("Expected a native RoBERTa-base encoder")

    from transformers import RobertaForSequenceClassification, RobertaTokenizerFast

    tokenizer = RobertaTokenizerFast.from_pretrained(str(root), local_files_only=True)
    if (len(tokenizer) != 50265 or
            (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) != (0, 1, 2)):
        raise ValueError("Unexpected RoBERTa token mapping")
    torch.manual_seed(seed)
    model, info = RobertaForSequenceClassification.from_pretrained(
        str(root), local_files_only=True, num_labels=NUM_LABELS, use_safetensors=True,
        torch_dtype=torch.float32, output_loading_info=True)
    head = {name for name, _ in model.named_parameters() if name.startswith("classifier.")}
    if not head or set(info["missing_keys"]) != head or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError("Expected a complete local encoder and a fresh classification head")
    model = model.float().to(device)
    optimizer = torch.optim.AdamW([
        dict(params=model.roberta.parameters(), lr=LR, initial_lr=LR),
        dict(params=model.classifier.parameters(), lr=HEAD_LR, initial_lr=HEAD_LR),
    ], weight_decay=WEIGHT_DECAY, foreach=False)
    return tokenizer, model, optimizer


def _field(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing or empty MELD field " + key)
    return value.strip()


def _history(tokenizer, past, speaker, focus, budget):
    """Reserve space by priority, then restore chronological order in the actual model input."""
    priority = list(range(len(past)-1, -1, -1))
    if focus:
        same = next((i for i in priority if past[i][0] == speaker), None)
        if same is not None:
            priority = [same] + [i for i in priority if i != same]
    kept = []
    for i in priority[:6 if focus else 3]:
        name, tokens = past[i]
        tag = ("Same " if name == speaker else "Other ") if focus else ""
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


def encode(tokenizer, rows, kind):
    """Strictly earlier turns from this dialogue only. Output order follows the incoming rows.

    Preserve up to 126 current tokens first, then the focus speaker cue and prior turns.
    IDs determine order only. The focus arm may reach back past six turns for the most
    recent same-speaker turn, displacing one older turn from the six-turn budget.
    """
    if kind not in MODES or not rows:
        raise ValueError("Expected a registered R35 mode and a nonempty split")
    bos, sep, pad = tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
    ids = torch.full((len(rows), MAX_TOKENS), pad, dtype=torch.long, device="cpu")
    mask = torch.zeros_like(ids)
    order = [(int(r["Dialogue_ID"]), int(r["Utterance_ID"]), i) for i, r in enumerate(rows)]
    previous, past = None, []
    for dialogue, pos, i in sorted(order):
        if min(dialogue, pos) < 0 or previous == (dialogue, pos):
            raise ValueError("Invalid or duplicate MELD utterance ID")
        if previous is None or previous[0] != dialogue:
            past.clear()
        previous = (dialogue, pos)
        row = rows[i]
        text = _field(row, "Utterance")
        target = tokenizer.encode(text, add_special_tokens=False)[:MAX_TOKENS-2]
        if not target:
            raise ValueError("Current utterance has no tokens")
        if kind != "current":
            speaker = _field(row, "Speaker")
            focus = kind == "focus"
            if focus:
                cue = tokenizer.encode("Target " + speaker + ":", add_special_tokens=False) + [sep]
                if len(cue) + len(target) + 2 <= MAX_TOKENS:
                    target = cue + target
            context = _history(tokenizer, past, speaker, focus, MAX_TOKENS-len(target)-4)
            if context:
                target = context + [sep, sep] + target
            past.append((speaker, tokenizer.encode(" " + text, add_special_tokens=False)))
        seq = [bos] + target + [sep]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device="cpu")
        mask[i, :len(seq)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def _size(batch):
    if set(batch) != {"input_ids", "attention_mask"}:
        raise ValueError("Unexpected text input fields")
    ids, mask = batch["input_ids"], batch["attention_mask"]
    if (ids.ndim != 2 or not 0 < ids.shape[1] <= MAX_TOKENS or ids.shape[0] == 0
            or any(t.device.type != "cpu" or t.dtype != torch.long or t.shape != ids.shape
                   for t in batch.values())
            or not ((mask == 0) | (mask == 1)).all() or not mask[:, 0].all()
            or (mask[:, 1:] > mask[:, :-1]).any()):
        raise ValueError("Expected nonempty CPU long token IDs and a valid prefix mask")
    return ids.shape[0]


def _forward(model, batch, index, device):
    # Drop only the common trailing padding of this microbatch.
    width = int(batch["attention_mask"][index].sum(1).max())
    features = {k: v[index, :width].to(device) for k, v in batch.items()}
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        scores = model(**features).logits
    if scores.shape != (len(features["input_ids"]), NUM_LABELS) or scores.dtype != torch.float32:
        raise ValueError("Expected seven float32 logits per input")
    return scores


def _factor(step, total):
    """One-based update. Reach peak LR at the end of warmup, decay to zero after training."""
    warmup = math.ceil(total * WARMUP)
    if step <= warmup:
        return step / warmup
    return (total + 1 - step) / (total + 1 - warmup)


def epoch(model, optimizer, batch, labels, seed, epoch_id, device, kind, epochs=EPOCHS):
    """Train one epoch. Scale gradients once per effective batch, including the short tail."""
    n = _size(batch)
    if (kind not in MODES or type(epochs) is not int or type(epoch_id) is not int
            or not 1 <= epoch_id <= epochs or labels.device.type != "cpu" or labels.dtype != torch.long
            or labels.shape != (n,) or int(labels.min()) < 0 or int(labels.max()) >= NUM_LABELS):
        raise ValueError("Invalid R35 epoch, mode or labels")
    steps = math.ceil(n/EFFECTIVE_BATCH)
    stream = seed*100000 + epoch_id
    torch.manual_seed(stream)
    generator = torch.Generator(device="cpu").manual_seed(stream)
    order = torch.randperm(n, generator=generator, device="cpu")
    weights = torch.ones(NUM_LABELS, dtype=torch.float32)
    if kind == "focus":
        weights = torch.bincount(labels, minlength=NUM_LABELS).clamp_min(1).float().pow(FOCUS_POWER)
    sample_weights = weights[labels]
    total = torch.zeros((), dtype=torch.float64, device=device)
    model.train()
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    for update, group in enumerate(order.split(EFFECTIVE_BATCH), 1):
        scale = _factor((epoch_id-1)*steps + update, epochs*steps)
        for params in optimizer.param_groups:
            params["lr"] = params["initial_lr"] * scale
        optimizer.zero_grad(set_to_none=True)
        normalizer = sample_weights[group].sum().to(device)
        for idx in group.split(MICRO_BATCH):
            scores = _forward(model, batch, idx, device)
            losses = F.cross_entropy(scores, labels[idx].to(device), reduction="none")
            loss = (losses * sample_weights[idx].to(device)).sum()
            (loss/normalizer).backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    avg = total.item() / sample_weights.double().sum().item()
    if not math.isfinite(avg):
        raise FloatingPointError("Nonfinite R35 training loss")
    return dict(loss=avg, steps=steps, lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[-1]["lr"])


@torch.no_grad()
def logits(model, batch, device):
    """Evaluate in the original row order without training labels."""
    n = _size(batch)
    model.eval()
    out = torch.cat([_forward(model, batch, slice(i, i+MICRO_BATCH), device).cpu()
                     for i in range(0, n, MICRO_BATCH)], dim=0)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite R35 evaluation logits")
    return out
