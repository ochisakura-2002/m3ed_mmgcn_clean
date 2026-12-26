"""P1 Dev replay in the exact R18 batch order. All metrics use fractions.

The native mask, intervention mask and post-intervention visibility are strings
of per-turn bit fields: A=1, V=2, T=4. No absolute dialogue IDs are exported.
"""

from hashlib import sha256

import numpy as np
import torch

from scripts.runtime.multidag_cl_context_fusion.model import _encode
from scripts.runtime.multidag_cl_paper_validation.training import logits
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import digest

MODES = ("shared", "track_matched", "multidag_matched", "dialoguegcn_matched",
         "uni_gru", "utterance_mlp")
CHANNELS = ("A", "V", "T", "AV", "AT", "VT")
FIELDS = ("audio", "visual", "text")
LEVELS = (10, 30, 50, 70, 90)
REPEATS = (1, 2, 3, 4, 5)
DATASETS = ("iemocap", "meld")


def summary(y, pred, classes):
    """Rows = true labels. Include all classes, even if never predicted."""
    y, pred = np.asarray(y), np.asarray(pred)
    if (classes <= 0 or y.ndim != 1 or not y.size or y.shape != pred.shape or
            any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= classes for a in (y, pred))):
        raise ValueError("invalid Dev labels or predictions")
    key = y.astype(np.int64) * classes + pred.astype(np.int64)
    cm = np.bincount(key, minlength=classes ** 2).reshape(classes, classes)
    support, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    correct = int((y == pred).sum())
    if int(tp.sum()) != correct or not np.array_equal(support, np.bincount(y.astype(np.int64), minlength=classes)):
        raise ValueError("confusion matrix consistency failure")
    recall = tp / support.clip(min=1)
    f1 = 2 * tp / (support + predicted).clip(min=1)
    return dict(n=len(y), correct=correct, accuracy=correct / len(y), uar=float(recall.mean()),
                macro_f1=float(f1.mean()), weighted_f1=float(f1 @ support / len(y)),
                confusion=cm.tolist(), support=support.tolist(), predicted=predicted.tolist(),
                tp=tp.tolist(), recall=recall.tolist(), class_f1=f1.tolist())


def interventions(ds, native):
    """Nested, model-independent subsets in flattened Dev order. Round half up."""
    if ds not in DATASETS or native.ndim != 2 or native.shape[1] != 3 or native.dtype != np.bool_:
        raise ValueError("invalid native visibility")
    yield "full", "", 0, 0, np.zeros_like(native)
    for policy in ("off", "zero"):
        for channels in CHANNELS:
            # R18 zeros every row of the channel, even already missing features.
            selected = native if policy == "off" else np.ones_like(native)
            yield policy, channels, 100, 0, selected & [k in channels for k in "AVT"]
    for index, channel in enumerate("AVT"):
        eligible = np.flatnonzero(native[:, index]).tolist()
        if not eligible:
            raise ValueError(f"no available {channel} rows for partial masks")
        for repeat in REPEATS:
            salt = f"r29-p1/{ds}/{channel}/{repeat}/"
            order = sorted(eligible, key=lambda i: sha256((salt + str(i)).encode()).digest())
            for pct in LEVELS:
                drop = np.zeros_like(native)
                drop[order[:(pct * len(order) + 50) // 100], index] = True
                yield "off", channel, pct, repeat, drop


def _native(ds, args):
    if ds == "meld":
        mask = args["mask"]
        visible = torch.stack((args["audio"].ne(0).any(-1), args["visual"].ne(0).any(-1), mask), -1)
    else:
        mask = args["attention_mask"].bool()
        visible = mask[..., None].expand(-1, -1, 3)
        if args.get("availability") is not None:
            visible = visible & args["availability"]
    return mask, visible & mask[..., None]


def _explicit(model, mode, ds, x, valid, visible):
    """Inject availability at the existing projection/interaction gates.

    Missing raw vectors are zero too, so the MultiDAG text LSTM never sees
    the removed text. Its clock and all context states continue as usual.
    """
    if ds == "iemocap" and mode in ("shared", "track_matched"):
        return logits(model(**dict(x, availability=visible)))
    if ds == "meld":
        speakers = x["speakers"]
    else:
        # Identical local role remapping to R18 baselines._Iemocap.forward.
        ids = x["speaker_ids_int"]
        speakers = (valid & ids.ne(ids[:, :1])).long().masked_fill(~valid, -1)
    if mode in ("shared", "track_matched"):
        features = dict(zip("AVT", (x[k] for k in FIELDS)))
        node, _, factors, _ = _encode(model, features, DIMS, visible, valid)
        if mode == "shared":
            node = model._source(node, factors, speakers, visible, valid)
            return model._read(node, speakers, valid, (speakers, valid), None)[2]
        states = model.graph_core(node, speakers, valid)
        return model.classifier(torch.cat((node, *states), -1)) * valid[..., None]
    suffix = "" if ds == "meld" else "_features"
    inputs = {name: x[name + suffix] for name in FIELDS}
    gates = {name: visible[..., j:j + 1] for j, name in enumerate(FIELDS)}
    return model.core(inputs, gates, speakers, valid).masked_fill(~valid[..., None], 0.)


def _bits(values):
    return (values.astype(np.uint8) @ np.array([1, 2, 4], np.uint8) + 48).tobytes().decode("ascii")


def _coverage(ds, policy, channels, native, drop):
    exposed = native & drop
    if policy == "zero":
        # R18 never changes the availability argument. Only MELD A/V
        # availability is recomputed from the zeroed input rows.
        exposed = exposed & [ds == "meld", ds == "meld", False]
    visible = native & ~exposed
    eligible = int(native[:, [k in channels for k in "AVT"]].sum())
    targeted = int((native & drop).sum())
    return dict(native=_bits(native), mask=_bits(drop), visible=_bits(visible),
                native_rule="A,V nonzero; T valid" if ds == "meld" else "AVT available on valid prefix",
                eligible=eligible, targeted=targeted, targeted_fraction=targeted / max(1, eligible),
                added_missing=int(exposed.sum()), effective_fraction=float(exposed.sum() / max(1, eligible)),
                all_missing=int((~visible.any(1)).sum()),
                **{f"missing_{k}": float(1 - visible[:, i].mean()) for i, k in enumerate("AVT")})


def _forward(model, ds, mode, prepared, drop, policy):
    results = []
    offset = 0
    suffix = "" if ds == "meld" else "_features"
    for args, valid, native, count in prepared:
        removed = torch.zeros_like(native)
        removed[valid] = torch.as_tensor(drop[offset:offset + count], device=valid.device)
        offset += count
        x = dict(args)
        for j, name in enumerate(FIELDS):
            key = name + suffix
            x[key] = x[key].masked_fill(removed[..., j:j + 1], 0.)
        if policy == "zero":
            z = logits(model(**x))
        else:
            z = _explicit(model, mode, ds, x, valid, native & ~removed)
        results.append(z[valid])
    scores = torch.cat(results).cpu()
    if scores.shape != (len(drop), 7 if ds == "meld" else 6) or not torch.isfinite(scores).all():
        raise ValueError("incorrect coverage or invalid logits")
    return scores


@torch.no_grad()
def replay(model, ds, mode, seed, batches, full_scores):
    """After external checkpoint and full-logit verification, score 88 unique cases."""
    if ds not in DATASETS or mode not in MODES or model.training:
        raise ValueError("expected a supported Dev arm in eval mode")
    if mode == "shared" and getattr(model, "strength", 0.5) != 0.5:
        raise ValueError("shared replay requires half-strength correction")
    prepared, labels, visibility = [], [], []
    for _, args, targets in batches:
        valid, native = _native(ds, args)
        if not torch.equal(valid, targets.ge(0)):
            raise ValueError("scoring must preserve every valid turn")
        y = targets[valid].cpu()
        prepared.append((args, valid, native, len(y)))
        labels.append(y)
        visibility.append(native[valid].cpu())
    targets = torch.cat(labels).numpy()
    native = torch.cat(visibility).numpy()
    outputs = []
    for policy, channels, pct, repeat, drop in interventions(ds, native):
        scores = _forward(model, ds, mode, prepared, drop, policy)
        if policy == "full" and not torch.equal(scores, torch.as_tensor(full_scores, dtype=scores.dtype, device="cpu")):
            raise ValueError("explicit visibility adapter changed full-input logits")
        pred = scores.argmax(1).tolist()
        stats = summary(targets, pred, scores.shape[1])
        outputs.append(dict(dataset=ds, split="dev", mode=mode, seed=seed, policy=policy,
                            channels=channels, pct=pct, repeat=repeat, pred=pred,
                            logits_sha256=digest(scores.tolist()), **stats,
                            **_coverage(ds, policy, channels, native, drop)))
    return outputs
