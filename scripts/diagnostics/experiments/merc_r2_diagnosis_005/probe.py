"""Freeze the private tap and fit only the per-fold linear readouts."""

from math import sqrt
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_info, threadpool_limits
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.deep_integrated_003.model import BLOCKS, PRIVATE, PRODUCT, RAW
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

from . import LABELS, SESSIONS


class SolverFailure(ValueError):
    def __init__(self, record):
        super().__init__(f"{record['session']}/{record['arm']}: invalid Logistic solution")
        self.record = record


def batch_availability(items, mask):
    visible = mask[..., None].expand(*mask.shape, len(BLOCKS)).clone()
    for index, item in enumerate(items):
        if "availability" in item:
            source = item["availability"]
            length = len(item["utterance_ids"])
            if source.shape != (length, len(BLOCKS)) or source.dtype != torch.bool:
                raise ValueError("availability must be bool [valid turns, A/V/T]")
            visible[index, :length] = source
    return visible


@torch.inference_mode()
def private_blocks(model, batch, availability):
    if model.arm != PRODUCT or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("private tap requires frozen eval V1 P-Track")
    mask = batch["attention_mask"]
    if availability.shape != (*mask.shape, len(BLOCKS)) or availability.dtype != torch.bool:
        raise ValueError("invalid batch availability")
    availability = availability & mask[..., None]
    blocks = {}
    for index, name in enumerate(BLOCKS):
        x = batch[{"T": "text_features", "A": "audio_features", "V": "visual_features"}[name]]
        if (x.dtype != torch.float32 or x.shape != (*mask.shape, RAW[name])
                or not torch.isfinite(x).all() or torch.count_nonzero(x[~mask])):
            raise ValueError(f"invalid raw input or nonzero padding for {name}")
        visible = availability[..., index]
        # ResidualEncoder returns the post-output_norm, post-mask tensor first.
        encoded, _ = model.encoders[name](x, visible)
        if (encoded.shape != (*mask.shape, PRIVATE[name]) or not torch.isfinite(encoded).all()
                or torch.count_nonzero(encoded[~visible])):
            raise ValueError(f"invalid private block for {name}")
        blocks["p" + name] = encoded
    return blocks


def raw_blocks(data):
    blocks = {name: [] for name in BLOCKS}
    seen, visibility = [], []
    feature_keys = {"T": "text_features", "A": "audio_features", "V": "visual_features"}
    for item in data.items.values():
        ids = item["utterance_ids"]
        seen.extend(ids)
        availability = item.get("availability", torch.ones(len(ids), len(BLOCKS), dtype=torch.bool))
        if availability.shape != (len(ids), len(BLOCKS)) or availability.dtype != torch.bool:
            raise ValueError("invalid dialogue availability")
        visibility.append(availability.numpy())
        for name, parts in blocks.items():
            values = item[feature_keys[name]]
            if values.shape != (len(ids), RAW[name]) or values.dtype != torch.float32 or not torch.isfinite(values).all():
                raise ValueError(f"invalid raw block {name}")
            parts.append(values.numpy())
    if seen != [r["utterance_id"] for r in data.rows]:
        raise ValueError("raw block order differs from the canonical Train population")
    return {k: np.concatenate(parts) for k, parts in blocks.items()}, np.concatenate(visibility)


def encode_population(model, data, visibility):
    parts = {"p" + name: [] for name in BLOCKS}
    items = list(data.items.values())
    seen, offset = [], 0
    versions = [p._version for p in model.parameters()]
    for start in range(0, len(items), 16):
        chunk = items[start:start + 16]
        batch = collate(chunk)
        mask = batch["attention_mask"]
        visible = batch_availability(chunk, mask)
        count = int(mask.sum())
        if not np.array_equal(visible[mask].numpy(), visibility[offset:offset + count]):
            raise ValueError("private export availability differs from raw")
        for name, block in private_blocks(model, batch, visible).items():
            parts[name].append(block[mask].numpy())
        seen.extend(uid for ids in batch["utterance_ids"] for uid in ids)
        offset += count
    if seen != [row["utterance_id"] for row in data.rows] or versions != [p._version for p in model.parameters()]:
        raise ValueError("private export changed row order or frozen parameters")
    return {name: np.concatenate(values) for name, values in parts.items()}


def standardize(x, visible, fit, floor):
    if (x.ndim != 2 or visible.dtype != bool or fit.dtype != bool
            or visible.shape != fit.shape or visible.shape != x.shape[:1] or not np.isfinite(x).all()):
        raise ValueError("invalid feature block, availability or split")
    train = x[fit & visible].astype(np.float64)
    if not len(train):
        raise ValueError("fit side has no visible rows for this block")
    mean = train.mean(0)
    sigma = train.std(0, ddof=0)
    small = sigma <= floor
    scale = np.where(small, 1.0, sigma)
    transformed = (x - mean) / (scale * sqrt(x.shape[1]))
    transformed[~visible] = 0
    if not np.isfinite(transformed).all():
        raise ValueError("nonfinite standardized features")
    return transformed, {
        "fit_visible": len(train), "missing": int((~visible).sum()),
        "visible_all_zero": int(((x == 0).all(axis=1) & visible).sum()),
        "fit_visible_all_zero": int(((train == 0).all(axis=1)).sum()),
        "unit_scale_columns": int(small.sum()),
        "mean_scale_sha256": json_identity([mean.tolist(), scale.tolist()]),
    }


def objective(theta, x, gold, penalty):
    dim, k = x.shape[1], len(LABELS)
    w = theta[:dim * k].reshape(dim, k)
    scores = x @ w + np.append(theta[dim * k:], 0.)
    partition = logsumexp(scores, axis=1)
    rows = np.arange(len(gold))
    value = (partition - scores[rows, gold]).mean() + 0.5 * penalty * np.sum(w * w)
    errors = np.exp(scores - partition[:, None])
    errors[rows, gold] -= 1
    errors /= len(gold)
    gradient = np.concatenate(((x.T @ errors + penalty * w).ravel(), errors.sum(0)[:-1]))
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise FloatingPointError("nonfinite Logistic objective or gradient")
    return value, gradient


def solve(x, gold, evaluation, session, arm, branch, cfg, record_result):
    penalty, options = cfg["lambda"][branch], cfg["solver"]
    n_parameters = x.shape[1] * len(LABELS) + len(LABELS) - 1
    record = {"session": session, "arm": arm, "branch": branch, "lambda": penalty,
              "parameters": n_parameters, "scipy": scipy.__version__, "fit_rows": len(x),
              "evaluation_rows": len(evaluation)}
    start = perf_counter()
    try:
        if (x.dtype != np.float64 or evaluation.dtype != np.float64 or gold.dtype.kind not in "iu"
                or gold.shape != x.shape[:1] or set(gold) != set(range(len(LABELS)))):
            raise ValueError("FP64 fit features and six supported fit labels required")
        nfev = 0

        def evaluate(theta):
            nonlocal nfev
            if nfev == options["maxfun"]:
                raise RuntimeError("objective evaluation budget exhausted")
            nfev += 1
            return objective(theta, x, gold, penalty)

        result = minimize(evaluate, np.zeros(n_parameters, dtype=np.float64),
                          method="L-BFGS-B", jac=True, options=options)
        grad = float(np.max(np.abs(result.jac)))
        finite = bool(np.isfinite([result.fun, grad]).all() and np.isfinite(result.x).all())
        valid = bool(result.success and finite and grad <= cfg["gradient_limit"]
                     and result.nit <= options["maxiter"] and result.nfev == nfev <= options["maxfun"])
        record.update(success=valid, optimizer_success=bool(result.success), status=int(result.status),
                      message=str(result.message), iterations=int(result.nit), evaluations=nfev,
                      objective=float(result.fun) if finite else None, gradient_inf=grad if finite else None)
        if valid:
            cut = x.shape[1] * len(LABELS)
            scores = evaluation @ result.x[:cut].reshape(x.shape[1], len(LABELS)) + np.append(result.x[cut:], 0.)
            if np.isfinite(scores).all():
                record["weight_l2_norm"] = float(np.linalg.norm(result.x[:cut]))
                return scores
            raise FloatingPointError("nonfinite held-out logits")
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        record.update(success=False, message=str(exc), evaluations=locals().get("nfev", 0))
    finally:
        record_result({**record, "seconds": perf_counter() - start})
    raise SolverFailure(record)


def fit_branch(data, raw, private, visibility, branch, cfg, record_result):
    labels = np.array([r["gold"] for r in data.rows], dtype=np.int64)
    sessions = np.array([r["session"] for r in data.rows])
    logits = {arm: np.full((len(labels), len(LABELS)), np.nan) for arm in cfg["arms"]}
    coverage = {}
    for session in SESSIONS:
        held = sessions == session
        fit = ~held
        if (not held.any() or set(sessions[fit]) != set(SESSIONS) - {session}
                or set(r["dialogue_id"] for r, use in zip(data.rows, held) if use) &
                   set(r["dialogue_id"] for r, use in zip(data.rows, fit) if use)):
            raise ValueError(f"invalid held-out Session role: {session}")
        blocks, coverage[session] = {}, {}
        for name, x in {**raw, **private[session]}.items():
            if x.shape != (len(labels), cfg["block_dimensions"][name]):
                raise ValueError(f"unexpected block width or row count: {name}")
            visible = visibility[:, BLOCKS.index(name[-1])]
            blocks[name], counts = standardize(x, visible, fit, cfg["scale_floor"])
            coverage[session][name] = {
                **counts, "held_visible": int((held & visible).sum()),
                "held_missing": int((held & ~visible).sum()),
                "held_visible_all_zero": int(((x == 0).all(axis=1) & held & visible).sum()),
            }
        for arm, names in cfg["arms"].items():
            x = blocks[names[0]] if len(names) == 1 else np.concatenate([blocks[name] for name in names], axis=1)
            if not np.isnan(logits[arm][held]).all():
                raise ValueError("duplicate held-out prediction")
            logits[arm][held] = solve(x[fit], labels[fit], x[held], session, arm, branch, cfg, record_result)
    if not all(np.isfinite(x).all() for x in logits.values()):
        raise ValueError("incomplete OOF scores")
    return logits, coverage


def single_thread():
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    return threadpool_limits(limits=1)


def thread_certificate():
    pools = [{k: pool[k] for k in ("user_api", "internal_api", "prefix", "num_threads", "version")}
             for pool in threadpool_info()]
    if not any(p["user_api"] == "blas" for p in pools) or any(p["num_threads"] != 1 for p in pools):
        raise ValueError("cannot enforce single-thread native BLAS/OpenMP")
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError("Torch thread count differs from one")
    return {"torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "native_pools": pools}
