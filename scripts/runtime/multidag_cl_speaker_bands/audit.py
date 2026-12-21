"""Paired Dev-only diagnostic at the already selected checkpoint. No optimizer reads it."""
from math import isclose, isfinite, tanh

import torch

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from .model import meld_model
from .spec import SEED, DECODERS, CHANGES, DUAL


def _records(ids, parts, mask):
    base, terms = (parts[k][mask].cpu().tolist() for k in ("base_logits", "role_terms"))
    keys = [(ids[b], t) for b, t in mask.nonzero().cpu().tolist()]
    return [[d, t, z, r] for (d, t), z, r in zip(keys, base, terms)]


@torch.no_grad()
def iemocap(trial):
    records = []
    trial.model.eval()
    with torch.random.fork_rng(devices=[trial.device] if trial.device.type == "cuda" else []):
        for batch in trial.loader("dev"):
            out = trial.model(**checked_input(batch, trial.device), collect_mechanism=True)
            records.extend(_records(batch["dialogue_ids"], out.interactions, out.mask))
    return records


@torch.no_grad()
def meld(ck, mode, data, plan, tiny):
    device = torch.device("cpu" if tiny else "cuda:0")
    model = meld_model(mode, seed=SEED).to(device).eval()
    model.load_state_dict(ck["best_model"], strict=True)
    records = []
    for chunk, args, _ in paired.batches(data["dev"], plan["batch_size"], device):
        out = model(**args, return_current=True)
        records.extend(_records([row["id"] for row in chunk], out, args["mask"]))
    return records


def summary(dataset, run, mode):
    """Compare corrected and pre-correction logits at identical learned weights."""
    if mode not in DECODERS:
        require("decoder_dev" not in run, "unexpected diagnostic for control")
        return None
    if dataset == "iemocap":
        truth = [(x["dialogue_id"], x["position"], x["speaker"], x["true_label"], x["logits"])
                 for x in run["Best"]["predictions"]]
        classes = 6
    else:
        truth = run["endpoints"]["selected"]["predictions"]
        classes = 7
    records = run["decoder_dev"]
    require(len(truth) == len(records) > 0, "incomplete Dev diagnostic")
    history = {}
    stats = dict(n=len(truth), same=0, other=0, changed=0, fixed=0, broken=0,
                 base_correct=0, final_correct=0)
    for (d, t, speaker, y, final), (key, pos, base, terms) in zip(truth, records):
        past = history.setdefault(d, [])
        require(d == key and t == pos == len(past), "invalid Dev identity or prefix")
        require(len(terms) == 2 and all(len(row) == classes and all(isfinite(x) for x in row)
                                        for row in [base, *terms, final]), "invalid role scores")
        same = speaker in past
        other = False  # The speaker-origin graph still retains other-speaker history.
        require((same or not any(terms[0])) and (other or not any(terms[1])),
                "nonzero evidence for unavailable role")
        require(all(isclose(z + tanh(4 * (i + j)), value, abs_tol=3e-5, rel_tol=3e-5)
                    for z, i, j, value in zip(base, *terms, final)), "final logit reconstruction mismatch")
        raw = base.index(max(base))
        predicted = final.index(max(final))
        stats["base_correct"] += raw == y
        stats["final_correct"] += predicted == y
        stats["changed"] += raw != predicted
        stats["fixed"] += raw != y and predicted == y
        stats["broken"] += raw == y and predicted != y
        stats["same"] += same
        stats["other"] += other
        past.append(speaker)
    return stats


def switches(mode):
    options = {}
    if mode in CHANGES:
        options["without_change"] = {"without_change": True}
    if mode in DUAL:
        options.update(dense={"branch": "dense"}, band={"branch": "band"})
    return options


def _append(results, key, ids, mask, logits):
    z = logits[mask].cpu().tolist()
    results.setdefault(key, []).extend([ids[b], t, row] for (b, t), row in zip(mask.nonzero().cpu().tolist(), z))


@torch.no_grad()
def views_iemocap(trial):
    results = {}
    trial.model.eval()
    with torch.random.fork_rng(devices=[trial.device] if trial.device.type == "cuda" else []):
        for batch in trial.loader("dev"):
            inputs = checked_input(batch, trial.device)
            for key, opts in switches(trial.trajectory).items():
                out = trial.model(**inputs, **opts)
                _append(results, key, batch["dialogue_ids"], out.mask, out.logits_ta)
    return results


@torch.no_grad()
def views_meld(ck, mode, data, plan, tiny):
    device = torch.device("cpu" if tiny else "cuda:0")
    model = meld_model(mode, seed=SEED).to(device).eval()
    model.load_state_dict(ck["best_model"], strict=True)
    results = {}
    for chunk, args, _ in paired.batches(data["dev"], plan["batch_size"], device):
        for key, opts in switches(mode).items():
            out = model(**args, **opts)
            _append(results, key, [x["id"] for x in chunk], args["mask"], out["logits"])
    return results


def views_summary(dataset, run, mode):
    expected = switches(mode)
    if not expected:
        require("views_dev" not in run, "unexpected extra views")
        return None
    if dataset == "iemocap":
        truth = [(x["dialogue_id"], x["position"], x["speaker"], x["true_label"], x["logits"])
                 for x in run["Best"]["predictions"]]
    else:
        truth = run["endpoints"]["selected"]["predictions"]
    views = run["views_dev"]
    require(set(views) == set(expected), "incomplete selected views")
    result = {}
    if mode in DUAL:
        for (_, _, _, _, logits), left, right in zip(truth, views["dense"], views["band"]):
            z = torch.tensor([left[2], right[2]], dtype=torch.float64)
            fused = torch.tensor(logits, dtype=z.dtype)
            require(torch.allclose(z.softmax(-1).mean(0), fused.exp(), atol=3e-5, rtol=3e-5),
                    "deployed probabilities differ from the two equal branches")
    for key, records in views.items():
        require(len(truth) == len(records) > 0, "incomplete paired predictions")
        stats = dict(n=len(truth), fixed=0, broken=0, changed=0, view_correct=0, final_correct=0)
        for (d, t, _, y, final), (doc, pos, z) in zip(truth, records):
            require((doc, pos) == (d, t) and len(z) == len(final) and all(isfinite(v) for v in z),
                    "invalid paired Dev view")
            if key == "without_change" and pos == 0:
                require(all(isclose(u, v, abs_tol=3e-5, rel_tol=3e-5) for u, v in zip(z, final)),
                        "first turn has no previous speaker change")
            view = z.index(max(z))
            chosen = final.index(max(final))
            stats["view_correct"] += view == y
            stats["final_correct"] += chosen == y
            stats["changed"] += view != chosen
            stats["fixed"] += view != y and chosen == y
            stats["broken"] += view == y and chosen != y
        result[key] = stats
    return result
