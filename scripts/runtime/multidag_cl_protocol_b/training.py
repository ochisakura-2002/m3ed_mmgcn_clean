"""V1 fixed-update training, sealed checkpoints and isolated read-only evaluation."""

from collections import Counter
from contextlib import contextmanager
import random
from time import perf_counter

import numpy as np
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.deep_integrated_003.model import PRODUCT, SEEDS, DeepIntegrated003
from models.multidag_cl.paper_reimplementation.config import CurriculumPartitionProfile, CurriculumScheduleProfile
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS, TRAINING
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.budget import identity_collate
from scripts.runtime.multidag_cl_group_isolated.protocol import FoldView, read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import save_checkpoint_atomic
from scripts.runtime.multidag_cl_paper_reimplementation.curriculum import CurriculumRuntime
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy, seed_everything
from scripts.workflows.benchmarks.run_merc_design005_cie import P_DIGESTS

from .diagnostics import intervention_logits
from .protocol import SCHEMA, seal, unseal

SEED, BATCH = TRAINING["seed"], TRAINING["batch_size"]


def tape(data, sessions, updates):
    items = FoldView((data.items[k] for k in data.ids(sessions)), "train")
    curriculum = CurriculumRuntime.from_training_dataset(
        items, split="train", bucket_count=7, enabled=False,
        partition_profile=CurriculumPartitionProfile.BALANCED_STABLE_CONTIGUOUS,
        schedule_profile=CurriculumScheduleProfile.OFFICIAL_ONE_BUCKET_PER_EPOCH)
    steps = (len(items) + BATCH - 1) // BATCH
    records = []
    for epoch in range(1, (updates - 1) // steps + 2):
        loader = curriculum.build_loader(items, global_epoch=epoch, batch_size=BATCH,
                                         seed=SEED, collate_fn=identity_collate)
        seen = []
        for i, batch in enumerate(loader, 1):
            order = list(zip(batch["dialogue_ids"], batch["utterance_ids"]))
            ids = batch["dialogue_ids"]
            for did, turns in order:
                if did not in data.items or turns != data.items[did]["utterance_ids"]:
                    raise ValueError("sampler changed canonical dialogue membership or order")
            records.append({"epoch": epoch, "batch_in_epoch": i, "dialogue_ids": ids,
                            "batch_size": len(ids), "valid_targets": sum(len(uids) for _, uids in order),
                            "batch_sha256": json_identity(order)})
            seen.extend(ids)
        if Counter(seen) != Counter(data.ids(sessions)):
            raise ValueError("sampler missed or repeated fit dialogues within epoch")
    return {"steps_per_epoch": steps, "order": records[:updates],
            "role": data.manifest(sessions), "curriculum_membership_sha256": curriculum.manifest.membership_sha256}


def exposure(data, schedule):
    counts = Counter(did for record in schedule["order"] for did in record["dialogue_ids"])
    last = schedule["order"][-1]
    epochs, partial = divmod(len(schedule["order"]), schedule["steps_per_epoch"])
    by_session = Counter()
    per_turn = {}
    for did in schedule["role"]["dialogue_ids"]:
        by_session[did[:5]] += counts[did] * len(data.by_dialogue[did])
        per_turn.update({row["utterance_id"]: counts[did] for row in data.by_dialogue[did]})
    return {"complete_epochs": epochs, "partial_epoch": last["epoch"] if partial else None,
            "partial_epoch_completed_batches": partial,
            "batch_size_counts": dict(Counter(str(row["batch_size"]) for row in schedule["order"])),
            "session_targets": dict(by_session), "utterance_exposures": per_turn}


def initialize(device):
    seed_everything(device, SEED)
    rng = training_rng_identity(device)
    model = DeepIntegrated003(PRODUCT).to(device)
    tensors = {name: p.detach().cpu() for name, p in model.named_parameters()}
    digests = {"all_sha256": state_digest(tensors),
               "graph_sha256": state_digest({k: v for k, v in tensors.items() if k.startswith("graph_core.")}),
               "shared_sha256": state_digest({k: v for k, v in tensors.items() if not k.startswith("graph_core.")})}
    counts = [sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.deployment().parameters())]
    if (tuple(counts) != PARAMETERS[PRODUCT] or training_rng_identity(device) != rng
            or device.type == "cuda" and digests != P_DIGESTS):
        raise ValueError("V1 seed100 initialization, RNG preservation or parameter count differs")
    return model, {**digests, "seeds": SEEDS, "first_update_rng": rng, "parameters": counts}


def rng_snapshot(device):
    name, words, position, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, words.tolist(), position, has_gauss, cached),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}


def restore_rng(state, device):
    name, words, position, has_gauss, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((name, np.asarray(words, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def evaluation_mode(model, device):
    modes = [(module, module.training) for module in model.modules()]
    rng = rng_snapshot(device)
    identity = training_rng_identity(device)
    try:
        model.eval()
        with torch.no_grad():
            yield
        if identity != training_rng_identity(device):
            raise ValueError("validation advanced the training RNG")
    finally:
        restore_rng(rng, device)
        for module, mode in modes:
            module.training = mode


def update(model, optimizer, batch, device):
    started = perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    labels = batch["labels"].to(device)
    rng = json_identity(training_rng_identity(device))
    with observe_dropout(model.classifier[4]) as calls:
        output = model(**checked_input(batch, device))
    if calls != [{"shape": [*output.mask.shape, 300], "training": True}]:
        raise ValueError("V1 classifier dropout differs from the frozen contract")
    ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
    losses, counts = objectives(output, labels, ce)
    if set(counts) != {"hard_ce", "text_ce", "extra_ce"} or len(set(counts.values())) != 1:
        raise ValueError("L0 denominators must all equal the valid TAV population")
    losses["objective"].backward()
    clip = TRAINING["gradient_clip"]
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite V1 parameters after optimizer update")
    return {**{k: float(v.detach()) for k, v in losses.items()}, "denominators": counts,
            "gradient_norm": norm, "clipped": norm > clip, "dropout": calls,
            "rng_before_sha256": rng, "rng_after_sha256": json_identity(training_rng_identity(device)),
            "update_seconds": perf_counter() - started}


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=TRAINING["learning_rate"], betas=tuple(TRAINING["betas"]),
                             eps=TRAINING["eps"], weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])


def completed(path, identity):
    record = read_json(path / "complete.json")
    unseal(record)
    if (record["identity"] != identity or len(record["trajectory"]) != identity["updates"]
            or set(record["checkpoints"]) != set(map(str, identity["save_steps"]))):
        raise ValueError("completed trajectory does not match approved job identity")
    for step, digest in record["checkpoints"].items():
        if sha256_file(path / f"u{step}.pt") != digest:
            raise ValueError("completed checkpoint SHA256 mismatch")
    return record


def fit(path, data, schedule, save_steps, context, device, *, stop_after=None):
    """Commit each update atomically. Only grid/endpoint states are selection artifacts."""
    path.mkdir(parents=True, exist_ok=True)
    order = schedule["order"]
    if not save_steps or save_steps[-1] != len(order) or len(order) > 150:
        raise ValueError("invalid frozen trajectory budget")
    model, init = initialize(device)
    optimizer = optimizer_for(model)
    identity = {"schema": SCHEMA, "context": context, "initialization": init, "save_steps": list(save_steps),
                "tape_sha256": json_identity(schedule), "updates": len(order)}
    finished = path / "complete.json"
    if finished.exists():
        return completed(path, identity)

    journal = path / "recovery.pt"
    history, checkpoints = [], {}
    if journal.exists():
        saved = torch.load(journal, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("recovery checkpoint belongs to a different trajectory")
        history, checkpoints = saved["history"], saved["checkpoints"]
        if ([row["step"] for row in history] != list(range(1, len(history) + 1))
                or not history or len(history) > len(order)):
            raise ValueError("recovery update sequence is invalid")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], device)
        if json_identity(training_rng_identity(device)) != history[-1]["rng_after_sha256"]:
            raise ValueError("recovery RNG does not match committed update")
        for step, digest in checkpoints.items():
            if sha256_file(path / f"u{step}.pt") != digest:
                raise ValueError("recovery grid checkpoint SHA256 mismatch")
    if stop_after is not None and (not data.synthetic or stop_after <= len(history) or stop_after >= len(order)):
        raise ValueError("synthetic interruption must be after a new update and before completion")
    for step in range(len(history), len(order) + 1):
        if step in save_steps and str(step) not in checkpoints:
            target = path / f"u{step}.pt"
            payload = {"identity": identity, "step": step, "model": cpu_snapshot(model.state_dict())}
            # An interruption after publication can leave this grid file ahead of the journal metadata.
            if target.exists():
                previous = torch.load(target, map_location="cpu", weights_only=True)
                if (previous["identity"] != identity or previous["step"] != step
                        or any(not torch.equal(value, previous["model"][name]) for name, value in
                               payload["model"].items() if isinstance(value, torch.Tensor))
                        or previous["model"]["_extra_state"] != payload["model"]["_extra_state"]):
                    raise ValueError("existing grid checkpoint conflicts with recovery state")
            else:
                save_checkpoint_atomic(target, payload)
            checkpoints[str(step)] = sha256_file(target)
        if step == len(order):
            break
        record = order[step]
        batch = collate([data.items[did] for did in record["dialogue_ids"]])
        metrics = update(model, optimizer, batch, device)
        if metrics["denominators"]["hard_ce"] != record["valid_targets"]:
            raise ValueError("actual update exposure differs from sealed tape")
        history.append({"step": step + 1, **record, **metrics})
        save_checkpoint_atomic(journal, {"identity": identity, "model": cpu_snapshot(model.state_dict()),
                                        "optimizer": cpu_snapshot(optimizer.state_dict()), "rng": rng_snapshot(device),
                                        "checkpoints": checkpoints, "history": history})
        write_json_atomic(path / "progress.json", {"committed_updates": step + 1, "target": len(order),
                                                    "epoch": record["epoch"], "batch": record["batch_in_epoch"]})
        if step + 1 == stop_after:
            return None

    record = seal({"identity": identity, "checkpoints": checkpoints, "trajectory": history,
                   "exposure": exposure(data, schedule), "training_seconds": sum(r["update_seconds"] for r in history)})
    write_json_atomic(finished, record)
    return completed(path, identity)


def checkpoint_model(directory, record, step, device):
    unseal(record)
    path = directory / f"u{step}.pt"
    if sha256_file(path) != record["checkpoints"][str(step)]:
        raise ValueError("evaluation checkpoint SHA256 mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != record["identity"] or saved["step"] != step:
        raise ValueError("evaluation checkpoint carries the wrong trajectory/step")
    model = DeepIntegrated003(PRODUCT).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def predict(model, data, sessions, device, *, diagnose=False):
    ids = data.ids(sessions)
    result = {}
    tensors = {k: v._version for k, v in model.state_dict(keep_vars=True).items() if isinstance(v, torch.Tensor)}
    with evaluation_mode(model, device):
        for start in range(0, len(ids), BATCH):
            batch_ids = ids[start:start + BATCH]
            batch = collate([{**data.items[did], "split": "dev"} for did in batch_ids])
            inputs = checked_input(batch, device)
            views = intervention_logits(model, inputs) if diagnose else {"FULL": model(**inputs).logits_ta}
            for name, logits in views.items():
                if not torch.isfinite(logits).all():
                    raise ValueError("evaluation produced nonfinite logits")
                rows = result.setdefault(name, [])
                for i, did in enumerate(batch_ids):
                    rows.extend({**row, "logits": values} for row, values in
                                zip(data.by_dialogue[did], logits[i, :len(data.by_dialogue[did])].cpu().tolist()))
    if tensors != {k: v._version for k, v in model.state_dict(keep_vars=True).items() if isinstance(v, torch.Tensor)}:
        raise ValueError("evaluation mutated frozen model tensors")
    return result
