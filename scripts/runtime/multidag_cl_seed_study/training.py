"""Train/Dev only. Pair training order by seed and always evaluate in R18 order."""
from time import perf_counter

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_paper_validation import engine as old_engine, training as old
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    formal_assets, ordered_turns, require, synthetic_chain, validate_chain,
)
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from scripts.runtime.multidag_cl_v2_bal.runtime import certified_history
from scripts.runtime.multidag_cl_v2_r03.preflight import static_support
from .models import PAIRED, objective
from .spec import DATASETS, PLAN, SEEDS


def initial_stream(data, opts, seed):
    """Return a restorable state for the first update, before any dropout draws."""
    require(type(seed) is int and seed in SEEDS, "unregistered seed")
    iemo = data["iemocap"] if "iemocap" in data else data
    if seed == 2026:
        return old_engine.initial_stream(iemo, opts)
    # Both the original seed-100 and extension runtimes isolate model initialization.
    # Their first update uses the unadvanced seed_everything state.
    device = torch.device("cpu" if opts["synthetic"] else "cuda:0")
    seed_everything(device, seed)
    return old_engine.rng(device)


def plans(data, opts, parent, tiny):
    """Bind each seed to the original training batches and per-update RNG signatures."""
    require(set(data) == set(DATASETS) and opts["synthetic"] is tiny and parent["synthetic"] is tiny
            and parent["seed"] == 2026, "unexpected input scope or anchor seed")
    iemo = data["iemocap"]
    turns = ordered_turns(iemo["train"])
    if not tiny:
        _, (identity, tapes, runs, chains), _ = certified_history(formal_assets(), verify_weights=True)
        require(identity == opts["data"] and set(chains) == set(SEEDS) == set(runs)
                and set(tapes) == set(map(str, SEEDS)), "inconsistent historical data or seed panel")
    result = {}
    for seed in SEEDS:
        key = str(seed)
        # Use the registered sampler. No model forward or optimizer step is needed.
        trial = PairedRuntime(PRODUCT, iemo, seed=seed, experiment={"seed": seed},
                              data_identity=opts["data"], git_head=opts["head"], synthetic=tiny,
                              tape=None if tiny else tapes[key])
        tape = trial.audit_sampler(epochs=parent["epochs"] if "epochs" in parent else parent["iemocap"]["epochs"])
        batches = static_support(turns, tape["train"], formal=not tiny)["batches"]
        if tiny:
            signatures = synthetic_chain(trial, batches)
        else:
            require(tape == tapes[key] and len(batches) == PLAN["iemocap"]["updates"],
                    f"seed {seed} sampler or training budget differs")
            signatures = chains[seed]
            validate_chain(runs[seed]["identity"]["initialization"], signatures, batches)
        validate_chain(trial.initialization, signatures, batches)
        require(rng_digest(trial.device) == signatures[0][0], "initial RNG differs from training chain")
        if seed == 2026:
            require(tape == parent["tape"] and signatures == parent["signatures"], "2026 stream changed")
            tape, signatures = parent["tape"], parent["signatures"]
        result[key] = dict(tape=tape, signatures=signatures)
        del trial
    return result


def _training_batches(ds, data, rec, device, epoch, seed):
    if ds == "iemocap":
        # Substitute the training tape locally. Evaluation always receives the original receipt.
        view = dict(rec, tape=rec["streams"][str(seed)]["tape"])
        yield from old.batches(ds, data, view, device, "train", epoch)
    else:
        rows = data["train"]
        generator = torch.Generator().manual_seed(seed + 10000 + epoch)
        order = torch.randperm(len(rows), generator=generator).tolist()
        ordered = [rows[i] for i in order]
        for chunk, args, labels in mr.batches(ordered, rec["meld"]["batch_size"], device):
            yield [item["id"] for item in chunk], args, labels


def train_epoch(model, optimizer, ds, mode, data, rec, epoch, device, seed):
    require(ds in DATASETS and type(seed) is int and seed in SEEDS and str(seed) in rec["streams"]
            and 1 <= epoch <= rec[ds]["epochs"], "invalid dataset, seed or epoch")
    signatures = rec["streams"][str(seed)]["signatures"]
    mel = ds == "meld"
    if mel:
        seed_everything(device, seed + epoch)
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
    for ids, args, labels in _training_batches(ds, data, rec, device, epoch, seed):
        index = (epoch - 1) * count + len(steps)
        before = rng_digest(device)
        if mode in PAIRED and not mel:
            require(before == signatures[index][0], "IEMOCAP RNG before update differs")
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, mode, args, labels, mel, index)
        require(torch.isfinite(loss), f"{ds}/{mode} nonfinite objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PLAN["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        after = rng_digest(device)
        if mode in PAIRED and not mel:
            require(after == signatures[index][1], "IEMOCAP dropout RNG mismatch")
        steps.append(dict(batch=mr.digest(ids), targets=int(labels.ge(0).sum()), loss=float(loss.detach()),
                          grad_norm=float(norm), rng_in=before, rng_out=after))
    require(len(steps) == count and sum(x["targets"] for x in steps) == rec[ds]["counts"]["train"][1],
            "training coverage mismatch")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    fit, _ = old.evaluate(model, ds, data, rec, device, "train")
    dev, scores = old.evaluate(model, ds, data, rec, device)
    peak = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    return dict(epoch=epoch, lr=lr, steps=steps, seconds=seconds, reserved_bytes=peak,
                fit=fit, dev=dev, predicted=torch.tensor(scores).argmax(1).tolist()), scores
