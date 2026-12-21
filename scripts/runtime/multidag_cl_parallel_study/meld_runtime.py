"""Paired seven-class MELD fits, isolated at each arm and committed by epoch."""
import gc
from hashlib import sha256
import json
import math
import os

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_role_history.runtime import epoch_line
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import seed_everything
from .meld_data import LABELS, MELD_SHA256, MELD_SIZE, load_meld
from .meld_model import MeldModel, probe
from .spec import BATCH_SIZE, MELD_EPOCHS, MELD_META, MELD_MODES, MELD_PATH, PLAN, SEED


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def synthetic():
    g = torch.Generator().manual_seed(71)
    splits = {}
    for split, start, count in (("train", 0, 5), ("dev", 100, 3)):
        rows = []
        for i in range(count):
            n = i + 4
            rows.append(dict(id=start + i, text=torch.randn(n, 600, generator=g),
                             audio=torch.randn(n, 300, generator=g), visual=torch.randn(n, 342, generator=g),
                             speakers=torch.tensor([0, 0, 1, 2, 2, 0, 3, 4][:n]),
                             labels=torch.randint(7, (n,), generator=g)))
        splits[split] = rows
    return splits, {"labels": list(LABELS), "counts": {
        k: [len(v), sum(len(r["labels"]) for r in v)] for k, v in splits.items()}}


def population(rows):
    return digest([[row["id"], j, a, y] for row in rows for j, (a, y) in
                   enumerate(zip(row["speakers"].tolist(), row["labels"].tolist()))])


def data_for(root, tiny):
    if tiny:
        data, info = synthetic()
    else:
        path = root / MELD_PATH
        if path.resolve() != path or not path.is_file():
            return None, {"status": "SKIPPED_NO_REGULAR_FILE"}
        if path.stat().st_size != MELD_SIZE or sha256_file(path) != MELD_SHA256:
            return None, {"status": "SKIPPED_DIGEST_MISMATCH", "bytes": path.stat().st_size}
        data, info = load_meld(path)
    meta = {k: population(v) for k, v in data.items()}
    require(tiny or meta == MELD_META, "MELD populations changed")
    return data, dict(info, status="READY", population=meta, modes=list(MELD_MODES),
                      batch_size=3 if tiny else BATCH_SIZE, epochs=2 if tiny else MELD_EPOCHS)


def batches(rows, batch_size, device, epoch=None):
    order = list(range(len(rows)))
    if epoch is not None:
        generator = torch.Generator().manual_seed(SEED + 10000 + epoch)
        order = torch.randperm(len(rows), generator=generator).tolist()
    for i in range(0, len(order), batch_size):
        chunk = [rows[j] for j in order[i:i + batch_size]]
        args = {k: pad_sequence([d[k] for d in chunk], batch_first=True,
                                padding_value=-1 if k in ("speakers", "labels") else 0).to(device)
                for k in ("text", "audio", "visual", "speakers", "labels")}
        labels = args.pop("labels")
        args["mask"] = labels.ge(0)
        yield chunk, args, labels


def objective(output, labels, args):
    valid = args["mask"]
    av = valid & (args["audio"].ne(0).any(-1) | args["visual"].ne(0).any(-1))
    main = F.cross_entropy(output["logits"][valid], labels[valid])
    text = F.cross_entropy(output["text_logits"][valid], labels[valid])
    extra = (F.cross_entropy(output["av_logits"][av], labels[av]) if av.any()
             else 0 * output["av_logits"].sum())
    return main + PLAN["meld"]["auxiliary_weight"] * (text + extra)


def qualify(device):
    report = probe(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
        for mode in MELD_MODES:
            model = MeldModel(mode).to(device).train()
            n = BATCH_SIZE if device.type == "cuda" else 2
            ids = torch.arange(24, device=device).expand(n, -1) % 9
            args = dict(speakers=ids, mask=ids.ge(0), **{key: torch.randn(n, 24, dim, device=device)
                        for key, dim in (("text", 600), ("audio", 300), ("visual", 342))})
            loss = objective(model(**args), ids % 7, args)
            loss.backward()
            require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()), "MELD synthetic backward failed")
            del model, loss
    if device.type == "cuda":
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        require(report["peak_reserved_bytes"] <= torch.cuda.get_device_properties(device).total_memory * .8,
                "MELD memory budget exceeded")
    return report


def score(rows):
    matrix = [[0] * 7 for _ in range(7)]
    nll = 0.
    for d, j, speaker, label, logits in rows:
        require(all(type(i) is int for i in (d, j, speaker, label)) and 0 <= label < 7 and 0 <= speaker < 9
                and len(logits) == 7 and all(math.isfinite(x) for x in logits), "invalid MELD prediction")
        peak = max(logits)
        pred = logits.index(peak)
        nll += peak - logits[label] + math.log(math.fsum(math.exp(v - peak) for v in logits))
        matrix[label][pred] += 1
    counts = list(map(sum, matrix))
    correct = sum(matrix[i][i] for i in range(7))
    f1 = [2 * matrix[c][c] / max(1, counts[c] + sum(r[c] for r in matrix)) for c in range(7)]
    return dict(accuracy=correct / len(rows), correct=correct, loss=nll / len(rows), confusion_matrix=matrix,
                macro_f1=sum(f1) / 7, weighted_f1=sum(x * n for x, n in zip(f1, counts)) / len(rows))


@torch.no_grad()
def evaluate(model, data, batch_size, device):
    model.eval()
    rows = []
    for chunk, args, _ in batches(data, batch_size, device):
        logits = model(**args)["logits"].cpu().tolist()
        for item, scores in zip(chunk, logits):
            rows.extend([item["id"], j, sp, y, scores[j]] for j, (sp, y) in enumerate(
                zip(item["speakers"].tolist(), item["labels"].tolist())))
    return score(rows), rows


def selection(row):
    return row["dev"]["weighted_f1"], -row["dev"]["loss"], -row["epoch"]


def initial_hash(model):
    h = sha256()
    for k, p in model.named_parameters():
        h.update(k.encode())
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _save(path, value):
    temp = inside(path.with_suffix(".part"), path.parent)
    with temp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    return sha256_file(path)


def _committed(folder, identity):
    state_file = inside(folder / "commit.json", folder)
    if not state_file.exists():
        return None
    state = read_json(state_file)
    require(state["identity"] == identity, "MELD arm, source or dataset mismatch")
    path = inside(folder / ("slot%d.pt" % (state["epoch"] % 2)), folder)
    require(sha256_file(path) == state["checkpoint_sha256"], "MELD checkpoint changed")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require(ck["identity"] == identity and len(ck["history"]) == state["epoch"]
            and digest(ck["history"]) == state["history_sha256"]
            and ck["best_epoch"] == max(ck["history"], key=selection)["epoch"], "invalid MELD checkpoint")
    return ck


def fit(mode, data, receipt, folder, *, pause_at=None):
    """One arm per directory. After interruption replay only an uncommitted epoch."""
    require(mode in MELD_MODES, "unknown MELD graph")
    return fit_arm(mode, data, receipt, folder, model_type=MeldModel, loss_fn=objective, pause_at=pause_at)


def fit_arm(mode, data, receipt, folder, *, model_type, loss_fn, pause_at=None, training_step=None, on_commit=None,
            expected_initial=None, on_step=None, optimizer_step=None, record_dev=None, clip_fn=None):
    """Common paired optimizer, checkpoint and evaluation path."""
    plan = receipt["meld"]
    epochs, bs = plan["epochs"], plan["batch_size"]
    tiny = receipt["synthetic"]
    require(pause_at is None or tiny, "only synthetic runs can pause intentionally")
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if tiny else "cuda:0")
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    seed_everything(device, SEED)
    model = model_type(mode, seed=SEED).to(device)
    identity = dict(mode=mode, seed=SEED, binding=receipt["binding_sha256"], initial=initial_hash(model))
    initial = plan.get("initial") if expected_initial is None else expected_initial
    require(initial is None or initial == identity["initial"],
            "MELD initialization differs from preflight")
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["meld"]["lr"], weight_decay=0, eps=1e-6,
                                  foreach=False)
    history, best, selected = [], None, None
    ck = _committed(folder, identity)
    if ck:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best, selected = ck["history"], ck["best_model"], ck["best_epoch"]
        if on_commit is not None:
            on_commit(folder, mode, selected, history[selected - 1]["dev"], best)
        del ck
    result_file = inside(folder / "result.json", folder)
    require(len(history) <= epochs and (not result_file.exists() or len(history) == epochs),
            "MELD result without a matching committed checkpoint")
    for epoch in range(len(history) + 1, epochs + 1):
        check_bound_sources(receipt)
        seed_everything(device, SEED + epoch)
        model.train()
        steps = []
        for chunk, args, labels in batches(data["train"], bs, device, epoch):
            optimizer.zero_grad(set_to_none=True)
            detail = {}
            if training_step is None:
                loss = loss_fn(model(**args), labels, args)
            else:
                index = (epoch - 1) * math.ceil(len(data["train"]) / bs) + len(steps)
                loss, detail = training_step(model, args, labels, mode, index)
            require(torch.isfinite(loss), "nonfinite MELD loss")
            loss.backward()
            if clip_fn is None:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PLAN["meld"]["gradient_clip"],
                                                      error_if_nonfinite=True)
            else:
                norm = clip_fn(model, mode, detail)
            if optimizer_step is None:
                optimizer.step()
            else:
                per_epoch = math.ceil(len(data["train"]) / bs)
                optimizer_step(optimizer, mode, (epoch - 1) * per_epoch + len(steps), per_epoch, detail)
            if on_step is not None:
                per_epoch = math.ceil(len(data["train"]) / bs)
                on_step(model, (epoch - 1) * per_epoch + len(steps), per_epoch)
            steps.append({"ids": [d["id"] for d in chunk], "loss": loss.item(), "gradient_norm": norm.item(), **detail})
        fit_score, _ = evaluate(model, data["train"], bs, device)
        dev, dev_rows = evaluate(model, data["dev"], bs, device)
        row = dict(epoch=epoch, fit=fit_score, dev=dev, steps=steps)
        if record_dev is not None:
            record_dev(row, mode, dev_rows, tiny)
        del dev_rows
        history.append(row)
        if selected is None or selection(row) > selection(history[selected - 1]):
            selected = epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        check_bound_sources(receipt)
        slot = inside(folder / ("slot%d.pt" % (epoch % 2)), folder)
        sha = _save(slot, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                               best_epoch=selected, best_model=best, history=history))
        durable_json(inside(folder / "commit.json", folder), dict(identity=identity, epoch=epoch,
                     history_sha256=digest(history), checkpoint_sha256=sha))
        if on_commit is not None:
            on_commit(folder, mode, selected, history[selected - 1]["dev"], best)
        line = epoch_line("MELD/" + mode, row, epochs)
        print(line, flush=True)
        with inside(folder / "epochs.log", folder).open("a", encoding="utf-8") as log:
            print(line, file=log, flush=True)
        if pause_at == epoch:
            return None
    ck = _committed(folder, identity)
    reports = {}
    for name, key, epoch in (("selected", "best_model", selected), ("last", "model", epochs)):
        model.load_state_dict(ck[key])
        metrics, rows = evaluate(model, data["dev"], bs, device)
        require(metrics == history[epoch - 1]["dev"], "reloaded MELD validation mismatch")
        reports[name] = dict(epoch=epoch, metrics=metrics, predictions=rows)
    result = dict(identity=identity, epochs=history, endpoints=reports,
                  parameters=sum(p.numel() for p in model.parameters()),
                  deployed=model.deployment_parameter_count(), updates=sum(len(r["steps"]) for r in history))
    if result_file.exists():
        require(read_json(result_file) == result, "MELD committed output differs")
    else:
        durable_json(result_file, result)
    return result
