"""Cross-round Dev leaders. The workflow serializes all writes under its owner lock."""
import os
from math import isfinite
from pathlib import Path
import pickle
import sys
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import torch

from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import _committed, digest
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, durable_json, fsync_directory, inside, require,
)
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from .spec import ARMS

# Verified Dev leaders from representation_2026.zip and role_decoder_2026.zip.
# R13 SHA256 bdfb0f70a0776c1a603a9afda66b23d940d5665ebf1e76e577aa14d1b583d264.
# The result archives do not contain weights. Never substitute Last for Best.
_LEADERS = {
    "iemocap": ("R10", "prototype", 8, 0.7157684455486505, 705 / 980),
    "meld": ("R13", "inertia", 18, 0.5704651777145243, 650 / 1109),
}
_DEPLOY_SHA = "c8b02b6af58370964643237cc84bd0f3d158c53a41bd5270d64f2d36cce1434e"
_MELD_ID = dict(mode="inertia", seed=2026,
                binding="d9e1cdb2230dee938258dddf8c6973b29dc615165a3fa0aba06bb14f279fc76b",
                initial="6c37eb6cc9db19a59607ec610bb4f67b3fd51b2f0bbcbd51ac87d00535cbb203")
_HISTORY_SHA = "d717cfc70da8af3a0854d2317008de72c94318d33c174ad832e9e2342b368fa5"
# Parameter and buffer schema of the frozen R13 MELD inertia model.
_MELD_SCHEMA_SHA = "801d73909c060a80b6119a5978f3558cfc57c408dc007392be8014bd09cd7373"


def _folder(base, tiny):
    base = inside(base, ROOT / "tmp" if tiny else ROOT / "outputs")
    require(tiny or base == ROOT / "outputs/20261221/merc_speaker_change", "wrong formal study")
    return inside(base / "best_models", base)


def _row(dataset, source, mode, epoch, wf1, acc):
    require(mode in ARMS and type(epoch) is int and epoch > 0, "invalid champion identity")
    require(all(type(v) in (float, int) and 0 <= v <= 1 for v in (wf1, acc)), "invalid Dev metrics")
    fmt = "checkpoint" if dataset == "iemocap" and source == "R14" else "state_dict"
    return dict(round=source, mode=mode, epoch=epoch, weighted_f1=wf1, accuracy=acc, format=fmt,
                status="ASSET_UNAVAILABLE", weights=None, sha256=None)


def _check_state(source):
    require(isinstance(source, dict) and source and
            all(isinstance(k, str) and torch.is_tensor(v) and v.device.type == "cpu"
                for k, v in source.items()), "expected a nonempty CPU model state_dict")


def _filename(dataset, row, sha):
    return f"{dataset}_{row['round']}_{row['mode']}_E{row['epoch']:02d}_{sha}.pt"


def _save(folder, dataset, row, source, expected=None):
    """Publish complete immutable bytes first. A small receipt survives index loss."""
    if dataset == "meld":
        _check_state(source)
    stream = NamedTemporaryFile(dir=folder, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            if dataset == "meld":
                torch.save(source, stream)
            else:
                with source.open("rb") as src:
                    copyfileobj(src, stream)
            require(stream.tell() > 0, "empty model")
            stream.flush()
            os.fsync(stream.fileno())
        sha = sha256_file(temp)
        require(expected is None or expected == sha, "deployment SHA mismatch")
        name = _filename(dataset, row, sha)
        target = inside(folder / name, folder)
        if target.exists():
            require(sha256_file(target) == sha, "protected file changed")
        else:
            os.link(temp, target)  # Never overwrite an earlier winner.
            fsync_directory(folder)
    finally:
        temp.unlink(missing_ok=True)
    saved = dict(row, sha256=sha, weights=name, status="SAVED")
    receipt = folder / f"{dataset}_{digest(saved)}.json"
    if receipt.exists():
        require(read_json(inside(receipt, folder)) == saved, "protected receipt changed")
    else:
        durable_json(receipt, saved)
    return saved


def _inherit(folder, dataset):
    """Missing or mismatched assets never lower either score to beat."""
    row = _row(dataset, *_LEADERS[dataset])
    base = ROOT / "outputs/20261221"
    try:
        if dataset == "iemocap":
            runs = base / "merc_representation/runs"
            source = inside(runs / "prototype_representation_2026/checkpoints/deploy_state_dict.pt", ROOT)
            require(sha256_file(source) == _DEPLOY_SHA, "R10 deployment SHA mismatch")
        else:
            old = inside(base / "merc_role_decoder/runs/meld_inertia_role_decoder_2026", ROOT)
            commit = read_json(inside(old / "commit.json", old))
            require(commit["epoch"] == 20 and commit["history_sha256"] == _HISTORY_SHA
                    and commit["identity"] == _MELD_ID, "unrecognized R13 MELD receipt")
            # The shared reader verifies the slot SHA before weights_only=True
            # loading on CPU, then checks identity, history digest and selection.
            ck = _committed(old, _MELD_ID)
            epoch = row["epoch"]
            require(ck["best_epoch"] == epoch and digest(ck["history"]) == _HISTORY_SHA,
                    "wrong R13 MELD epoch or history")
            dev = ck["history"][epoch - 1]["dev"]
            require((dev["weighted_f1"], dev["accuracy"]) == (row["weighted_f1"], row["accuracy"]),
                    "R13 MELD score mismatch")
            source = ck["best_model"]
            _check_state(source)
            schema = {k: [str(t.dtype), list(t.shape)] for k, t in source.items()}
            require(digest(schema) == _MELD_SCHEMA_SHA, "R13 MELD model schema mismatch")
    except FileNotFoundError:
        pass
    except ValueError:
        row["status"] = "IDENTITY_MISMATCH"
    except (OSError, KeyError, TypeError, RuntimeError, AttributeError, IndexError,
            OverflowError, EOFError, pickle.UnpicklingError):
        row["status"] = "UNSUPPORTED_SCHEMA"
    else:
        # Publication failures are distinct from optional historical input failures.
        return _save(folder, dataset, row, source, _DEPLOY_SHA if dataset == "iemocap" else None)
    return row


def _better(row, previous):
    if not previous or row["weighted_f1"] != previous["weighted_f1"]:
        return not previous or row["weighted_f1"] > previous["weighted_f1"]
    # Across arms require strict F1 gain. Within one run follow its selector so
    # the archived epoch and the recoverable Best checkpoint always coincide.
    return (row["round"] == previous["round"] == "R14" and row["mode"] == previous["mode"]
            and "selection_loss" in row and "selection_loss" in previous
            and (row["selection_loss"], row["epoch"]) < (previous["selection_loss"], previous["epoch"]))


def _validate(dataset, row, tiny):
    """Check the pinned floor, dataset, identity and canonical weight name together."""
    expected = _row(dataset, row["round"], row["mode"], row["epoch"], row["weighted_f1"], row["accuracy"])
    if row["round"] == "R14":
        require(tiny or row["weighted_f1"] > _LEADERS[dataset][3], "historical leader not beaten")
        if "selection_loss" in row:
            loss = row["selection_loss"]
            require(type(loss) in (float, int) and isfinite(loss) and loss >= 0, "invalid selection loss")
            expected["selection_loss"] = loss
    else:
        require(not tiny and expected == _row(dataset, *_LEADERS[dataset]), "historical leader changed")
    if row["status"] == "SAVED":
        sha = row["sha256"]
        require(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha),
                "invalid model digest")
        if dataset == "iemocap" and row["round"] == "R10":
            require(sha == _DEPLOY_SHA, "R10 deployment SHA mismatch")
        expected.update(weights=_filename(dataset, row, sha), sha256=sha, status="SAVED")
    else:
        require(row["status"] in ("ASSET_UNAVAILABLE", "IDENTITY_MISMATCH", "UNSUPPORTED_SCHEMA"),
                "invalid model status")
        expected["status"] = row["status"]
    require(row == expected, "invalid champion metadata")


def initialize(base, tiny):
    """Rebuild the public index from promotion receipts, independent of training logs."""
    folder = _folder(base, tiny)
    folder.mkdir(parents=True, exist_ok=True)
    board = dict(synthetic=tiny)
    for dataset in _LEADERS:
        best = None
        for path in sorted(folder.glob(dataset + "_*.json")):
            row = read_json(inside(path, folder))
            require(path.name == f"{dataset}_{digest(row)}.json" and row["status"] == "SAVED",
                    "invalid promotion receipt")
            _validate(dataset, row, tiny)
            model = inside(folder / row["weights"], folder)
            # A replay can reserialize a lost copy of the same selected epoch.
            if (_better(row, best)
                    or (all(row.get(k) == best.get(k) for k in ("round", "mode", "epoch", "weighted_f1", "accuracy"))
                        and not (folder / best["weights"]).is_file() and model.is_file())):
                best = row
        if best:
            model = inside(folder / best["weights"], folder)
            if not model.is_file() or sha256_file(model) != best["sha256"]:
                best.update(status="IDENTITY_MISMATCH" if model.exists() else "ASSET_UNAVAILABLE",
                            weights=None, sha256=None)
        if not tiny and (not best or (best["round"] != "R14" and best["status"] == "ASSET_UNAVAILABLE")):
            best = _inherit(folder, dataset)
        board[dataset] = best
    durable_json(inside(folder / "leaderboard.json", folder), board)
    return board


def _update(run, dataset, mode, epoch, dev, source):
    run = inside(run, ROOT)
    prefix = "meld_" if dataset == "meld" else ""
    require(run.parent.name == "runs" and run.name == f"{prefix}{mode}_speaker_change_2026",
            "champion source belongs to a different run")
    tiny = run.is_relative_to(ROOT / "tmp")
    folder = _folder(run.parent.parent, tiny)
    index = inside(folder / "leaderboard.json", folder)
    board = read_json(index)
    require(board["synthetic"] is tiny, "mixed synthetic and formal champions")
    row = _row(dataset, "R14", mode, epoch, dev["weighted_f1"], dev["accuracy"])
    if "loss" in dev:
        require(type(dev["loss"]) in (float, int) and isfinite(dev["loss"]) and dev["loss"] >= 0,
                "invalid selection loss")
        row["selection_loss"] = dev["loss"]
    prev = board[dataset]
    require(tiny or prev is not None, "missing historical leader")
    if prev is not None:
        _validate(dataset, prev, tiny)
    if not _better(row, prev):
        # Replaying the identical, verified epoch can repair a missing copy.
        if prev["status"] != "ASSET_UNAVAILABLE" or prev != row:
            return
    board[dataset] = _save(folder, dataset, row, source)
    durable_json(index, board)
    print(f"[NEW BEST/{dataset}] {mode} epoch {epoch:02d} | Dev ACC {row['accuracy']:.2%} | "
          f"Dev weighted F1 {row['weighted_f1']:.4%} | {board[dataset]['weights']}",
          file=sys.__stdout__, flush=True)


def iemocap_epoch(run, mode, epoch, dev):
    """Call after committing Best and Last. Preserve the complete checkpoint verbatim."""
    path = inside(Path(run) / "checkpoints/best_model.pt", ROOT)
    _update(run, "iemocap", mode, epoch, dev, path)


def meld_epoch(run, mode, epoch, dev, best):
    """Call after committing the slot. Keep only the selected CPU model weights."""
    _update(run, "meld", mode, epoch, dev, best)


def verify_leaders(base, tiny, runs, meld):
    """Before first publication, pair the live index with fresh selected epochs and bytes."""
    folder = _folder(base, tiny)
    board = read_json(inside(folder / "leaderboard.json", folder))
    require(board["synthetic"] is tiny, "mixed champion index")
    for dataset, group in (("iemocap", runs), ("meld", meld)):
        selected = {}
        for mode, result in group.items():
            if dataset == "iemocap":
                epoch = result["best_epoch"]
                history = result["history"]
            else:
                epoch = result["endpoints"]["selected"]["epoch"]
                history = result["epochs"]
            require(type(epoch) is int and 1 <= epoch <= len(history), "invalid selected epoch")
            dev = history[epoch - 1]["dev"]
            # Both selectors use raw WF1, then lowest loss, then earliest epoch.
            winner = max(range(len(history)), key=lambda i: (
                history[i]["dev"]["weighted_f1"], -history[i]["dev"].get("loss", 0)))
            require(winner + 1 == epoch and history[winner].get("epoch", epoch) == epoch,
                    "selected epoch is not a Dev leader")
            _row(dataset, "R14", mode, epoch, dev["weighted_f1"], dev["accuracy"])
            selected[mode] = (epoch, dev["weighted_f1"], dev["accuracy"], dev.get("loss"))
        if not selected:
            continue
        expected = max(v[1] for v in selected.values())
        best = board[dataset]
        require(best is not None, "missing champion")
        _validate(dataset, best, tiny)
        if not tiny and expected <= _LEADERS[dataset][3]:
            require(best["round"] == _LEADERS[dataset][0], "historical leader changed")
            if best["status"] != "SAVED":
                continue
        else:
            scores = (best["epoch"], best["weighted_f1"], best["accuracy"], best.get("selection_loss"))
            require(best["round"] == "R14" and best["weighted_f1"] == expected
                    and scores == selected.get(best["mode"]), "live leader differs from selected results")
        model = inside(folder / best["weights"], folder) if best["weights"] else None
        require(model and model.is_file() and sha256_file(model) == best["sha256"],
                "winning weights unavailable or damaged before collection")
        receipt = inside(folder / f"{dataset}_{digest(best)}.json", folder)
        require(receipt.is_file() and read_json(receipt) == best, "winning promotion receipt unavailable")
