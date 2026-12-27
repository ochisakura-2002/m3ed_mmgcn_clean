"""One authorized MMGCN decode. Never imported by the MELD training entry point."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
import platform
import shutil
import stat
from time import time

import numpy as np
import torch

from scripts.runtime.multidag_cl_parallel_study import meld_data as legacy, meld_runtime as mr
from scripts.runtime.multidag_cl_parallel_study.spec import MELD_PATH
from scripts.runtime.multidag_cl_paper_validation import freeze
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, fsync_directory, inside, require
from scripts.runtime.multidag_cl_supplement import inputs, replay
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from . import evidence

SPLITS = ("train", "dev")
FILES = ("train.npz", "dev.npz")
TICKET = ".r30_meld_once"
SOURCE = legacy.MELD_SHA256


def _json(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _new(path, raw):
    """Exclusive private file. Never truncate an earlier attempt or follow a link."""
    with path.open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    if os.name == "posix":
        path.chmod(0o400)
    fsync_directory(path.parent)


def _read(path, limit):
    require(not path.is_symlink() and path.resolve() == path and path.is_file(),
            "expected private regular file: " + path.name)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= limit, "unexpected file size: " + path.name)
        data = f.read(limit + 1)
        require(len(data) == st.st_size, "file changed during read")
        return data


def _extract(raw):
    """Only address the fixed training and development dialogue IDs, never enumerate source keys."""
    bundle = legacy._Restricted(BytesIO(raw), encoding="latin1").load()
    blobs = {}
    for split in SPLITS:
        ids, count = legacy._SPLITS[split]
        zero = dict.fromkeys(inputs.WIDTHS, 0)
        rows = [legacy._dialogue(bundle, did, zero) for did in ids]
        lengths = np.asarray([len(row["labels"]) for row in rows], dtype=np.int64)
        require(int(lengths.sum()) == count, "unexpected split length")
        arrays = {k: np.concatenate([row[k].numpy() for row in rows])
                  for k in ("speakers", "labels", *inputs.WIDTHS)}
        out = BytesIO()
        np.savez(out, dialogue_ids=np.asarray(ids, dtype=np.int64), lengths=lengths, **arrays)
        blobs[split + ".npz"] = out.getvalue()
    return blobs


def _once(source, ticket, stage, head):
    size = legacy.MELD_SIZE
    require(shutil.disk_usage(ticket).free >= (256 << 20), "need 256 MiB free before decode")
    raw = _read(source, size)
    require(len(raw) == size and sha256(raw).hexdigest() == SOURCE, "source length or SHA256 mismatch")
    # This durable exclusive marker is never cleared, even after interruption or a failed decode.
    _new(ticket / "DECODE_STARTED", _json(dict(head=head, source_sha256=SOURCE, time=int(time()))))
    try:
        blobs = _extract(raw)
    except Exception as exc:
        # Do not log sample values, pickle opcodes, labels or source object representations.
        raise RuntimeError("one-time projection stopped during extraction: " + type(exc).__name__) from None
    del raw
    manifest = dict(schema="meld_train_dev_v1", source_sha256=SOURCE,
                    sha256={name: sha256(blobs[name]).hexdigest() for name in FILES})
    _new(ticket / "binding.json", _json(manifest))
    for name in FILES:
        _new(stage / name, blobs[name])


def _check(folder, manifest, rec):
    require(folder.is_dir() and folder.resolve() == folder and
            {p.name for p in folder.iterdir()} == {*FILES, "manifest.json"}, "unexpected projection members")
    require(_read(folder / "manifest.json", 16384) == manifest, "manifest binding changed")
    for name in FILES:
        p = folder / name
        require(p.resolve() == p and p.is_file() and not p.is_symlink(), "invalid projection path")
    # Use the exact production NPZ reader, including allow_pickle=False, SHA, zero rows and identity.
    data, status = inputs._meld(folder, rec["meld"])
    require(inputs.population("meld", data, rec) == rec["meld"]["dev_keys"],
            "Dev order, labels, speakers or visual mask changed")
    require(status["manifest_sha256"] == sha256(manifest).hexdigest(), "manifest changed during check")
    return data, status


def _finish(dest, ticket, rec, head, *, readonly=False):
    """May resume publication using the two NPZ files alone. No call to the original reader."""
    started = json.loads(_read(ticket / "DECODE_STARTED", 4096))
    require(started["source_sha256"] == SOURCE and started["head"] == head, "export identity drift")
    manifest = _read(ticket / "binding.json", 16384)
    published = os.path.lexists(dest)
    require(published or not readonly, "missing published projection")
    folder = dest if published else ticket / "pending"
    require(folder.is_dir() and folder.resolve() == folder, "missing or linked export directory")
    if not published and not os.path.lexists(folder / "manifest.json"):
        require(all((folder / f).is_file() for f in FILES), "incomplete extraction, do not decode again")
        _new(folder / "manifest.json", manifest)
    data, status = _check(folder, manifest, rec)
    proof = dict(head=head, schema="r30_projection_receipt_v1", started=started, projection=status,
                 r19_archive_sha256=inputs.ARCHIVE_SHA256, counts=rec["meld"]["counts"],
                 zero_rows=rec["meld"]["zero_rows"], population=rec["meld"]["population"],
                 exported=list(SPLITS), mixed_decodes=1, dev_mask="MATCH", updates=0,
                 test_policy="HOLD", test_loader_built=0, test_labels_inspected=0,
                 test_forward_count=0, test_checkpoint_selection_count=0, test_evaluation_count=0)
    receipt = ticket / "receipt.json"
    if not os.path.lexists(receipt) and not published:
        _new(receipt, _json(proof))
    require(_read(receipt, 16384) == _json(proof), "projection receipt mismatch")
    if not published:
        require(not os.path.lexists(dest), "destination appeared during publication")
        folder.rename(dest)
        fsync_directory(ticket)
        fsync_directory(dest.parent)
    return data, proof


def project(dest, rec, head, *, source=None):
    """With source=None verify only. An exclusive lock serializes export attempts."""
    base = dest.parent
    require(base.resolve() == base and not dest.is_symlink(), "aliased output path")
    ticket = inside(base / TICKET, base)
    if source is None:
        # Published directories are immutable. Verification never opens the lock or repairs a write.
        require(ticket.is_dir() and dest.is_dir(), "no completed export")
        data, proof = _finish(dest, ticket, rec, head, readonly=True)
        return data, proof, 0
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    ticket.mkdir(exist_ok=True, mode=0o700)
    fsync_directory(base.parent)
    fsync_directory(base)
    with batch_lock(ticket / "export.lock"):
        fresh = not os.path.lexists(ticket / "DECODE_STARTED")
        if fresh:
            require(not os.path.lexists(dest) and not os.path.lexists(ticket / "receipt.json")
                    and not os.path.lexists(ticket / "binding.json"), "existing export without marker")
            pending = ticket / "pending"
            pending.mkdir(exist_ok=True, mode=0o700)
            require(pending.resolve() == pending and not any(pending.iterdir()), "unexpected staging files")
            fsync_directory(ticket)
            _once(source, ticket, pending, head)
        data, proof = _finish(dest, ticket, rec, head)
        return data, proof, int(fresh)


def replay_dev(data, rec):
    """Independent process. Use the staged frozen MELD model and verified Dev only."""
    device = torch.device("cuda:0")
    env = rec["environment"]
    inputs.formal_environment(dict(environment=env, math_environment=env["process_diagnostics"]["math_environment"]))
    spec = freeze.manifest()
    require(rec["meld"]["population"] == spec["meld"]["population"], "R16 population mismatch")
    require(mr.digest(json.loads(_read(freeze.DEST / "receipt.json", 16384))) == evidence.FROZEN,
            "frozen R16 receipt mismatch")
    model = freeze.load_model(freeze.DEST, "meld", device)
    metrics, rows = mr.evaluate(model, data["dev"], spec["meld"]["batch_size"], device)
    return freeze._check_replay(spec, "meld", metrics, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["export-once", "verify", "replay-dev"])
    p.add_argument("head")
    args = p.parse_args()
    os.umask(0o077)
    require(os.environ.get("CONDA_DEFAULT_ENV") == "m3ed_mmgcn", "wrong conda environment")
    evidence.guard(args.head)
    torch.set_num_threads(24 if args.action == "replay-dev" else 1)
    rec = inputs._archive(inside(replay.ARCHIVE, ROOT))
    require(rec["meld"]["sha256"] == SOURCE and rec["meld"]["population"] == mr.MELD_META
            and rec["meld"]["labels"] == list(legacy.LABELS)
            and mr.digest(rec["frozen"]) == evidence.FROZEN, "wrong R19 source or frozen identity")
    dest = inside(ROOT / inputs.MELD_PROJECTION, evidence.PARENT.parent)
    env = rec["environment"]
    require(platform.python_version() == env["python"] and np.__version__ == env["packages"]["numpy"],
            "Python or NumPy differs from the original decoder")
    source = evidence.PARENT / MELD_PATH if args.action == "export-once" else None
    data, proof, decoded = project(dest, rec, args.head, source=source)
    digest = proof["projection"]["manifest_sha256"]
    print("R30_PROJECTION_OK", "decoded_this_process=" + str(decoded), "manifest_sha256=" + digest, flush=True)
    if args.action == "replay-dev":
        print("R16_MELD_DEV_OK", json.dumps(replay_dev(data, rec), sort_keys=True), "updates=0")
    else:
        print(json.dumps(proof, sort_keys=True))
        print("PROJECTION_DIR", dest)


if __name__ == "__main__":
    main()
