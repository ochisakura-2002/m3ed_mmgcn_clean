"""Read-only R16 inputs and immutable R18 copies of both selected shared models."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import state_digest
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, fsync_directory, inside, ordered_turns, require
from scripts.runtime.multidag_cl_speaker_bridge.model import candidate, meld_model
from scripts.runtime.multidag_cl_speaker_bridge.training import IemoTrial
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

CONFIG = "configs/multidag_cl/paper_validation/frozen_r16.json"
R16 = ROOT / "outputs/20261221/merc_speaker_bridge"
ARCHIVE = R16 / "analysis/batches/speaker_bridge_2026/speaker_bridge_2026.zip"
DEST = ROOT / "outputs/20261222/merc_paper_validation/frozen_r16"
# Pin the parsed JSON, independent of Git's line endings.
_MANIFEST_SHA = "dd887ef6963d2335bd003a5649035ef97f2f3716000b09669123637918d73f45"
_BEST, _DEPLOY, _MELD = "best_model.pt", "deploy_state_dict.pt", "meld_shared_E16.pt"


def _read(path, root, expected=None, limit=128 << 20):
    path = inside(path, root)
    if not path.is_file():
        raise FileNotFoundError(f"ASSET_UNAVAILABLE: required R16 file {path}")
    require(0 < path.stat().st_size <= limit, f"IDENTITY_MISMATCH: invalid size for {path}")
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, f"IDENTITY_MISMATCH: SHA256 differs for {path}")
    return raw


def manifest():
    spec = json.loads(_read(ROOT / CONFIG, ROOT, limit=16384))
    require(paired.digest(spec) == _MANIFEST_SHA, "IDENTITY_MISMATCH: changed R16 freeze manifest")
    return spec


def archived(path=None):
    """Read the byte-pinned archive. IEMOCAP reused arms live in dev_predictions only."""
    path = ARCHIVE if path is None else Path(path).absolute()
    spec = manifest()
    raw = _read(path, path.parent, spec["archive_sha256"], 64 << 20)
    with ZipFile(BytesIO(raw)) as archive:
        pack = {name: json.loads(archive.read(name + ".json"))
                for name in ("receipt", "runs", "dev_predictions", "analysis")}
    receipt = pack["receipt"]
    validate_hold(receipt["hold"])
    require(receipt["head"] == spec["head"] and receipt["seed"] == spec["seed"]
            and receipt["binding_sha256"] == spec["binding_sha256"] and receipt["synthetic"] is False,
            "IDENTITY_MISMATCH: R16 source or run")
    return pack


def _load(raw, *, checkpoint=False):
    # Only the SHA-pinned IEMOCAP Best includes NumPy RNG state. No unrestricted
    # pickle deserialization, including for the externally committed MELD slot.
    if checkpoint:
        from numpy._core import multiarray
        allowed = [multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32)),
                   multiarray.scalar, type(np.dtype(np.float64))]
        with torch.serialization.safe_globals(allowed):
            return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def _iemocap(best_raw, deploy_raw, spec):
    ref = spec["iemocap"]
    selected = ref["best"]["shared"]
    ck = _load(best_raw, checkpoint=True)
    validate_hold(ck)
    require(ck["git_head"] == spec["head"] and ck["experiment"] == ref["identity"]
            and ck["synthetic_only"] is False and ck["epoch_complete"] is True
            and ck["epoch"] == ck["selector"]["best"]["epoch"] == selected["epoch"]
            and paired.digest(ck["history"]) == ref["history_sha256"]
            and ck["best_dev_weighted_f1"] == selected["weighted_f1"]
            and ck["history"][-1]["dev"]["accuracy"] == selected["accuracy"],
            "IDENTITY_MISMATCH: IEMOCAP shared Best")
    model = candidate(spec["seed"], "shared")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    deploy = _load(deploy_raw)
    actual = model.deployment()
    require(_state_identity(actual.state_dict()) == _state_identity(deploy),
            "IDENTITY_MISMATCH: IEMOCAP deployment differs from projected Best")
    actual.load_state_dict(deploy, strict=True)
    return model.eval(), actual.eval()


def _meld(state, spec):
    model = meld_model("shared", seed=spec["seed"])
    require(paired.initial_hash(model) == spec["meld"]["identity"]["initial"],
            "IDENTITY_MISMATCH: MELD initial parameters")
    model.load_state_dict(state, strict=True)
    require(state_digest(model.state_dict()) == state_digest(state)
            and all(torch.isfinite(v).all() for v in state.values()),
            "IDENTITY_MISMATCH: MELD state dtype or nonfinite weights")
    return model.eval()


def _slot(folder, spec):
    """Recheck the recording against the independent R16 history before reading Best."""
    ref = spec["meld"]
    commit = json.loads(_read(folder / "commit.json", R16, limit=8192))
    require(commit["identity"] == ref["identity"] and commit["epoch"] == ref["epochs"]
            and commit["history_sha256"] == ref["history_sha256"]
            and isinstance(commit["checkpoint_sha256"], str),
            "IDENTITY_MISMATCH: MELD commit")
    slot = folder / f"slot{ref['epochs'] % 2}.pt"
    raw = _read(slot, R16, commit["checkpoint_sha256"])
    ck = _load(raw)
    history = ck["history"]
    selected = ref["best"]["shared"]
    require(ck["identity"] == ref["identity"] and len(history) == ref["epochs"]
            and paired.digest(history) == ref["history_sha256"]
            and ck["best_epoch"] == selected["epoch"] == max(history, key=paired.selection)["epoch"]
            and all(history[ck["best_epoch"] - 1]["dev"][k] == selected[k]
                    for k in ("weighted_f1", "correct", "accuracy")),
            "IDENTITY_MISMATCH: MELD slot history or selected epoch")
    state = ck["best_model"]
    _meld(state, spec)
    buf = BytesIO()
    torch.save(state, buf)
    return buf.getvalue(), commit["checkpoint_sha256"]


def _publish(target, raw):
    """A crash can leave a prefix of complete files. An existing file must match."""
    target = inside(target, DEST)
    if target.exists():
        _read(target, DEST, sha256(raw).hexdigest())
        return
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temp, target)
            fsync_directory(target.parent)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def _directory(path):
    path = inside(path, ROOT)
    require(path == DEST, "wrong R18 freeze directory")
    return path


def _receipt(spec, slot_sha, meld_sha):
    return dict(schema="r18_r16_models_v1", manifest_sha256=_MANIFEST_SHA,
                archive_sha256=spec["archive_sha256"], head=spec["head"],
                files={**spec["iemocap"]["checkpoints"], _MELD: meld_sha},
                meld_slot_sha256=slot_sha,
                selected={d: spec[d]["best"]["shared"] for d in ("iemocap", "meld")})


def seal(directory):
    """Copy exact IEMOCAP bytes and extract only MELD Best. Never fit or overwrite."""
    directory = _directory(directory)
    spec = manifest()
    runs = R16 / "runs"
    source = runs / "shared_speaker_bridge_2026/checkpoints"
    files = {name: _read(source / name, R16, checksum)
             for name, checksum in spec["iemocap"]["checkpoints"].items()}
    _iemocap(files[_BEST], files[_DEPLOY], spec)
    files[_MELD], slot_sha = _slot(runs / "meld_shared_speaker_bridge_2026", spec)
    receipt = _receipt(spec, slot_sha, sha256(files[_MELD]).hexdigest())
    files["receipt.json"] = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        _publish(directory / name, raw)
    return receipt


def load_model(directory, dataset, device="cpu", *, deploy=False):
    """Create a fresh strict model from the sealed copies without changing the originals."""
    directory = _directory(directory)
    spec = manifest()
    receipt = json.loads(_read(directory / "receipt.json", directory, limit=16384))
    files = receipt["files"]
    require(isinstance(files[_MELD], str) and receipt == _receipt(spec, receipt["meld_slot_sha256"], files[_MELD]),
            "IDENTITY_MISMATCH: R18 seal receipt")

    def get(name):
        return _read(directory / name, directory, files[name])

    if dataset == "iemocap":
        model, projected = _iemocap(get(_BEST), get(_DEPLOY), spec)
        model = projected if deploy else model
    elif dataset == "meld":
        model = _meld(_load(get(_MELD)), spec)
        if deploy:
            model = model.deployment()
    else:
        raise ValueError("unknown R16 dataset")
    return model.to(device).eval()


def _check_replay(spec, dataset, metrics, rows):
    best = spec[dataset]["best"]["shared"]
    signature = paired.digest(rows)
    require(signature == best["predictions_sha256"]
            and all(metrics[k] == best[k] for k in ("accuracy", "weighted_f1", "macro_f1")),
            f"IDENTITY_MISMATCH: {dataset} R16 shared Best Dev logits or scores")
    return dict(epoch=best["epoch"], metrics=metrics, predictions_sha256=signature)


def verify_replay(directory, iemo_data, iemo_options, meld_data, *, device="cuda:0"):
    """Reproduce both Dev endpoints with the original batching and Train/Dev populations."""
    spec = manifest()
    iemo, meld = spec["iemocap"], spec["meld"]
    require(set(iemo_data) == set(meld_data) == {"train", "dev"} and iemo_options["synthetic"] is False,
            "only certified Train/Dev inputs allowed")
    metadata = iemo_options["data"]
    require(metadata["sha256"] == iemo["sha256"]
            and metadata["row_order_identity_sha256"] == iemo["row_order_identity_sha256"]
            and paired.digest(iemo_options["tape"]) == iemo["tape_sha256"]
            and json_identity(ordered_turns(iemo_data["train"])) ==
            "02759fe3e25baeb57a9c8b35bf9df021b388af11f7a90e013a4fdfece5b50d32"
            and {key: paired.population(v) for key, v in meld_data.items()} == meld["population"],
            "IDENTITY_MISMATCH: R16 Train/Dev data or sampler")
    trial = IemoTrial(iemo_data, "shared", data=metadata, head=spec["head"], synthetic=False,
                      binding=spec["binding_sha256"], tape=iemo_options["tape"])
    require(trial.device == torch.device(device) and trial.experiment == iemo["identity"]
            and {k: v["sha256"] for k, v in trial.pairing["population"].items()} == iemo["population"],
            "IDENTITY_MISMATCH: IEMOCAP architecture, population or device")
    trial.model.load_state_dict(load_model(directory, "iemocap").state_dict(), strict=True)
    report = trial.endpoint_report()
    first = _check_replay(spec, "iemocap", report["metrics"], report["predictions"])
    model = load_model(directory, "meld", device)
    metrics, rows = paired.evaluate(model, meld_data["dev"], meld["batch_size"], torch.device(device))
    return dict(iemocap=first, meld=_check_replay(spec, "meld", metrics, rows))
