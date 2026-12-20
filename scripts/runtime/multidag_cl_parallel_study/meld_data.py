"""Read-only projection of the pinned MMGCN MELD features onto official train/dev IDs.

The original pickle is monolithic. Decoding its container materializes all
splits, but the projection below only indexes the train/dev allowlist. Neither
test IDs nor test labels are consulted to choose the split.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import pickle

import numpy as np
import torch

try:
    from numpy._core.multiarray import _reconstruct  # NumPy 2
except ImportError:
    from numpy.core.multiarray import _reconstruct  # NumPy 1


MELD_SHA256 = "d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0"
MELD_SIZE = 88_193_675
LABELS = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
# Source Dialogue_ID 60 has no training rows. Development IDs are offset
# by 1039 in the feature bundle. Slot 7 combines BOTH splits.
_SPLITS = {"train": (tuple(i for i in range(1039) if i != 60), 9989),
           "dev": (tuple(range(1039, 1153)), 1109)}
_FEATURES = (("text", 3, 600), ("audio", 4, 300), ("visual", 5, 342))
_ALLOWED = {("numpy.core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
            ("builtins", "set"): set}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        item = _ALLOWED.get((module, name))
        if item is None:
            raise pickle.UnpicklingError("unexpected MELD pickle global")
        return item


def _read_verified(path):
    """Authenticate exactly the bytes to be decoded, before unpickling."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != MELD_SIZE:
        raise ValueError("MELD feature file absent or size mismatch")
    with path.open("rb") as handle:
        raw = handle.read(MELD_SIZE + 1)
    if len(raw) != MELD_SIZE or sha256(raw).hexdigest() != MELD_SHA256:
        raise ValueError("MELD feature SHA-256 mismatch")
    return _Restricted(BytesIO(raw), encoding="latin1").load()


def _dialogue(bundle, did, zeros):
    uid = bundle[0][did]
    n = len(uid)
    # Original Utterance_ID values need not start at zero or be contiguous.
    if (not n or any(type(i) is not int or i < 0 for i in uid)
            or list(uid) != sorted(set(uid)) or len(bundle[6][did]) != n):
        raise ValueError(f"MELD utterance alignment error in dialogue {did}")
    speakers = np.asarray(bundle[1][did])
    if (speakers.shape != (n, 9) or not np.all((speakers == 0) | (speakers == 1))
            or not np.all(speakers.sum(axis=1) == 1)):
        raise ValueError(f"MELD speaker one-hot error in dialogue {did}")
    labels = bundle[2][did]
    if len(labels) != n or any(type(y) is not int or not 0 <= y < len(LABELS) for y in labels):
        raise ValueError(f"MELD label error in dialogue {did}")
    result = {"id": did,
              "speakers": torch.from_numpy(speakers.argmax(axis=1).astype(np.int64)),
              "labels": torch.from_numpy(np.asarray(labels, dtype=np.int64))}
    for name, slot, width in _FEATURES:
        source = bundle[slot][did]
        if (not isinstance(source, np.ndarray) or source.shape != (n, width)
                or source.dtype.kind != "f"):
            raise ValueError(f"MELD {name} shape or dtype error in dialogue {did}")
        values = np.array(source, dtype=np.float32, order="C", copy=True)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite MELD {name} in dialogue {did}")
        zeros[name] += int((~values.any(axis=1)).sum())
        result[name] = torch.from_numpy(values)
    return result


def _project(bundle):
    if not isinstance(bundle, list) or len(bundle) != 10:
        raise ValueError("unexpected MELD bundle layout")
    allowed = set().union(*(ids for ids, _ in _SPLITS.values()))
    if len(allowed) != sum(len(ids) for ids, _ in _SPLITS.values()) or bundle[7] != allowed:
        raise ValueError("MELD train/dev membership mismatch")
    splits, counts, zero_rows = {}, {}, {}
    for name, (ids, expected) in _SPLITS.items():
        zeros = {modality: 0 for modality, _, _ in _FEATURES}
        rows = [_dialogue(bundle, did, zeros) for did in ids]
        total = sum(len(row["labels"]) for row in rows)
        if total != expected:
            raise ValueError(f"MELD {name} utterance count mismatch")
        counts[name] = [len(rows), total]
        splits[name], zero_rows[name] = rows, zeros
    return splits, {"sha256": MELD_SHA256, "counts": counts,
                    "labels": list(LABELS), "zero_rows": zero_rows}


def load_meld(path):
    """Return train/dev dialogues on CPU and JSON-serializable provenance."""
    return _project(_read_verified(path))
