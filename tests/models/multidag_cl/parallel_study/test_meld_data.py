"""Projection, provenance checks and rejected malformed records without a feature download."""
from io import BytesIO
import json
import pickle
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from scripts.runtime.multidag_cl_parallel_study import meld_data as md


class Guarded(dict):
    """Fail if any non-allowlisted key is accessed or the mapping is enumerated."""
    def __getitem__(self, key):
        if key not in {0, 1039}:
            raise AssertionError("access outside train/dev")
        return super().__getitem__(key)

    def __iter__(self):
        raise AssertionError("bulk access")

    keys = values = items = __iter__


@pytest.fixture
def two_dialogues(monkeypatch):
    monkeypatch.setattr(md, "_SPLITS", {"train": ((0,), 3), "dev": ((1039,), 2)})
    b = [Guarded() for _ in range(7)] + [{0, 1039}, object(), object()]
    for did, uids in [(0, [0, 1, 5]), (1039, [1, 2])]:
        b[0][did] = uids
        b[1][did] = np.eye(9, dtype=int)[[2, 8, 2][:len(uids)]].tolist()
        b[2][did] = [6, 0, 1][:len(uids)]
        for slot, width in [(3, 600), (4, 300), (5, 342)]:
            b[slot][did] = np.full((len(uids), width), slot, dtype=np.float64)
        b[6][did] = ["sentence"] * len(uids)
    b[5][0][0] = 0
    return b


def test_pinned_membership_and_class_order():
    assert md.MELD_SIZE == 88_193_675
    assert md.MELD_SHA256 == "d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0"
    assert md.LABELS == tuple("neutral surprise fear sadness joy disgust anger".split())
    assert md._SPLITS["train"] == (tuple(sorted(set(range(1039)) - {60})), 9989)
    assert md._SPLITS["dev"] == (tuple(range(1039, 1153)), 1109)


def test_size_and_digest_are_checked_before_decode(monkeypatch):
    backing = Mock()
    backing.is_file.return_value = True
    backing.stat.return_value.st_size = 4
    monkeypatch.setattr(md, "Path", lambda _: backing)
    decoder = Mock()
    monkeypatch.setattr(md, "_Restricted", decoder)
    with pytest.raises(ValueError, match="size"):
        md.load_meld("ignored")
    backing.open.assert_not_called()
    monkeypatch.setattr(md, "MELD_SIZE", 4)
    backing.open.return_value = BytesIO(b"abcd")
    with pytest.raises(ValueError, match="SHA-256"):
        md.load_meld("ignored")
    decoder.assert_not_called()


def test_only_legacy_numpy_and_set_globals_are_accepted():
    assert set(md._ALLOWED) == {("builtins", "set"), ("numpy", "ndarray"),
                               ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct")}
    assert md._Restricted(BytesIO(pickle.dumps({1, 2}, protocol=3))).load() == {1, 2}
    with pytest.raises(pickle.UnpicklingError):
        md._Restricted(BytesIO(pickle.dumps(complex(1, 2), protocol=3))).load()


def test_projection_does_not_scan_the_other_split(monkeypatch, two_dialogues):
    monkeypatch.setattr(md, "_read_verified", lambda _: two_dialogues)
    splits, info = md.load_meld("fixture")
    assert list(splits) == ["train", "dev"]
    assert json.loads(json.dumps(info))["counts"] == {"train": [1, 3], "dev": [1, 2]}
    assert info["zero_rows"]["train"] == {"text": 0, "audio": 0, "visual": 1}
    assert info["zero_rows"]["dev"]["visual"] == 0
    for name, did, n in (("train", 0, 3), ("dev", 1039, 2)):
        row, = splits[name]
        assert set(row) == {"id", "text", "audio", "visual", "speakers", "labels"}
        assert row["id"] == did
        for key, width in (("text", 600), ("audio", 300), ("visual", 342)):
            assert row[key].dtype == torch.float32 and row[key].shape == (n, width)
            assert row[key].device.type == "cpu"
        assert row["speakers"].dtype == row["labels"].dtype == torch.long
        assert row["speakers"].tolist() == [2, 8, 2][:n]
        assert row["labels"].tolist() == [6, 0, 1][:n]
    splits["train"][0]["visual"][0, 0] = 1
    assert two_dialogues[5][0][0, 0] == 0


@pytest.mark.parametrize("index,value", [
    (0, [0, 1, 1]), (0, [2, 0, 3]), (1, [[1] * 9] * 3),
    (1, [[0] * 9] * 3), (1, [[.5, .5] + [0] * 7] * 3),
    (2, [0, 1, 7]), (2, [0, -1, 6]), (2, [0, 1]),
    (3, np.zeros((3, 599))), (4, np.full((3, 300), np.nan)),
    (5, np.zeros((2, 342))), (6, ["short"])])
def test_reject_bad_row(two_dialogues, index, value):
    two_dialogues[index][0] = value
    with pytest.raises(ValueError):
        md._project(two_dialogues)


def test_membership_checked_before_indexing(two_dialogues):
    two_dialogues[7].add(60)
    with pytest.raises(ValueError, match="membership"):
        md._project(two_dialogues)
