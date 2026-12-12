import io
import json
import zipfile

import pytest

from scripts.runtime.multidag_cl_v2_ahr.reference import (
    digest, freeze, members, synthetic_reference, TAPE, TRAIN, decode,
)


def package(pairs):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, raw in pairs:
            z.writestr(name, raw)
    return out.getvalue()


def test_freeze_and_raw_boundary():
    status = freeze(synthetic=True)
    assert status["frozen_lf"] == 151 and not status["formal_permission"]
    if not status["raw_pass"]:
        with pytest.raises(ValueError):
            freeze()
    else:
        assert freeze()["raw_pass"]
    assert len(TAPE) == len(TRAIN) == 64 and TAPE != TRAIN


def test_fixture_scope():
    train = {"1": [{"dialogue_ids": ["artificial_train_0"], "valid_targets": 4}]}
    tape = json.dumps({"train": train, "dev": {"1": ["artificial_dev_0"]}}, indent=2).encode()
    sha = digest(json.dumps(train, sort_keys=True).encode())
    base = {"schema": "ahr_fixture_v1", "seed": 100, "synthetic": True, "sampler_sha256": digest(tape)}
    def fixture(**kwargs):
        return package([("metadata.json", json.dumps({**base, **kwargs})), ("sampler_tape.json", tape)])
    z = fixture()
    assert synthetic_reference(z, digest(z), sha)["synthetic_only"]
    for wrong in (sha[:63], digest(tape), TRAIN, TAPE):
        with pytest.raises(ValueError):
            synthetic_reference(z, digest(z), wrong)
    for change in (dict(seed=True), dict(seed=42), dict(synthetic=1), dict(schema="earlier"),
                   dict(sampler_sha256=sha), dict(extra="unregistered")):
        bad = fixture(**change)
        with pytest.raises(ValueError):
            synthetic_reference(bad, digest(bad), sha)
    with pytest.raises(ValueError):
        synthetic_reference(z + b"bad", digest(z), sha)
    with pytest.raises(ValueError):
        decode(b'{"x":true,"x":true}')
    with pytest.raises(ValueError):
        decode(b'{"x":NaN}')


@pytest.mark.parametrize("bad", ["../result.json", "a/../evil", "/etc", "c:/d", "a\\b", "dir/"])
def test_path_rejection(bad):
    z = package([(bad, b"x")])
    with pytest.raises(ValueError):
        members(z, digest(z), {bad})


def test_missing_duplicate_unexpected():
    with pytest.warns(UserWarning):
        raw = package([("a", b"b"), ("a", b"two")])
    with pytest.raises(ValueError):
        members(raw, digest(raw), {"a"})
    z = package([("a", b"b")])
    for expected in (set(), {"b"}, {"a", "b"}):
        with pytest.raises(ValueError):
            members(z, digest(z), expected)
