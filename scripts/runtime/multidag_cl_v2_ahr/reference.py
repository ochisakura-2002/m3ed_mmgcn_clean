"""Immutable sources and small, explicitly synthetic archive envelopes only."""
import hashlib
import io
import json
import re
import zipfile
from pathlib import PurePosixPath

from .spec import ROOT, CONFIG

MANIFEST = "docs/research/merc_chain04/SOURCE_MANIFEST.json"
EXPECTED_RAW = "f9a9f1ce0eb93ebd14346b61a47063ae0c006745df9ad127ba1737469ae52352"
TAPE = "8cd1d1101fcacdca1e612db9245f340d0ec18f14b2211de8c4e47eb5e33ff44a"
TRAIN = "e29b675f748c0f52baf8fcae9b3d3e2a81f3d1cc7e38eed36093c5991d2bc4fb"
SOURCES = [CONFIG, "scripts/workflows/benchmarks/run_merc_v2_ahr.py",
           "scripts/analysis/models/multidag_cl/v2_ahr_analysis.py",
           *["models/experimental/v2_ahr/" + k + ".py" for k in ("model", "online")],
           *["scripts/runtime/multidag_cl_v2_ahr/" + k + ".py"
             for k in ("spec", "runtime", "reference", "qualification")]]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def exact(actual, expected):
    if not re.fullmatch("[0-9a-f]{64}", expected) or actual != expected:
        raise ValueError("invalid or mismatched SHA256")


def freeze(*, synthetic=False):
    raw = (ROOT / MANIFEST).read_bytes()
    # LF recovery permits diagnostic enumeration only. RAW is an independent gate.
    exact(digest(raw.replace(b"\r\n", b"\n")), EXPECTED_RAW)
    if synthetic is not True:
        exact(digest(raw), EXPECTED_RAW)
    manifest = json.loads(raw)
    if len(manifest["files"]) != 151:
        raise ValueError("wrong source population")
    for path, row in manifest["files"].items():
        value = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        exact(digest(value), row["sha256_lf"])
    return {"frozen_lf": 151, "manifest_raw": digest(raw), "raw_pass": digest(raw) == EXPECTED_RAW,
            "crlf": raw.count(b"\r\n"), "registered_raw": EXPECTED_RAW,
            "historical_assets": "REMOTE_REQUIRED", "formal_permission": False,
            "new_sources": {p: digest((ROOT / p).read_bytes()) for p in SOURCES}}


def unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("repeated field")
    return value


def decode(raw):
    item = json.loads(raw, object_pairs_hook=unique)
    json.dumps(item, allow_nan=False)
    return item


def members(raw, sha, expected):
    """Allowlist first. No extraction, unpickling or arbitrary path reads."""
    exact(digest(raw), sha)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        if (len(names) != len(expected) or set(names) != set(expected)
                or sum(i.file_size for i in z.infolist()) > 64 << 20):
            raise ValueError("wrong members or oversized package")
        for i in z.infolist():
            name = i.filename
            if (name != PurePosixPath(name).as_posix() or "\\" in name or ":" in name
                    or name.startswith("/") or ".." in PurePosixPath(name).parts or i.is_dir()
                    or i.flag_bits & 1 or (i.external_attr >> 28) not in (0, 8)):
                raise ValueError("unsafe member")
        return {name: z.read(name) for name in names}


def synthetic_reference(raw, sha, train_digest):
    files = members(raw, sha, {"metadata.json", "sampler_tape.json"})
    identity = decode(files["metadata.json"])
    tape = decode(files["sampler_tape.json"])
    expected = {"schema": "ahr_fixture_v1", "synthetic": True, "seed": 100,
                "sampler_sha256": digest(files["sampler_tape.json"])}
    if (json.dumps(identity, sort_keys=True) != json.dumps(expected, sort_keys=True)
            or set(tape) != {"train", "dev"} or not all(tape.values())):
        raise ValueError("invalid fixture")
    exact(digest(json.dumps(tape["train"], sort_keys=True, allow_nan=False).encode()), train_digest)
    return {"synthetic_only": True, "real_assets": "REMOTE_REQUIRED"}
