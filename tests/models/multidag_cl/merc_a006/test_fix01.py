"""Negative and schema tests only. Never mint historical credentials or run a formal job."""

import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_co_design.history import INPUT_SHA, load_evidence
from scripts.runtime.multidag_cl_merc_a006 import evidence as ev
from scripts.runtime.multidag_cl_merc_a006.binding import verify_context
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_ahr.reference import digest
from scripts.workflows.benchmarks import run_merc_a006_a as a, run_merc_a006_b as b
from scripts.workflows.benchmarks.run_merc_c005 import validate_approval


def test_old_missing_and_forged(tmp_path):
    assert INPUT_SHA == "5d36c7735b03f641b039d95b5d81958427b1b0680a741955abec330647cdcb86"
    path = tmp_path / "MERC-ASTRA-TOPLEVEL-003_INPUT.zip"
    with pytest.raises(FileNotFoundError):
        load_evidence(path)
    path.write_bytes(b"invalid ZIP bytes")
    with pytest.raises(ValueError, match="SHA256"):
        load_evidence(path)


@pytest.mark.parametrize("job,other", [(a, b), (b, a)])
def test_identity_and_arguments(job, other):
    flags = ["--formal", "--batch-id", job.BATCH, "--experiment-date", "20261217"]
    assert job.BATCH.endswith("_02")
    for wrong in (other.BATCH, job.BATCH[:-1] + "1"):
        with pytest.raises(ValueError, match="invalid batch"):
            job.Screen(job.cli(["plan", *flags, "--batch-id", wrong]))
    for args in (["--historical-evidence", str(ev.R1)],
                 ["--astra-input", "missing", "--historical-evidence", str(ev.R1)],
                 ["--evidence-sha256", "1" * 64], ["--fix-input", "input.zip"]):
        with pytest.raises(SystemExit):
            job.cli(["plan", *flags, *args])
    with pytest.raises(SystemExit):
        job.cli(["audit-prepare", "--synthetic", *flags[1:], "--historical-evidence", str(ev.R1),
                 "--evidence-sha256", "1" * 64])
    old = {**job.HOLD, "arm": job.ARM, "scope": "formal", "task": job.TASK,
           "batch_id": job.BATCH[:-1] + "1", "experiment_date": "20261216", "head": ev.PARENT,
           "source": {"head": ev.PARENT}, "tape": {"train": {"1": [{"valid_targets": 20}]}}}
    approval = {k: old[k] for k in ("task", "arm", "scope", "batch_id", "experiment_date")}
    approval.update(seed=100, approved=True, approved_head=ev.PARENT, preflight_sha256="a" * 64,
                    max_updates=1, max_targets=20, gpu_budget_seconds=1, disk_budget_bytes=1)
    raw = json.dumps(approval).encode()
    for change in ({"arm": other.ARM}, {"batch_id": job.BATCH},
                   {"head": "f" * 40, "source": {"head": "f" * 40}}):
        with pytest.raises(ValueError):
            verify_context(old, change)
        with pytest.raises(ValueError):
            validate_approval(raw, dict(old, **change), "a" * 64)


@pytest.mark.parametrize("problem", ["duplicate", "traversal", "wrong_sha", "self_signed", "missing", "checksum"])
def test_reject_envelope(problem):
    parts = {k: b"forged" for k in ev.NAMES - {"SHA256SUMS"}}
    if problem == "traversal":
        parts["../receipt.json"] = parts.pop("receipt.json")
    if problem == "missing":
        parts.pop("baseline.json")
    raw = ev.envelope(parts)
    assert raw == ev.envelope(dict(reversed(list(parts.items()))))
    if problem == "duplicate":
        buf = BytesIO(raw)
        with ZipFile(buf, "a") as z, pytest.warns(UserWarning):
            z.writestr("receipt.json", b"other")
        raw = buf.getvalue()
    if problem == "checksum":
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            for k, v in parts.items():
                z.writestr(k, v)
            z.writestr("SHA256SUMS", b"bad")
        raw = buf.getvalue()
    with pytest.raises(ValueError):
        ev.unpack(raw, "0" * 64 if problem == "wrong_sha" else digest(raw))


@pytest.mark.parametrize("field", ["projection", "population", "structure", "history", "v1_analysis_reference_sha256",
                                   "five_seed_archive", "weight_certificates"])
def test_live_field_delta(field):
    keys = ("projection", "population", "structure", "history", "v1_analysis_reference_sha256",
            "five_seed_archive", "weight_certificates")
    old = {key: {"bytes": 42} for key in keys}
    with pytest.raises(ValueError, match=field + r"\.bytes"):
        ev.validate_live({**old, field: {"bytes": 43}}, old, {}, {})


def test_refuse_forged_history_and_baseline():
    with pytest.raises(ValueError, match="SHA256"):
        ev.anchors(b"forged")
    with pytest.raises(ValueError, match="SHA256"):
        ev.rebuild_baseline({}, {"Best": {"local_logits": []}})
    with pytest.raises(ValueError, match="SHA256"):
        ev.check_anchor("A006-B", b"A006-A", b"", b"")


def archive_fixture(path):
    tapes = {s: {"synthetic": s} for s in ev.SEEDS}
    rng = [[digest(str(i).encode()), digest(str(i + 1).encode()), []] for i in range(210)]
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["seed", "arm", "step", "rng_before_sha256", "rng_after_sha256", "dropout_json"])
    for seed in sorted(tapes):
        for step, (before, after, _) in enumerate(rng, 1):
            writer.writerow([seed, PRODUCT, step, before, after, "[]"])
    with tarfile.open(path, "x:gz") as t:
        for name, raw in (("sampler_tapes.json", json.dumps(tapes).encode()),
                          ("tables/optimizer_steps.csv", stream.getvalue().encode())):
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            t.addfile(entry, BytesIO(raw))
    return SimpleNamespace(paired={"rng_chain": rng, "tape": tapes["100"]})


def test_native_maps_all_seeds(tmp_path):
    path = tmp_path / "synthetic.tar.gz"
    ref = archive_fixture(path)
    tapes, chains = ev.archive_maps(path, ref)
    cert = {"tapes": tapes, "rng_chains": chains}
    ev.check_archive_maps(path, cert)
    assert set(tapes) == set(chains) == ev.SEEDS
    assert json_identity(tapes) != ev.MAPS["tapes"] and json_identity(chains) != ev.MAPS["rng_chains"]
    for field in cert:
        for seed in ev.SEEDS:
            with pytest.raises(ValueError, match="SHA256"):
                ev.check_archive_maps(path, {**cert, field: {**cert[field], seed: "0" * 64}})


@pytest.mark.parametrize("side", ["a", "b"])
def test_real_prepare_denies_late_import(side):
    # Trigger a genuine import after sources() in a child, leaving the registry untouched.
    probe = """
import importlib, sys
job = importlib.import_module('scripts.workflows.benchmarks.run_merc_a006_' + sys.argv[1])
args = job.cli(['audit-prepare', '--synthetic', '--batch-id', 'closure_negative', '--experiment-date', '20261217'])
screen = job.Screen(args)
assert 'utils.seed' not in sys.modules
def trace(frame, event, arg):
    if event == 'call' and frame.f_code is job.Runtime.__init__.__code__:
        import utils.seed
sys.setprofile(trace)
try:
    screen.prepare()
finally:
    sys.setprofile(None)
"""
    call = subprocess.run([sys.executable, "-B", "-", side], input=probe, text=True, capture_output=True,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1"), timeout=180)
    assert call.returncode and "preparation changed the bound source closure at after_Runtime" in call.stderr, call.stderr
    event, = [json.loads(row) for row in call.stderr.splitlines() if row.startswith('{"delta": {"/') or
              row.startswith('{"delta": {"utils/seed.py"')]
    row = event["delta"]["utils/seed.py"]
    assert row["modules_after"] == ["utils.seed"] and row["before"] is None
    assert row["after"] == digest(Path("utils/seed.py").read_bytes())
    print(side, json.dumps(event, sort_keys=True))
