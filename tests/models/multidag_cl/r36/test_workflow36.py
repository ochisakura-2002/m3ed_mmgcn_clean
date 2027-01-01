"""Run the actual two-stage workflow with a small CPU model and a synthetic R35 archive."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_r36 import protocol, text
from scripts.workflows.benchmarks import run_merc_r36 as run
from .test_replay import make_archive
from .test_training import build, turn


@pytest.fixture
def case(tmp_path, monkeypatch):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    monkeypatch.setattr(text, "build", build)
    cfg = dict(protocol.recipe(), epochs=2, seeds=[42, 100], updates_per_epoch=2, fits=6, updates=24,
               fusion_combinations_both_endpoints=12)
    rec = dict(plan=cfg, synthetic=True, hold=protocol.HOLD, sources=protocol.source_files(), head="synthetic")
    rows = [turn(i%8, "A" if i%3 else "B", "private_fake_text_" + str(i), i//8) for i in range(19)]
    labels = torch.arange(19) % 7
    data = rows, rows[:15], labels, labels[:15], {s:torch.randn(15, 7) for s in cfg["seeds"]}
    try:
        paths, old = protocol.paths_for(tmp_path)
        assert old == make_archive(tmp_path, data)
        paths.manifest_root.mkdir(parents=True)
        yield paths, old, rec, tmp_path, data, torch.device("cpu")
    finally:
        torch.set_rng_state(rng)
        torch.set_num_threads(threads)


def test_identity_and_budget():
    cfg = protocol.recipe()
    assert cfg["modes"] == ["no_weight", "recent6", "long192"]
    assert cfg["test"] == "HOLD" and cfg["updates"] == 46875 and cfg["fits"] == 15
    assert cfg["fusion_updates"] == 0 and cfg["fusion_combinations_both_endpoints"] == 30
    assert cfg["fusion_input_order"] == list(run.analysis.ORDER)
    assert cfg["seeds"] == [42, 100, 2024, 2026, 3407]
    assert set(protocol.NEW) <= protocol.source_files().keys()
    with pytest.raises(ValueError, match="checkout"):
        protocol.guard("0" * 40)


def _read(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf8"))))


def test_stages_reentry_and_private_return(case, monkeypatch):
    paths, old, rec, root, data, device = case
    output = paths.manifest_root
    state = output/"state.json"
    fusion = output/"fusion.json"
    calls = []
    fit = run.training.fit

    def ordered(*args):
        assert fusion.is_file() and (output/"preflight.json").is_file()
        assert run.sha256_file(fusion) == json.loads(state.read_bytes())["fusion"]
        calls.append((args[2]["mode"], args[2]["seed"]))
        return fit(*args)

    monkeypatch.setattr(run.training, "fit", ordered)
    assert run.execute(*case, preflight=True)["phase"] == "READY"
    assert calls == [] and not paths.runs_root.exists()
    first = fusion.read_bytes()
    assert json.loads(first)["proof"]["updates"] == 0
    assert run.execute(*case, pause=True) == {"completed":1}
    assert len(calls) == 1
    result = run.execute(*case)
    assert calls == [(m, s) for m in rec["plan"]["modes"] for s in rec["plan"]["seeds"]]
    assert run.execute(*case) == result and len(calls) == 6
    assert result["synthetic"] and result["fits"] == 6 and result["updates"] == 24
    assert result["fusion_updates"] == 0 and result["fusion_combinations"] == 12
    assert result["r35_replayed_matrices"] == 36 and first == fusion.read_bytes()
    assert json.loads(state.read_bytes())["phase"] == "ARCHIVED"
    target = Path(result["archive"])
    assert target == paths.analysis_root/"r36_meld.zip"
    assert target.with_suffix(".sha256").read_text().strip() == run.sha256_file(target)+"  "+target.name
    with ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist()) == 47
        assert all(name.endswith((".csv", ".txt", ".json")) and b"private_fake_text_" not in z.read(name)
                   and b'"logits"' not in z.read(name) for name in z.namelist())
        report = json.loads(z.read("report.json"))
        assert report["hold"] == protocol.HOLD and report["exploratory"]
        assert report["fusion_sha256"] == sha256(first).hexdigest()
        assert len(_read(z, "overview.csv")) == 26 and len(_read(z, "epochs.csv")) == 12
        for name, raw in json.loads(first)["files"].items():
            assert z.read(name) == raw.encode()
        for prefix in ("", "last_"):
            assert len(_read(z, "fusion_"+prefix+"summary.csv")) == 7
            assert len(_read(z, "text_"+prefix+"summary.csv")) == 6
            assert len(_read(z, "text_"+prefix+"confusion.csv")) == 6*2*49
        for line in z.read("SHA256SUMS.txt").decode().splitlines():
            digest, name = line.split("  ")
            assert digest == sha256(z.read(name)).hexdigest()
    target.write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        run.execute(*case)


def test_r35_missing_never_fits_and_can_resume(case):
    paths, old = case[:2]
    scores = old.runs_root/"focus_42"/"result.json"
    raw = scores.read_bytes()
    scores.unlink()
    with pytest.raises(FileNotFoundError, match="R35"):
        run.execute(*case)
    assert not paths.runs_root.exists()
    scores.write_bytes(raw)
    assert run.execute(*case, preflight=True)["phase"] == "READY"
    state = json.loads((paths.manifest_root/"state.json").read_bytes())
    assert state["failures"][0]["phase"] == "REPLAY"


@pytest.mark.parametrize("fault", ["fusion", "receipt", "preflight", "result", "collision"])
def test_fail_closed(case, fault):
    paths = case[0]
    assert run.execute(*case, pause=True)["completed"] == 1
    next_job = paths.runs_root/"no_weight_100"
    if fault == "collision":
        next_job.mkdir()
    elif fault == "result":
        (paths.runs_root/"no_weight_42"/"result.json").write_bytes(b"{}")
    else:
        (paths.manifest_root/(fault+".json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed|drift|collision"):
        run.execute(*case)
    assert not (next_job/"result.json").exists()
    assert not paths.analysis_root.exists()


def test_analysis_retry_without_fitting_again(case, monkeypatch):
    def fail(*args):
        raise OSError("interrupted export")

    with monkeypatch.context() as m:
        m.setattr(run, "pack", fail)
        with pytest.raises(OSError, match="export"):
            run.execute(*case)
    assert json.loads((case[0].manifest_root/"state.json").read_bytes())["phase"] == "COMPLETE"
    monkeypatch.setattr(run.training, "fit", lambda *args: pytest.fail("duplicate fit"))
    assert run.execute(*case)["fits"] == 6


def test_publication_interruption_is_byte_stable(case, monkeypatch):
    seal = run.bundle.seal

    def interrupted(path, files):
        seal(path, files)
        path.with_suffix(".sha256").unlink()
        raise OSError("interrupted after ZIP rename")

    with monkeypatch.context() as m:
        m.setattr(run.bundle, "seal", interrupted)
        with pytest.raises(OSError, match="ZIP rename"):
            run.execute(*case)
    target = case[0].analysis_root/"r36_meld.zip"
    original = run.sha256_file(target)
    monkeypatch.setattr(run.training, "fit", lambda *args: pytest.fail("duplicate fit"))
    assert run.execute(*case)["sha256"] == original
    sidecar = target.with_suffix(".sha256")
    assert sidecar.read_text().strip() == original+"  "+target.name
    sidecar.unlink()
    assert run.execute(*case)["sha256"] == original and sidecar.is_file()
    sidecar.write_text("conflict")
    with pytest.raises(ValueError, match="checksum"):
        run.execute(*case)


def test_lock_rejects_a_second_writer(tmp_path):
    with run.batch_lock(tmp_path/"r36.lock"):
        with pytest.raises((OSError, ValueError)):
            with run.batch_lock(tmp_path/"r36.lock"):
                pytest.fail("lock was not exclusive")
