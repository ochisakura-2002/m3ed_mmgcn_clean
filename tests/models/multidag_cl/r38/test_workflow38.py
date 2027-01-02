"""Run the actual three-stage workflow with a small CPU model and synthetic R35 and R36 archives."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from scripts.runtime.multidag_cl_r38 import protocol, text
from scripts.workflows.benchmarks import run_merc_r38 as run
from tests.models.multidag_cl.r37_meld.test_fusion37 import make_archive, _historical
from tests.models.multidag_cl.r36.test_training import build, turn


@pytest.fixture
def case(tmp_path, monkeypatch):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    monkeypatch.setattr(text, "build", build)
    # Shorten the smoke workflow only. Unpatched full-size draws are tested separately.
    from scripts.runtime.multidag_cl_r49 import reproduce
    monkeypatch.setattr(reproduce, "REPS", 100)
    cfg = dict(protocol.recipe(), epochs=2, seeds=[42, 100], updates_per_epoch=2, fits=6, updates=24)
    rec = dict(plan=cfg, synthetic=True, hold=protocol.HOLD, sources=protocol.source_files(), head="synthetic")
    rows = [turn(i%8, "A" if i%3 else "B", "private_fake_text_" + str(i), i//8) for i in range(19)]
    labels = torch.arange(19) % 7
    data = rows, rows[:15], labels, labels[:15], {s:torch.randn(15, 7) for s in cfg["seeds"]}
    try:
        paths, middle, old = protocol.paths_for(tmp_path)
        assert old == make_archive(tmp_path, data)
        _historical(middle, old, data)
        paths.manifest_root.mkdir(parents=True)
        yield paths, middle, old, rec, tmp_path, data, torch.device("cpu")
    finally:
        torch.set_rng_state(rng)
        torch.set_num_threads(threads)


def test_identity_and_budget():
    cfg = protocol.recipe()
    assert cfg["modes"] == ["target_first", "wide256", "surprise_aux"]
    assert cfg["test"] == "HOLD" and cfg["updates"] == 46875 and cfg["fits"] == 15
    assert cfg["seeds"] == [42, 100, 2024, 2026, 3407]
    assert set(protocol.NEW) <= protocol.source_files().keys()
    assert cfg["reference"] == "b_long" and cfg["secondary"] == "b_dual"
    assert cfg["primary_candidate"] == "multi_safe"
    assert len(cfg["zero"]) == 3 and len(cfg["enhanced"]) == 11
    with pytest.raises(ValueError, match="checkout"):
        protocol.guard("0" * 40)


def _read(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf8"))))


def test_stages_reentry_and_private_return(case, monkeypatch):
    paths, middle, old, rec, root, data, device = case
    output = paths.manifest_root
    state = output/"state.json"
    fusion = output/"stage_one.json"
    calls = []
    fit = run.training.fit

    def ordered(*args):
        assert fusion.is_file() and (output/"preflight.json").is_file()
        assert run.sha256_file(fusion) == json.loads(state.read_bytes())["first"]
        calls.append((args[2]["mode"], args[2]["seed"]))
        return fit(*args)

    monkeypatch.setattr(run.training, "fit", ordered)
    assert run.execute(*case, preflight=True)["phase"] == "READY"
    assert calls == [] and not paths.runs_root.exists()
    first = fusion.read_bytes()
    assert json.loads(first)["proof"]["r37"]["updates"] == 0
    assert run.execute(*case, pause=True) == {"completed":1}
    assert len(calls) == 1
    result = run.execute(*case)
    assert calls == [(m, s) for m in rec["plan"]["modes"] for s in rec["plan"]["seeds"]]
    assert run.execute(*case) == result and len(calls) == 6
    assert result["synthetic"] and result["fits"] == 6 and result["updates"] == 24
    assert result["fusion_updates"] == 0 and result["zero_modes"] == 3
    assert result["historical_matrices"] == 24 and first == fusion.read_bytes()
    assert json.loads(state.read_bytes())["phase"] == "ARCHIVED"
    target = Path(result["archive"])
    assert target == paths.analysis_root/"r38_meld.zip"
    assert target.with_suffix(".sha256").read_text().strip() == run.sha256_file(target)+"  "+target.name
    with ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist()) > 100
        assert all(name.endswith((".csv", ".txt", ".json")) and b"private_fake_text_" not in z.read(name)
                   and b'"logits"' not in z.read(name) for name in z.namelist())
        report = json.loads(z.read("report.json"))
        assert report["hold"] == protocol.HOLD and report["exploratory"]
        assert report["stage_one_sha256"] == sha256(first).hexdigest()
        assert len(_read(z, "overview.csv")) == 48 and len(_read(z, "epochs.csv")) == 12
        for stage in ("history", "zero"):
            for name, raw in json.loads(first)[stage]["files"].items():
                assert z.read(name) == raw.encode()
        assert sum(int(x["primary"]) for x in _read(z, "overview.csv")) == 1
        for suffix in ("", "last_"):
            for stage, n in (("history", 10), ("zero", 6), ("enhanced", 15)):
                prefix = stage+"_"+suffix
                assert len(_read(z, prefix+"summary.csv")) == n
                assert len(_read(z, prefix+"per_seed.csv")) == n*2
                assert len(_read(z, prefix+"confusion.csv")) == 49*n*2
                boots = _read(z, prefix+"bootstrap.csv")
                assert len(boots) == n-1+(4 if stage == "enhanced" else 0)
                if stage == "enhanced":
                    extra = {(r["mode"],r["reference"]) for r in boots if r["reference"] != "b_long"}
                    assert extra == {("multi_safe","multi")} | {(m, "long192") for m in text.MODES}
                if stage != "history":
                    assert len(_read(z, prefix+"gate_audit.csv")) == (4 if stage == "zero" else 2)
        for line in z.read("SHA256SUMS.txt").decode().splitlines():
            digest, name = line.split("  ")
            assert digest == sha256(z.read(name)).hexdigest()
    target.write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        run.execute(*case)


def test_r35_missing_never_fits_and_can_resume(case):
    paths, middle, old = case[:3]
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


@pytest.mark.parametrize("fault", ["stage_one", "receipt", "preflight", "result", "collision"])
def test_fail_closed(case, fault):
    paths = case[0]
    assert run.execute(*case, pause=True)["completed"] == 1
    next_job = paths.runs_root/"target_first_100"
    if fault == "collision":
        next_job.mkdir()
    elif fault == "result":
        (paths.runs_root/"target_first_42"/"result.json").write_bytes(b"{}")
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
    target = case[0].analysis_root/"r38_meld.zip"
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
    with run.batch_lock(tmp_path/"r38.lock"):
        with pytest.raises((OSError, ValueError)):
            with run.batch_lock(tmp_path/"r38.lock"):
                pytest.fail("lock was not exclusive")

def test_bad_historical_score_never_starts_training(case):
    paths, middle = case[:2]
    (middle.runs_root/"long192_100"/"result.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        run.execute(*case)
    assert not paths.runs_root.exists() and not (paths.manifest_root/"stage_one.json").exists()
