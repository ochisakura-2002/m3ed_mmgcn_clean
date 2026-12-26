"""CPU fixtures for strict Train/Dev staging. No external features or checkpoints."""

from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation import engine
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_seed_study import training as r19
from scripts.workflows.benchmarks import run_merc_design003_paired5seed as history
from scripts.runtime.multidag_cl_supplement import inputs, training


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    device = torch.device("cpu")
    before = engine.rng(device)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield inputs.prepare(True, tmp_path_factory.mktemp("synthetic_inputs"), None)
    finally:
        engine.restore(before, device)
        torch.set_num_threads(threads)


def test_synthetic_receipt_and_plan(tiny):
    rec, data, opts = tiny
    assert rec["synthetic"] and rec["seed_list"] == [42]
    assert set(data) == {"iemocap", "meld"}
    assert r19.initial_stream(data, opts, 42)["cpu"].ndim == 1
    signed = training.bind(rec)
    assert signed["supplement"]["new_fits"] == 4
    assert signed["supplement"]["new_updates"] == 16
    assert signed["supplement"]["datasets"] == ["iemocap"]
    with pytest.raises(ValueError, match="invalid split scope"):
        training.probe("meld", data["meld"], signed, torch.device("cpu"))


def test_invalid_stage_and_archive(tmp_path):
    with pytest.raises(ValueError, match="invalid dataset"):
        inputs.prepare(False, tmp_path, None, dataset="both")
    with pytest.raises(ValueError, match="missing or changed R19 archive"):
        inputs._archive(tmp_path / "missing.zip")


def test_iemocap_stage_never_touches_meld(tiny, monkeypatch):
    # Mock all formal boundaries with the synthetic fixture. Access to the
    # deferred feature path must be impossible even for an existence check.
    rec, data, _ = tiny
    parent = deepcopy(rec)
    # Exercise the real formal_environment comparison against the R19
    # schema, with hardware diagnostics and runtime probes simulated.
    env = dict(cublas_workspace_config=":4096:8", cuda_visible_devices="0",
               cuda_matmul_allow_tf32=False, cudnn=90100, cudnn_allow_tf32=True,
               cudnn_benchmark=False, cudnn_deterministic=True, gpu="V100",
               gpu_compute_capability=[7, 0], gpu_driver=["pinned"],
               packages={"numpy": "2.0.1"}, torch_deterministic_algorithms=False, torch_threads=24)
    diagnostics = dict(math_environment={"OMP_NUM_THREADS": None})
    parent["environment"] = dict(env, process_diagnostics=diagnostics)
    gpu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda _: "V100",
                          get_device_properties=lambda _: SimpleNamespace(total_memory=16 << 30))
    torch_probe = SimpleNamespace(cuda=gpu, version=SimpleNamespace(cuda="11.8"),
                                  __version__="2.6.0+cu118", get_num_threads=lambda: 24)
    monkeypatch.setattr(history, "torch", torch_probe)
    monkeypatch.setattr(history, "sys", SimpleNamespace(platform="linux", version_info=(3, 9, 25)))
    monkeypatch.setattr(history, "os", SimpleNamespace(name="posix", environ={"CONDA_DEFAULT_ENV": "m3ed_mmgcn"}))
    monkeypatch.setattr(history, "runtime_provenance", lambda *a: {"environment": env})
    monkeypatch.setattr(history, "environment_details", lambda *a: {"gpu_compute_capability": (7, 0)})
    monkeypatch.setattr(history, "process_diagnostics", lambda: diagnostics)
    monkeypatch.setattr(history, "seed_everything", lambda *a: None)
    monkeypatch.setattr(inputs, "_archive", lambda path: deepcopy(parent))
    monkeypatch.setattr(inputs, "_refresh", lambda *args: None)
    monkeypatch.setattr(inputs, "_iemocap", lambda *args: data["iemocap"])
    monkeypatch.setattr(inputs, "MELD_PROJECTION", None)
    monkeypatch.setattr(inputs, "_meld", lambda *a: pytest.fail("unrequested MELD"))
    monkeypatch.setattr(mr, "data_for", lambda *a: pytest.fail("legacy input path"))
    actual, scoped, options = inputs.prepare(False, inputs.ROOT, inputs.ROOT / "fixture.zip")
    assert set(scoped) == {"iemocap"}
    assert actual["supplement_inputs"]["meld"] == {"status": "NOT_REQUESTED"}
    assert options["binding"] == actual["binding_sha256"]
    # R19 Routing's 2026 initialization must work with the reduced options.
    device = torch.device("cpu")
    state = r19.initial_stream(scoped, dict(options, synthetic=True), 2026)
    engine.restore(state, device)
    assert rng_digest(device) == actual["signatures"][0][0]
    parent["environment"]["gpu_driver"] = ["different"]
    with pytest.raises(ValueError, match="numeric CUDA/math"):
        inputs.prepare(False, inputs.ROOT, inputs.ROOT / "fixture.zip")


def _projection(folder, data, extra=None):
    info = {"sha256": "4"*64, "population": {}, "counts": {}, "zero_rows": {}}
    spec = {"schema": "meld_train_dev_v1", "source_sha256": info["sha256"], "sha256": {}}
    for split, rows in data.items():
        arrays = {"dialogue_ids": np.asarray([x["id"] for x in rows], dtype=np.int64),
                  "lengths": np.asarray([len(x["labels"]) for x in rows], dtype=np.int64)}
        for k in ("text", "audio", "visual", "labels", "speakers"):
            arrays[k] = torch.cat([x[k] for x in rows]).numpy()
        info["population"][split] = mr.population(rows)
        info["counts"][split] = [len(rows), len(arrays["labels"])]
        info["zero_rows"][split] = {k: 0 for k in inputs.WIDTHS}
        target = folder / (split + ".npz")
        np.savez(target, **arrays, **(extra or {}))
        spec["sha256"][target.name] = sha256(target.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(spec), encoding="utf8")
    return info


def test_projection_exact_scope_and_identity(tiny, tmp_path):
    rows = tiny[1]["meld"]
    info = _projection(tmp_path, rows)
    actual, status = inputs._meld(tmp_path, info)
    assert status["status"] == "PROJECTION"
    for split, samples in actual.items():
        for sample, expected in zip(samples, rows[split]):
            assert sample["id"] == expected["id"]
            for field in ("labels", "speakers", "text", "audio", "visual"):
                assert torch.equal(sample[field], expected[field])
    changed = deepcopy(info)
    changed["population"]["dev"] = "0"*64
    with pytest.raises(ValueError, match="identities or labels changed"):
        inputs._meld(tmp_path, changed)
    (tmp_path / "dev.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed MELD projection"):
        inputs._meld(tmp_path, info)


def test_disallow_extra_arrays_and_missing_assets(tiny, tmp_path):
    with pytest.raises(ValueError, match="missing Train/Dev-only"):
        inputs._meld(tmp_path / "missing", {})
    info = _projection(tmp_path, tiny[1]["meld"], {"extra": np.zeros(1)})
    with pytest.raises(ValueError, match="inventory"):
        inputs._meld(tmp_path, info)
