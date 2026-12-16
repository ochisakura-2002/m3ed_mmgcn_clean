"""CPU-only native process acceptance. No project dataset, committed weights or GPU needed."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import date
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_merc_a006.binding import rng_digest, verify_package, verify_receipt
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest
from scripts.workflows.benchmarks import run_merc_a006_a as a, run_merc_a006_b as b
from scripts.workflows.benchmarks.run_merc_c005 import validate_approval


def stable(snapshot):
    """Exclude timestamps, path- and experiment-specific metadata only."""
    if isinstance(snapshot, dict):
        return {k: stable(v) for k, v in snapshot.items() if not k.endswith("seconds")}
    if isinstance(snapshot, list):
        return [stable(v) for v in snapshot]
    return snapshot


def replay_digests(run):
    last = load_checkpoint(run / "checkpoints/last_model.pt", torch.device("cpu"))
    best = load_checkpoint(run / "checkpoints/best_model.pt", torch.device("cpu"))
    result = decode((run / "result.json").read_bytes())
    opt = last["optimizer_state_dict"]
    return {
        "model": _state_identity(last["model_state_dict"]),
        "best": _state_identity(best["model_state_dict"]),
        "optimizer": state_digest({f"{i}.{k}": t for i, slot in opt["state"].items() for k, t in slot.items()}),
        "groups": json_identity(opt["param_groups"]), "rng": rng_digest(last["rng_state"], cuda=False),
        "selector": json_identity(last["selector"]), "best_epoch": result["best_epoch"],
        "initialization": json_identity(result["initialization"]), "steps": result["optimizer_steps"],
        "history": json_identity(stable(result["history"])), "pairing": json_identity(result["batch_pairing"]),
        "Best": json_identity(result["Best"]), "E30": json_identity(result["E30"]),
    }


def reject_archives(job, archive, record, dest):
    other = b if job is a else a
    with ZipFile(archive) as package:
        files = {k: package.read(k) for k in package.namelist() if k != "SHA256SUMS"}
    receipt = decode(files["preflight.json"])
    state = decode(files["TASK_STATE.json"])
    identity = {key: receipt[key] for key in (*job.HOLD, "arm", "scope", "batch_id", "experiment_date",
                                               "task", "head", "tree", "run_id", "group", "config_sha256")}
    results = []
    for problem in ("duplicate", "missing", "changed_column", "changed_row", "bad_approval", "sibling", "bad_hold"):
        path = dest / (problem + ".zip")
        changed = dict(files)
        if problem == "missing":
            del changed["trajectory.csv"]
        if problem == "changed_column":
            changed["mechanism.csv"] = b"extra," + changed["mechanism.csv"]
        if problem == "changed_row":
            changed["predictions.csv"] += changed["predictions.csv"].splitlines(keepends=True)[-1]
        if problem == "bad_approval":
            changed["approval.json"] = b"{}"
        if problem == "bad_hold":
            changed["TASK_STATE.json"] = json.dumps(dict(state, test_forward_count=False)).encode()
        with ZipFile(path, "x") as package:
            for k, raw in changed.items():
                package.writestr(k, raw)
            if problem == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate"):
                    package.writestr("predictions.csv", changed["predictions.csv"])
            sums = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(changed.items()))
            package.writestr("SHA256SUMS", sums)
        expected = dict(identity, arm=other.ARM) if problem == "sibling" else identity
        with pytest.raises(ValueError) as caught:
            verify_package(path, sha256_file(path), identity=expected, experiment=receipt["configuration"],
                           parameters=job.PARAMETERS, partial=False, artifacts=job.artifacts,
                           external=record, run_dir=dest)
        if problem.startswith("changed"):
            assert "reconstruction" in str(caught.value)
        results.append([problem, str(caught.value)])
    (dest / "rejection.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


@pytest.mark.parametrize("job", [a, b], ids=["A", "B"])
def test_native_lifecycle(job):
    """Two fresh runs, 2 continuous versus 1+1 resumed, in distinct interpreter processes."""
    stamp = date.today().strftime("%Y%m%d")
    key = job.ARM.lower().replace("-", "_") + "_" + uuid4().hex[:8]
    evidence = Path(job.SYNTHETIC_ROOT).parent / "receipts" / key
    evidence.mkdir(parents=True)
    print(f"CPU synthetic evidence: {evidence.as_posix()}", flush=True)
    records = []
    child_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0",
                     PYTHONIOENCODING="utf-8", TORCHINDUCTOR_CACHE_DIR=str((evidence / "inductor").resolve()),
                     MPLCONFIGDIR=str((evidence / "mpl").resolve()), PYTHONUTF8="1")

    def invoke(label, action, *extra, reject=None):
        command = [sys.executable, "-B", "-m", job.__name__, action]
        if action != "--help":
            command += ["--synthetic", "--batch-id", batch, "--experiment-date", stamp, *extra]
        start = perf_counter()
        child = subprocess.run(command, capture_output=True, env=child_env, timeout=240)
        elapsed = perf_counter() - start
        (dest / (label + ".log")).write_bytes(child.stdout + child.stderr)
        record = {"command": ["python", *command[1:]], "elapsed": elapsed, "exit": child.returncode,
                  "expected_rejection": reject}
        with (dest / "calls.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{batch} {label} exit={child.returncode} {elapsed:.1f}s", flush=True)
        if reject:
            assert child.returncode != 0 and reject in child.stderr.decode(), child.stderr.decode()
            return
        assert child.returncode == 0, child.stderr.decode()
        if action != "--help":
            text = child.stdout.decode()
            return decode(text[text.index("{"):])

    for mode in ("continuous", "resumed"):
        batch = f"{key}_{mode}"
        dest = evidence / mode
        dest.mkdir()
        if mode == "continuous":
            invoke("help", "--help")
        plan = invoke("plan", "plan")
        assert plan["arm"] == job.ARM and plan["scope"] == "synthetic"
        run, pre, archive = map(Path, (plan["run"], plan["preflight"], plan["archive"]))
        if mode == "continuous":
            source = invoke("source", "audit-source")
            assert set(job.REQUIRED) <= set(source["files_sha256"])
        invoke("preflight", "preflight")
        receipt = decode(pre.read_bytes())
        assert receipt["source"] == source and receipt["optimizer_updates"] == 0
        assert receipt["synthetic_only"] and receipt["history"] == {"historical_assets": "REMOTE_REQUIRED"}
        approval = {k: receipt[k] for k in ("task", "arm", "seed", "scope", "batch_id", "experiment_date")}
        approval.update(approved=True, approved_head=plan["head"], preflight_sha256=sha256_file(pre),
                        max_updates=2, max_targets=40, gpu_budget_seconds=1, disk_budget_bytes=1 << 30)
        approved = dest / "synthetic_approval.json"
        approved.write_bytes(json.dumps(approval, indent=2).encode())
        options = ("--approval", approved.as_posix(), "--approval-sha256", sha256_file(approved))
        if mode == "continuous":
            invoke("wrong_approval_sha", "run", *options[:-1], "0" * 64, reject="mismatched SHA256")
            invoke("illegal_resume", "run", *options, "--resume", reject="no intact interrupted")
            assert not run.exists()
            invoke("run", "run", *options)
            invoke("duplicate_run", "run", *options, reject="fresh qualification")
        else:
            interrupted = invoke("stop", "run", *options, "--stop-after", "1")
            assert interrupted["status"] == "INTERRUPTED" and interrupted["optimizer_updates"] == 1
            partial = invoke("partial", "collect", "--partial")
            invoke("partial_verify", "verify", "--partial", "--archive-sha256", partial["partial_archive_sha256"])
            ledger = run / "last_possible_update.json"
            original = ledger.read_bytes()
            try:
                ledger.write_bytes(json.dumps(dict(decode(original), step=2)).encode())
                invoke("bad_ledger", "run", *options, "--resume", reject="uncommitted optimizer update")
            finally:
                ledger.write_bytes(original)
            pending = run / "result.json.tmp"
            with pending.open("xb") as f:
                f.write(b"{")
            try:
                invoke("pending_result", "run", *options, "--resume", reject="no intact interrupted")
            finally:
                pending.unlink()
            invoke("resume", "run", *options, "--resume")
        invoke("analyze", "analyze")
        collected = invoke("collect", "collect")
        sha = sha256_file(archive)
        assert collected["archive_sha256"] == sha
        if mode == "continuous":
            invoke("wrong_archive_sha", "verify", "--archive-sha256", "0" * 64, reject="mismatched SHA256")
        invoke("verify", "verify", "--archive-sha256", sha)
        state = invoke("status", "status")
        assert state["status"] == "VERIFIED" and state["archive_verification"] == "PASS" and state["plot_ready"]
        assert state["optimizer_updates"] == 2 and all(state[k] == v for k, v in job.HOLD.items())
        if mode == "continuous":
            reject_archives(job, archive, state, dest)
        records.append(replay_digests(run))
    assert records[0] == records[1] and records[0]["steps"] == 2
    (evidence / "replay.json").write_bytes(json.dumps(records, indent=2).encode())


@contextmanager
def isolated_rng():
    python, numpy = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)


def fresh(job):
    with isolated_rng():
        runtime = job.Runtime({key: SyntheticDialogues(key) for key in ("train", "dev")},
                              experiment=job.recipe(), data_identity={"kind": "synthetic"},
                              git_head="synthetic", synthetic=True)
        batch = next(iter(runtime.loader("train", epoch=1)))
        runtime.model.eval()
        with torch.no_grad():
            logits = runtime.model(**checked_input(batch, "cpu")).logits_ta
        return runtime, logits.clone()


def test_process_local_storage_and_order():
    torch.set_num_threads(1)
    before = training_rng_identity("cpu")
    left, a1 = fresh(a)
    right, b1 = fresh(b)
    again_right, b2 = fresh(b)
    again_left, a2 = fresh(a)
    assert before == training_rng_identity("cpu")
    assert torch.equal(a1, a2) and torch.equal(b1, b2)
    assert left.initialization == again_left.initialization
    assert right.initialization == again_right.initialization
    assert left.initialization["native"] == right.initialization["native"]
    objects = (left, right, again_right, again_left)
    storages = [p.untyped_storage().data_ptr() for rt in objects for p in rt.model.parameters()]
    assert len(storages) == len(set(storages))
    for attr in ("model", "optimizer", "selector", "curriculum", "history", "pairing", "initialization"):
        assert len({id(getattr(obj, attr)) for obj in objects}) == len(objects)
    for split in ("train", "dev"):
        assert len({id(obj.dataset(split)) for obj in objects}) == len(objects)
        assert len({obj.dataset(split)[0]["audio_features"].data_ptr() for obj in objects}) == len(objects)
    with torch.no_grad():
        next(left.model.parameters()).add_(1.)
    left.history.append({"fixture": True})
    left.selector.update(epoch=1, val_weighted_f1=.1, val_loss=1.)
    left._endpoint_rows = [{"fixture": True}]
    assert not right.history and right.selector.best is None and right._endpoint_rows is None
    assert not right.optimizer.state and not right.optimizer_steps
    assert _state_identity(right.model.state_dict()) == _state_identity(again_right.model.state_dict())


@pytest.mark.parametrize("job,other", [(a, b), (b, a)], ids=["A", "B"])
def test_reject_wrong_arm_schema_and_optimizer(job, other):
    own, _ = fresh(job)
    foreign, _ = fresh(other)
    with pytest.raises(ValueError):
        job.recipe(other.CONFIG)
    with pytest.raises(ValueError):
        job.Runtime({k: SyntheticDialogues(k) for k in ("train", "dev")}, experiment=other.recipe(),
                    data_identity={}, git_head="synthetic", synthetic=True)
    for target in (own.model, own.model.deployment()):
        for source in (foreign.model, foreign.model.deployment()):
            with pytest.raises(ValueError, match="identity"):
                target.load_state_dict(source.state_dict(), strict=True)
        forged = deepcopy(target.state_dict())
        forged["_extra_state"]["arm"] = other.ARM
        with pytest.raises(ValueError, match="identity"):
            target.load_state_dict(forged, strict=True)
    params = own.optimizer.param_groups[0]["params"]
    with pytest.raises(ValueError):
        params.append(params[0])
        own.check_optimizer()
    params.pop()
    with pytest.raises(ValueError):
        params[0] = next(foreign.model.parameters())
        own.check_optimizer()
    receipt = {**job.HOLD, "arm": job.ARM, "scope": "synthetic", "task": job.TASK, "batch_id": "unit",
               "experiment_date": "20261216", "source": {"head": "1" * 40},
               "tape": {"train": {"1": [{"valid_targets": 20}]}}}
    with pytest.raises(ValueError, match="identity"):
        verify_receipt(receipt, identity={"arm": other.ARM}, experiment={}, parameters=other.PARAMETERS)
    sha = json_identity(receipt)
    approval = {k: receipt[k] for k in ("task", "arm", "scope", "batch_id", "experiment_date")}
    approval.update(seed=100, approved=True, approved_head=receipt["source"]["head"], preflight_sha256=sha,
                    max_updates=1, max_targets=20, gpu_budget_seconds=1, disk_budget_bytes=1)
    assert validate_approval(json.dumps(approval).encode(), receipt, sha) == approval
    for change in ({"arm": other.ARM}, {"approved": 1}, {"gpu_budget_seconds": True}, {"max_updates": True},
                   {"scope": "formal"}, {"preflight_sha256": "f" * 64}, {"extra": 1}):
        with pytest.raises(ValueError):
            validate_approval(json.dumps({**approval, **change}).encode(), receipt, sha)
    for raw in (b'{"seed":100,"seed":100}', b'{"x":NaN}', b'{"x":Infinity}'):
        with pytest.raises(ValueError):
            validate_approval(raw, receipt, sha)
