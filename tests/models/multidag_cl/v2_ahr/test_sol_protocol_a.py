from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch

from scripts.analysis.models.multidag_cl import v2_ahr_protocol_a as analysis
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import prepare
from scripts.runtime.multidag_cl_v2_ahr.reference import digest
from scripts.runtime.multidag_cl_v2_ahr.v100 import ARMS, jobs, models_for, observe_native, prefixes, score_paths, stress, synthetic_checkpoint
from scripts.workflows.benchmarks import run_merc_ahr_protocol_a as cli


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def options(batch, action, arm=None, *, synthetic=True, extra=()):
    args = [action, "--experiment-date", "20261212", "--batch-id", batch]
    if arm is not None:
        args.extend(("--arm", arm))
    if synthetic:
        args.append("--synthetic")
    return cli.arguments([*args, *extra])


def test_real_default_deny_and_arm_specific_approval(monkeypatch):
    batch = "sol_" + uuid4().hex[:10]
    args = options(batch, "preflight", "AHR", synthetic=False)
    def unexpected(*a, **kw):
        pytest.fail("unauthorized action reached the asset preparation layer")
    monkeypatch.setattr(cli, "prepare", unexpected)
    with pytest.raises(ValueError, match="independent"):
        cli.execute(args)
    args.approved_head = "b" * 40
    args.target_receipt_sha, args.arm_gpu_seconds, args.batch_gpu_seconds = "c" * 64, 7200, 12000
    plan = cli.plan(args)
    doc = {"schema": "ahr_external_approval_v2", "task": cli.TASK, "action": args.action,
           "head": args.approved_head, "plan_sha": json_identity(plan), "batch": args.batch_id,
           "date": args.experiment_date, "arm": args.arm, "seed": 100, "scope": plan["scope"],
           "preflight_sha": None, "result_sha": None, "journal_sha": None, "target_receipt_sha": args.target_receipt_sha,
           "accept_raw_warning": False, "arm_gpu_seconds": 7200, "batch_gpu_seconds": 12000,
           "best_sha": None, "data_sha": None, **HOLD}
    args.approval_file = Path("tmp/MERC-AHR-SOL-001") / (batch + "_synthetic_approval.json")
    args.approval_file.parent.mkdir(parents=True, exist_ok=True)
    args.approval_file.write_bytes(analysis.encode(doc))
    args.approval_sha = digest(args.approval_file.read_bytes())
    assert cli.approve(args, plan) == args.approval_sha
    args.arm = "SKIP"
    with pytest.raises(ValueError, match="does not bind"):
        cli.execute(args)


def test_isolation_paused_epoch_analysis_recovery_and_roundtrip(monkeypatch):
    batch = "sol_" + uuid4().hex[:10]
    arm = "LOCAL"
    statuses = cli.execute(options(batch, "status"))["arms"]
    assert all(v["status"] == "ABSENT" for v in statuses.values())
    plans = cli.execute(options(batch, "plan"))["plan"]
    assert len({p["config_sha"] for p in plans["arms"].values()}) == 3
    assert len({p["run"] for p in plans["arms"].values()}) == 3
    ahr = cli.execute(options(batch, "preflight", "AHR"))
    local = cli.execute(options(batch, "preflight", arm))
    skip = cli.execute(options(batch, "preflight", "SKIP"))
    with pytest.raises(ValueError, match="SHA256"):
        cli.execute(options(batch, "run", arm, extra=("--preflight-sha", skip["preflight_sha"])))
    receipt = ("--preflight-sha", local["preflight_sha"])
    paused = cli.execute(options(batch, "run", arm, extra=(*receipt, "--stop-after", "1")))
    assert paused["status"] == "PAUSED" and paused["executed"] == paused["completed"] == 2
    with pytest.raises(ValueError, match="SHA256"):
        cli.execute(options(batch, "resume-training", arm, extra=(*receipt, "--journal-sha", "0" * 64)))
    result = cli.execute(options(batch, "resume-training", arm,
                                extra=(*receipt, "--journal-sha", paused["journal_sha"])))
    assert result["completed"] == result["executed"] == 6 and result["rollbacks"] == [0]
    assert result["status"] == "TRAINING_COMMITTED"
    with pytest.raises(ValueError, match="collision"):
        cli.execute(options(batch, "run", arm, extra=receipt))
    replay = (*receipt, "--result-sha", result["result_sha"])
    build = analysis.build
    def publication_fault(*args, **kwargs):
        raise OSError("fixture failure before publishing")
    monkeypatch.setattr(analysis, "build", publication_fault)
    with pytest.raises(OSError, match="fixture failure"):
        cli.execute(options(batch, "analyze", arm, extra=replay))
    assert cli.execute(options(batch, "status"))["arms"][arm]["status"] == "ANALYSIS_FAILED"
    monkeypatch.setattr(analysis, "build", build)
    published = cli.execute(options(batch, "resume-analysis", arm, extra=replay))
    assert published["analysis_updates"] == 0
    for action in ("collect", "verify"):
        checked = cli.execute(options(batch, action, arm, extra=replay))
        assert checked["sha"] == published["archive_sha"]
    states = cli.execute(options(batch, "status"))["arms"]
    assert states["AHR"] == ahr and states["SKIP"] == skip


def test_shared_initialization_and_independent_optimizer():
    batch = "sol_isolation"
    initialized, ids, tapes, signatures, runtimes = [], [], [], [], []
    for arm in ARMS[1:]:
        args = options(batch, "plan", arm)
        bind = {"synthetic_only": True, "config": cli.config(arm), "head": cli.HEAD}
        runtime, tape, cert = prepare(bind, args, verify_weights=False)
        initialized.append(runtime.initialization)
        ids += [id(p) for p in runtime.model.parameters()]
        tapes.append(tape)
        signatures.append(cert["first_shape_probe"])
        runtimes.append(runtime)
    assert initialized[0] == initialized[1] == initialized[2]
    assert tapes[0] == tapes[1] == tapes[2] and signatures[0] == signatures[1] == signatures[2]
    assert len(set(ids)) == len(ids)
    before = deepcopy(runtimes[1].model.state_dict())
    runtimes[0].train_step(next(iter(runtimes[0].loader("train"))))
    assert all(torch.equal(before[k], p) for k, p in runtimes[1].model.named_parameters())
    assert not runtimes[1].optimizer.state and not runtimes[2].optimizer.state


def test_native_gpu_entry_functions_rehearsed_on_cpu():
    device = torch.device("cpu")
    checkpoint, receipt = synthetic_checkpoint()
    assert receipt["optimizer_updates"] == 1 and len(receipt["serialized_sha256"]) == 64
    interfaces, _ = models_for(device, checkpoint)
    regular = jobs(device)
    assert sum(1 for name in ("dev1", "dev2") for _ in prefixes(regular[name])) == 50
    short = fixture(device, lengths=(1, 2, 3))[0]
    for arm, (dense, online) in interfaces.items():
        paths = observe_native(dense, online, short)
        rows = score_paths(paths)
        assert set(rows) == {"scan", "step", "fixed_x"} and all(r["argmax_flips"] == 0 for r in rows.values())
        assert all(v["normalized"]["outside"] == 0 for v in stress(online, n=16).values())
        if arm == "LOCAL":
            assert not paths["dense"]["increment"].any()
    paths = observe_native(*interfaces["AHR"], short)
    paths["step"]["normalized"] = paths["step"]["normalized"].clone()
    paths["step"]["normalized"][0, 0, 0, 0] += .1
    assert "normalized_0" in score_paths(paths)["step"]["blockers"]


def test_ordered_pairing_and_local_analysis_semantics():
    def row(i, label, top):
        z = np.eye(6)[top]
        return {"dialogue_id": f"d{i//2}", "utterance_id": f"u{i}", "speaker": 0, "position": i % 2,
                "true_label": label, "predicted_label": top, "logits": z.tolist(),
                "probabilities": (np.exp(z) / np.exp(z).sum()).tolist()}
    before = [row(i, i % 6, (i + 1) % 6) for i in range(4)]
    after = [row(i, i % 6, i % 6) for i in range(4)]
    result = analysis.compare_population(before, after)
    overall = next(item for item in result["groups"] if item["group"] == "all")
    assert overall["repair"] == 4 and overall["damage"] == 0
    assert {"SHIFT", "NO_SAME_SPEAKER"} == {v["value"] for v in result["groups"] if v["group"] == "shift"}
    with pytest.raises(ValueError, match="paired Dev population"):
        analysis.compare_population(before, list(reversed(after)))
    old = {k: [r["logits"] for r in before] for k in ("00", "01", "10", "11")}
    new = {k: [r["logits"] for r in after] for k in old}
    summary = analysis.analyze_views([r["true_label"] for r in before], old, new, new["11"])
    assert summary["ACC"]["Delta_C"] == 100 and summary["ACC"]["Delta_H"] == 0
    assert summary["interaction"]["rms"] == 0


@pytest.mark.parametrize("correct,wf,status", [
    (705, .7109162689688828, "STRONG_GO"),
    (700, .7109162689688828, "GO"),
    (699, .713, "REVIEW"),
    (700, .7059162689688828, "REVIEW"),
    (695, .7109162689688828, "REVIEW"),
    (695, .7108, "STOP"),
    (704, .7058, "STOP"),
])
def test_frozen_gate_and_control_roles(correct, wf, status):
    assert analysis.scientific_gate("AHR", correct, 980, wf) == status
    for arm in ("SKIP", "LOCAL"):
        assert analysis.scientific_gate(arm, correct, 980, wf) == "SCIENTIFIC_CONTROL"
