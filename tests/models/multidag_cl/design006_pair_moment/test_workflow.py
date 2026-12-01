from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import tarfile
from uuid import uuid4

import pytest
import torch

from scripts.analysis.models.multidag_cl.design006_pair_moment_analysis import (
    ARM, PRODUCT, add_comparisons, collect_history, first_screen,
)
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint
from scripts.runtime.multidag_cl_design003_p2.history import F0, read_paired
from scripts.runtime.multidag_cl_design006_pair_moment.preflight import active_causality
from scripts.runtime.multidag_cl_design006_pair_moment.runtime import IdentityMismatch
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime
from scripts.workflows.benchmarks import run_merc_design006_pair_moment as cli
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock


DATE = "20261201"


def comparable(value):
    if isinstance(value, torch.Tensor):
        return str(value.dtype), list(value.shape), value.detach().cpu().numpy().tobytes()
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [comparable(v) for v in value]
    return value.tolist() if hasattr(value, "tolist") else value


def invoke(action, batch, *extra):
    mode = [] if action == "smoke" else ["--mode", "synthetic"]
    return cli.main([action, *mode, "--date", DATE, "--batch-id", batch, *extra])


def paths_for(batch):
    args = cli.parse(["status", "--mode", "synthetic", "--date", DATE, "--batch-id", batch])
    return args, cli.locate(args)


def test_actual_workflow_and_exact_recovery():
    continuous, interrupted = ["pm_accept_" + uuid4().hex[:12] for _ in range(2)]
    invoke("smoke", continuous, "--epochs", "2")
    cargs, cpaths = paths_for(continuous)
    assert cli.state_at(cpaths, cargs)["phase"] == "PUBLISHED"
    invoke("smoke", interrupted, "--epochs", "2", "--pause-after", "1")
    iargs, ipaths = paths_for(interrupted)
    state = cli.state_at(ipaths, iargs)
    assert state["phase"] == "TRAINING_INTERRUPTED"
    with pytest.raises(ValueError, match="cannot run"):
        invoke("resume-analysis", interrupted)
    with pytest.raises(ValueError, match="already exists"):
        invoke("smoke", interrupted)
    with batch_lock(ipaths.manifest_root / "owner.lock"):
        with pytest.raises((ValueError, OSError)):
            invoke("resume-training", interrupted)

    receipt = ipaths.manifest_root / "preflight.json"
    old = receipt.read_bytes()
    receipt.write_bytes(old + b" ")
    with pytest.raises(ValueError, match="preflight receipt"):
        invoke("resume-training", interrupted)
    receipt.write_bytes(old)
    assert json.loads(old)["optimizer_updates"] == 0
    run = cli.run_dir(ipaths)
    foreign = cli.prepare("synthetic").runtime({**state, "batch_id": "foreign"})
    checkpoint = load_checkpoint(run / "checkpoints/last_model.pt", torch.device("cpu"))
    with pytest.raises(ValueError, match="identity mismatch"):
        foreign.validate_checkpoint(checkpoint)
    with pytest.raises(RuntimeError, match="synthetic analysis interruption"):
        invoke("resume-training", interrupted, "--pause-analysis")
    assert cli.state_at(ipaths, iargs)["phase"] == "ANALYSIS_INTERRUPTED"
    with pytest.raises(ValueError, match="cannot run"):
        invoke("resume-training", interrupted)
    result = sha256_file(run / "result.json")
    invoke("resume-analysis", interrupted)
    assert sha256_file(run / "result.json") == result
    assert cli.state_at(ipaths, iargs)["phase"] == "PUBLISHED"
    assert invoke("status", interrupted) == invoke("collect", interrupted) == 0

    def last(path):
        return load_checkpoint(cli.run_dir(path) / "checkpoints/last_model.pt", torch.device("cpu"))

    left, right = last(cpaths), last(ipaths)
    for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "selector", "batch_pairing"):
        assert comparable(left[key]) == comparable(right[key]), key
    outcomes = [json.loads((cli.run_dir(p) / "result.json").read_bytes()) for p in (cpaths, ipaths)]
    assert all(outcomes[0][endpoint] == outcomes[1][endpoint] for endpoint in ("Best", "E30"))
    prepared = cli.prepare("synthetic")
    exercise_comparison_schema(outcomes[1], prepared)
    runtime = prepared.runtime(state)
    runtime.model.load_state_dict(right["model_state_dict"])
    assert active_causality(runtime)["active_history"]
    with pytest.raises(ValueError, match="another batch"):
        cli.verify_publication(cpaths, cli.state_at(ipaths, iargs))

    good, altered = cli.archived(ipaths), ipaths.analysis_root / "tampered.tar.gz"
    redraw = ipaths.analysis_root / "redraw"
    assert cli.main(["verify", str(good), "--redraw-dir", str(redraw)]) == 0
    assert len(list((redraw / "figures").glob("*.png"))) == len(list((redraw / "figures").glob("*.svg"))) == 6
    with tarfile.open(good, "r:gz") as original, tarfile.open(altered, "x:gz") as modified:
        for member in original.getmembers():
            data = original.extractfile(member).read()
            if member.name == "tables/predictions.csv":
                data += b"changed"
                member.size = len(data)
            modified.addfile(member, BytesIO(data))
    with pytest.raises(ValueError, match="member SHA"):
        cli.main(["verify", str(altered)])


def exercise_comparison_schema(result, prepared):
    """Use synthetic endpoints in the production P/F0 comparison schema."""
    expected = prepared.entries["dev"]
    turns = [row for sample in prepared.datasets["dev"] for row in dialogue_history(sample)]
    tables, observations, points = defaultdict(list), {}, {}
    for label, epoch in (("Best", result["best_epoch"]), ("E30", result["endpoint_epoch"])):
        report = result[label]
        points[label] = {**report, "epoch": epoch}
        observations[ARM, label] = _collect_endpoint(tables, ARM, label, report, report["metrics"], expected, turns, epoch)
    trajectory = [{"epoch": row["epoch"], "population": "Dev", **row["dev"]} for row in result["history"]]
    fixture = {"references": {PRODUCT: {**points, "trajectory": trajectory},
                              F0: {**points, "trajectory": trajectory,
                                   "E30": {k: points["E30"][k] for k in ("epoch", "metrics")}}}}
    collect_history(tables, observations, {}, fixture, expected, turns)
    add_comparisons(tables, observations, expected)
    assert len(tables["paired_bootstrap"]) == 21
    assert all(row["delta"] == row["lower_95"] == row["upper_95"] == 0. for row in tables["paired_bootstrap"])
    assert {(r["control"], r["endpoint"]) for r in tables["paired_bootstrap"]} == {
        (PRODUCT, "Best"), (PRODUCT, "E30"), (F0, "Best")}
    assert any(r["arm"] == F0 and r["endpoint"] == "E30" and r["predictions_status"] == "NA"
               for r in tables["historical_endpoints"])


def test_identity_and_fail_closed_history_fixture():
    torch.set_num_threads(1)
    recipe = cli.recipe()
    assert recipe["epochs"] == 30 and recipe["total_updates"] == 210
    assert recipe["training"]["foreach"] is False and recipe["dropout"] == .4
    assert cli.main(["plan"]) == cli.main(["source-manifest"]) == 0
    with pytest.raises(SystemExit, match="0"):
        cli.parse(["--help"])
    with pytest.raises(SystemExit, match="2"):
        cli.parse(["run", "--mode", "test", "--date", DATE, "--batch-id", "not_allowed"])
    with pytest.raises(ValueError, match="approved Ubuntu HEAD"):
        cli.main(["run", "--date", DATE, "--batch-id", "wrong_head", "--approved-head", "0" * 40])
    fixture_root = cli.ROOT / cli.LOCAL / "fixtures" / uuid4().hex
    fixture_root.mkdir(parents=True)
    paths = {name: fixture_root / f"{name}.tar.gz" for name in ("paired", "seed100", "fusion")}
    status, paired, original = cli.history_check(paths)
    assert status["status"] == "REMOTE_REQUIRED" and paired is original is None
    with pytest.raises(FileNotFoundError, match="missing certified P"):
        cli.history_check(paths, formal=True)
    payload = {**cli.HOLD, "files": {"batch_state.json": "0" * 64}, "status": "PASS",
               "schema": "deep_integrated_003_paired_analysis_v1"}
    with tarfile.open(paths["paired"], "x:gz") as package:
        for name, data in (("analysis_bundle_manifest.json", json.dumps(payload).encode()), ("batch_state.json", b"{}")):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            package.addfile(member, BytesIO(data))
    with pytest.raises(ValueError, match="historical archive SHA"):
        cli.history_check(paths)
    with pytest.raises(ValueError, match="outer SHA"):
        read_paired(paths["paired"])
    with pytest.raises(ValueError, match="member SHA"):
        read_paired(paths["paired"], expected_sha=sha256(paths["paired"].read_bytes()).hexdigest())

    prepared = cli.prepare("synthetic")
    runtime = prepared.runtime({"mode": "synthetic", "identity_sha256": "synthetic", "batch_id": "rng_fixture",
                                "experiment_date": DATE})
    runtime.first_update_signature = ["incorrect"]
    batch = next(iter(AuditRuntime.loader(runtime, "train", epoch=1)))
    before = comparable(runtime.model.state_dict())
    with pytest.raises(IdentityMismatch, match="before optimizer step"):
        runtime.train_step(batch)
    assert runtime.optimizer_steps == 0 and not runtime.optimizer.state
    assert comparable(runtime.model.state_dict()) == before
    reference = {"valid_target_count": 980, "correct": 695, "weighted_f1": .705916268969}
    for correct, f1, expected in ((696, .71, True), (695, .71, False), (695, .711, True), (694, .72, False)):
        outcome = first_screen({**reference, "correct": correct, "weighted_f1": f1}, reference)
        assert outcome["positive_best_signal"] is expected and not outcome["next_training_authorized"]
