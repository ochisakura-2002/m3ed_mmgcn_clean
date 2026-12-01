"""Exercise real gates, committed epochs and archive recovery on CPU."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import tarfile
from uuid import uuid4

import pytest
import torch

from scripts.runtime.multidag_cl_design003_p2.history import read_paired
from scripts.runtime.multidag_cl_design005_cie.runtime import PairingMismatch
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import AuditRuntime
from scripts.workflows.benchmarks import run_merc_design005_cie as cli
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock


DATE = "20261201"


def location(batch):
    args = cli.parse(["status", "--mode", "synthetic", "--date", DATE, "--batch-id", batch])
    return args, cli.locate(args)


def comparable(value):
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), list(value.shape), value.detach().cpu().numpy().tobytes())
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [comparable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def test_full_cli_recovery_and_verification():
    continuous, interrupted = ("cie_test_" + uuid4().hex[:12] for _ in range(2))

    def run(action, batch, *extra):
        mode = [] if action == "smoke" else ["--mode", "synthetic"]
        return cli.main([action, *mode, "--date", DATE, "--batch-id", batch, *extra])

    run("smoke", continuous, "--epochs", "2")
    cont_args, cont = location(continuous)
    assert cli.state_at(cont, cont_args)["phase"] == "PUBLISHED"
    run("smoke", interrupted, "--epochs", "2", "--pause-after", "1")
    args, paths = location(interrupted)
    assert cli.state_at(paths, args)["phase"] == "TRAINING_INTERRUPTED"
    with pytest.raises(ValueError, match="requires completed training"):
        run("resume-analysis", interrupted)
    with pytest.raises(ValueError, match="already exists"):
        run("smoke", interrupted)
    with batch_lock(paths.manifest_root / "owner.lock"):
        with pytest.raises((ValueError, OSError)):
            run("resume-training", interrupted)

    receipt_file = paths.manifest_root / "preflight.json"
    receipt = receipt_file.read_bytes()
    receipt_file.write_bytes(receipt + b" ")
    with pytest.raises(ValueError, match="preflight receipt"):
        run("resume-training", interrupted)
    receipt_file.write_bytes(receipt)

    state = cli.state_at(paths, args)
    other = {**state, "batch_id": "foreign"}
    runtime = cli.prepare("synthetic").runtime(other)
    committed = load_checkpoint(cli.run_dir(paths) / "checkpoints/last_model.pt", torch.device("cpu"))
    with pytest.raises(ValueError, match="identity mismatch"):
        runtime.validate_checkpoint(committed)
    with pytest.raises(RuntimeError, match="synthetic analysis interruption"):
        run("resume-training", interrupted, "--pause-analysis")
    run_dir = cli.run_dir(paths)
    before = sha256_file(run_dir / "result.json")
    assert cli.state_at(paths, args)["phase"] == "ANALYSIS_INTERRUPTED"
    with pytest.raises(ValueError, match="no interrupted CIE training"):
        run("resume-training", interrupted)
    run("resume-analysis", interrupted)
    assert sha256_file(run_dir / "result.json") == before
    assert cli.state_at(paths, args)["phase"] == "PUBLISHED"
    assert run("collect", interrupted) == 0
    with pytest.raises(ValueError, match="unpublished result"):
        run("resume-analysis", interrupted)

    left, right = [load_checkpoint(cli.run_dir(p) / "checkpoints/last_model.pt", torch.device("cpu"))
                   for p in (cont, paths)]
    for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "selector", "batch_pairing"):
        assert comparable(left[key]) == comparable(right[key]), key
    scores = [json.loads((cli.run_dir(p) / "result.json").read_text(encoding="utf-8")) for p in (cont, paths)]
    for endpoint in ("Best", "E30"):
        assert scores[0][endpoint] == scores[1][endpoint]
    redraw = paths.analysis_root / "redraw"
    assert cli.main(["verify", str(cli.archived(paths)), "--redraw-dir", str(redraw)]) == 0
    assert len(list((redraw / "figures").glob("*.png"))) == 6
    assert len(list((redraw / "figures").glob("*.svg"))) == 6
    copy = paths.analysis_root / "tampered.tar.gz"
    with tarfile.open(cli.archived(paths), "r:gz") as original, tarfile.open(copy, "w:gz") as altered:
        for member in original.getmembers():
            data = original.extractfile(member).read()
            if member.name == "tables/predictions.csv":
                data += b"changed"
                member.size = len(data)
            altered.addfile(member, BytesIO(data))
    with pytest.raises(ValueError, match="member SHA"):
        cli.main(["verify", str(copy)])


def test_cli_recipe_bad_arguments_and_update_rng_guard():
    assert cli.recipe()["total_updates"] == 210
    assert cli.recipe()["dropout"] == .4
    assert cli.main(["plan"]) == 0
    assert cli.main(["source-manifest"]) == 0
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["--help"])
    assert help_exit.value.code == 0
    with pytest.raises(SystemExit):
        cli.parse(["run", "--mode", "test", "--date", DATE, "--batch-id", "not_allowed"])
    with pytest.raises(SystemExit):
        cli.parse(["smoke", "--date", DATE, "--batch-id", "wrong_epochs", "--epochs", "30"])
    with pytest.raises(SystemExit):
        cli.parse(["run"])
    with pytest.raises(ValueError, match="approved Ubuntu HEAD"):
        cli.main(["run", "--date", DATE, "--batch-id", "wrong_head", "--approved-head", "0" * 40])
    prepared = cli.prepare("synthetic")
    state = {"mode": "synthetic", "batch_id": "rng_check", "experiment_date": DATE, "identity_sha256": "synthetic"}
    runtime = prepared.runtime(state)
    batch = next(iter(AuditRuntime.loader(runtime, "train", epoch=1)))
    runtime.rng_chain = [["mismatch", "mismatch", []]]
    before = deepcopy(runtime.model.state_dict())
    with pytest.raises(PairingMismatch, match="before the optimizer step"):
        runtime.train_step(batch)
    assert runtime.optimizer_steps == 0 and not runtime.optimizer.state
    assert comparable(runtime.model.state_dict()) == comparable(before)


def test_history_fixture_exercises_archive_reader_and_fails_closed():
    sandbox = cli.ROOT / "tmp/design005_cie/history_fixture" / uuid4().hex
    sandbox.mkdir(parents=True)
    fixture = sandbox / "synthetic.tar.gz"
    raw = json.dumps({**cli.HOLD, "schema": "synthetic_fixture", "status": "PASS"}).encode("utf-8")
    with tarfile.open(fixture, "w:gz") as archive:
        member = tarfile.TarInfo("analysis_bundle_manifest.json")
        member.size = len(raw)
        archive.addfile(member, BytesIO(raw))
    paths = {"seed100": sandbox / "seed100_missing.tar.gz", "paired": sandbox / "paired_missing.tar.gz",
             "fusion": sandbox / "fusion_missing.tar.gz"}
    receipt, paired, original = cli.history_check(paths)
    assert receipt["status"] == "REMOTE_REQUIRED"
    assert paired is original is None
    with pytest.raises(FileNotFoundError, match="missing certified P"):
        cli.history_check(paths, required=True)
    with pytest.raises(ValueError, match="outer SHA"):
        read_paired(fixture)
    with pytest.raises(ValueError, match="manifest schema"):
        read_paired(fixture, expected_sha=sha256(fixture.read_bytes()).hexdigest())


def test_first_screen_thresholds():
    from scripts.analysis.models.multidag_cl.design005_cie_analysis import first_screen

    for correct, score, expected in ((696, .71, True), (695, .71, False),
                                     (695, .710916268969, True), (694, .72, False)):
        actual = first_screen({"correct": correct, "weighted_f1": score, "valid_target_count": 980})
        assert actual["positive_best_signal"] is expected
        assert actual["status"] == "RESEARCH_REVIEW_REQUIRED" and not actual["next_training_authorized"]
