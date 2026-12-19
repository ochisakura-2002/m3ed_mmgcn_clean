import json
from copy import deepcopy
from math import exp, log
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl import r3_screen as analysis
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_e1 import runtime as native_runtime
from scripts.runtime.multidag_cl_e1.runtime import _state_identity, train_arm
from scripts.runtime.multidag_cl_fusion.runtime import state_digest
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.runtime.multidag_cl_r3_screen import evidence
from scripts.runtime.multidag_cl_r3_screen.evidence import BlockedUpdate, Journal, paired_chain
from scripts.runtime.multidag_cl_r3_screen.runtime import ALPHA, SEED, add_full, rng_digest, update_ema
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_r03.objective import same_predecessors
from scripts.runtime.multidag_cl_v2_r03_bce.qualification import independent_support
from scripts.runtime.multidag_cl_v2_r03_bce.runtime import add_objective
from scripts.workflows.benchmarks import run_merc_r3_screen as cli
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock

REPORT_ARMS = ("l0", "ema", "full", "base")
ENDPOINTS = ("Best", "E30")
DEV_DIALOGUES = (((0, 0), (1, 1)), ((0, 1), (1, 2), (0, 3)), ((0, 2), (1, 3)))
DEV_POPULATION = [
    (f"synthetic_dev_{d}", f"synthetic_dev_{d}_{p}", speaker, p, gold)
    for d, turns in enumerate(DEV_DIALOGUES) for p, (speaker, gold) in enumerate(turns)
]
EPOCHS, UPDATES_PER_EPOCH = 2, 2
FIGURES = ("accuracy", "weighted_f1", "loss", "training_objective", "paired_migration", "reliability")


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def design(tmp_path, monkeypatch):
    path = tmp_path / "DESIGN.md"
    path.write_text("synthetic fixture, no historical assets\n", encoding="utf-8")
    sha = sha256_file(path)
    monkeypatch.setattr(evidence, "DESIGN_SHA", sha)
    monkeypatch.setattr(analysis, "DESIGN_SHA", sha)
    return path


def test_full_base_population_denominator_and_empty_graph(design):
    prepared = evidence.prepare(True, design)
    model = prepared.runtime("full").model.eval()
    inputs, labels = fixture(torch.device("cpu"), lengths=(6, 4, 1))
    speakers = inputs["speaker_ids_int"]
    speakers[0, :6] = torch.tensor([0, 1, 0, 0, 1, 1])
    speakers[1, :4] = 4
    output = model(**inputs)
    expected = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]]).bool()
    assert torch.equal(output.mask & same_predecessors(output, speakers), expected)
    assert torch.equal(independent_support(output, speakers), expected)
    rng = rng_digest("cpu")
    for fn in (add_full, add_objective):
        l0 = output.logits_ta.sum() * 0
        losses = {"objective": l0}
        assert fn(losses, model, output, speakers, labels, torch.zeros_like(expected), 11) is None
        assert losses["objective"] is l0
        result = fn(losses, model, output, speakers, labels, output.mask, 11)
        assert len(result.labels) == 7
        torch.testing.assert_close(losses["reference_ce"], result.ce.sum() / 11, rtol=0, atol=0)
        assert not torch.isclose(losses["reference_ce"], result.ce.mean())
    assert rng_digest("cpu") == rng


def test_ema_first_copy_and_half_life():
    model = torch.nn.Linear(1, 1).requires_grad_(False)
    shadow = deepcopy(model)
    model.weight.fill_(2)
    update_ema(shadow, model, 0)
    assert torch.equal(model.weight, shadow.weight)
    assert model.weight.data_ptr() != shadow.weight.data_ptr()
    model.weight.fill_(4)
    for i in range(1, 8):
        update_ema(shadow, model, i)
        torch.testing.assert_close(shadow.weight, torch.tensor([[4 - 2 * ALPHA ** i]]))
    torch.testing.assert_close(shadow.weight, torch.tensor([[3.0]]))


def test_complete_l0_raw_trajectory_matches_native(tmp_path, design):
    p = evidence.prepare(True, design)
    b = p.binding

    def capture(runtime, directory):
        steps, epochs = [], []
        parameters = dict(runtime.model.named_parameters())
        initial = (_state_identity(runtime.model.state_dict()), rng_digest(runtime.device),
                   runtime.audit_sampler(epochs=EPOCHS))
        train_step, save_epoch = runtime.train_step, runtime.save_epoch

        def observed_step(batch):
            logits, masks = [], []

            def classifier(module, inputs, output):
                if module.training:
                    logits.append(output.detach().clone())

            def dropout(module, inputs, output):
                if module.training:
                    masks.append(output.detach().clone())

            with runtime.model.classifier.register_forward_hook(classifier), \
                    runtime.model.classifier[4].register_forward_hook(dropout):
                row = train_step(batch)
            assert len(logits) == len(masks) == 1
            if getattr(runtime, "ema_updates", 0) == 1:
                assert _state_identity(runtime.model.state_dict()) == _state_identity(runtime.ema.state_dict())
            steps.append({"model": _state_identity(runtime.model.state_dict()),
                          "optimizer": deepcopy(runtime.optimizer.state_dict()),
                          "gradients": state_digest({name: value.grad for name, value in parameters.items()}),
                          "rng": rng_digest(runtime.device), "logits": logits, "dropout_output": masks,
                          "batch": json_identity(list(zip(batch["dialogue_ids"], batch["utterance_ids"]))),
                          "row": {k: v for k, v in row.items()
                                  if k not in {"update_seconds", "batch_sha256", "ema_seconds", "ema_updates"}}})
            return row

        def observed_epoch(directory, **kwargs):
            improved = save_epoch(directory, **kwargs)
            last = load_checkpoint(directory / "last_model.pt", torch.device("cpu"))
            epochs.append({"epoch": last["epoch"], "steps": last["optimizer_steps"],
                           "model": _state_identity(last["model_state_dict"]),
                           "optimizer": last["optimizer_state_dict"], "selector": last["selector"],
                           "best": _state_identity(last["best_checkpoint"]["model_state_dict"]),
                           "rng": evidence.saved_rng_digest(last["rng_state"]), "pairing": last["batch_pairing"],
                           "fit": last["history"][-1]["fit"], "dev": last["history"][-1]["dev"]})
            return improved

        runtime.train_step, runtime.save_epoch = observed_step, observed_epoch
        result = train_arm(runtime, directory, epochs=EPOCHS)
        assert runtime.optimizer_steps == result["optimizer_steps"] == len(steps) == EPOCHS * UPDATES_PER_EPOCH
        return initial, steps, epochs, {tag: result[tag] for tag in ENDPOINTS}

    native = PairedRuntime(PRODUCT, p.datasets, seed=SEED, experiment={"seed": SEED},
                           data_identity=b["data_identity"], git_head=b["head"], synthetic=True,
                           tape=p.receipt["tape"])
    expected = capture(native, tmp_path / "native")
    enabled = p.runtime("l0")
    actual = capture(enabled, tmp_path / "ema_enabled")
    assert enabled.ema_updates == EPOCHS * UPDATES_PER_EPOCH
    _equal(expected, actual)
    assert actual[0][2] == p.receipt["tape"]
    assert [step["batch"] for step in actual[1]] == [row["sha256"] for epoch in
            actual[0][2]["train"].values() for row in epoch]


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for left, right in zip(a, b):
            _equal(left, right)
    else:
        assert a == b


def assert_population_and_metrics(results, summary):
    assert set(results) == set(summary["endpoints"]) == set(REPORT_ARMS)
    count = 0
    for arm in REPORT_ARMS:
        for endpoint in ENDPOINTS:
            rows = results[arm][endpoint]["predictions"]
            panel = summary["endpoints"][arm][endpoint]
            columns = ("dialogue_id", "utterance_id", "speaker", "position", "true_label")
            assert [tuple(row[k] for k in columns) for row in rows] == DEV_POPULATION
            matrix = [[0] * 6 for _ in range(6)]
            nll = 0.0
            for row in rows:
                logits = row["logits"]
                assert len(logits) == 6
                weights = [exp(value - max(logits)) for value in logits]
                probabilities = [weight / sum(weights) for weight in weights]
                prediction = max(range(6), key=logits.__getitem__)
                assert row["predicted_label"] == prediction
                assert row["probabilities"] == pytest.approx(probabilities, abs=1e-7)
                matrix[row["true_label"]][prediction] += 1
                nll -= log(probabilities[row["true_label"]])
            assert panel["confusion_matrix"] == matrix
            assert panel["metrics"]["nll"] == pytest.approx(nll / len(rows))
            assert panel["metrics"]["accuracy"] == pytest.approx(sum(matrix[i][i] for i in range(6)) / len(rows))
            for i, row in enumerate(panel["per_class"]):
                support = sum(matrix[i])
                predicted = sum(line[i] for line in matrix)
                hit = matrix[i][i]
                assert (row["label_id"], row["support"]) == (i, support)
                assert row["precision"] == pytest.approx(hit / predicted if predicted else 0)
                assert row["recall"] == pytest.approx(hit / support if support else 0)
                assert row["f1"] == pytest.approx(2 * hit / (support + predicted) if support + predicted else 0)
                assert panel["confusion_normalized"][i] == pytest.approx(
                    [v / support if support else 0 for v in matrix[i]])
            count += len(rows)
    assert count == len(REPORT_ARMS) * len(ENDPOINTS) * sum(map(len, DEV_DIALOGUES))
    return count


def batch_flags(tmp_path, design, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    scratch = tmp_path / "tmp" / "r3_screen_batch"
    flags = ["--date", "20261218", "--synthetic-dir", str(scratch)]
    design_flag = ["--design", str(design)]
    return scratch, flags, design_flag


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "formal_gate_only"])
def test_design_outside_repository_is_rejected(tmp_path, design, monkeypatch, synthetic):
    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.setattr(cli, "ROOT", repo)
    monkeypatch.setattr(cli, "FORMAL_ROOT", tmp_path)
    monkeypatch.setattr(cli, "formal_guard", lambda *_: "outer environment gate simulated on CPU")

    def unexpected_prepare(*args, **kwargs):
        pytest.fail("out-of-repository DESIGN must be rejected before input preparation")

    monkeypatch.setattr(cli, "prepare", unexpected_prepare)
    flags = ["--date", "20261218", "--design", str(design)]
    if synthetic:
        flags.extend(["--synthetic-dir", str(repo / "tmp/r3_screen_batch")])
    with pytest.raises(ValueError, match="path escapes scope"):
        cli.main(["preflight", *flags])


def test_in_repository_design_still_requires_sha(tmp_path, design, monkeypatch):
    changed = tmp_path / "wrong_design.md"
    changed.write_bytes(design.read_bytes() + b"\nchanged\n")
    _, flags, design_flag = batch_flags(tmp_path, changed, monkeypatch)
    with pytest.raises(ValueError, match="DESIGN.md SHA256 differs"):
        cli.main(["preflight", *flags, *design_flag])
    assert cli.main(["status", *flags])["phase"] == "PREFLIGHT_BLOCKED"


def zero_run_paths(scratch):
    base = scratch / "20261218" / cli.GROUP
    return (base / "runs" / f"l0_s2026_{cli.BATCH}",
            base / "manifests/batches" / cli.BATCH / "l0_updates.json")


def interrupt_native_identity_write(monkeypatch, flags, design_flag, footprint):
    write_identity = native_runtime.write_json_atomic

    def interrupt(path, identity):
        assert path.name == "run_identity.json" and path.parent.is_dir()
        if footprint == "temporary_identity":
            path.with_suffix(".json.tmp").write_bytes(b'{"partial":')
        elif footprint == "published_identity":
            write_identity(path, identity)
        raise OSError("injected interruption at native identity publication")

    with monkeypatch.context() as fault:
        fault.setattr(native_runtime, "write_json_atomic", interrupt)
        with pytest.raises(OSError, match="injected interruption"):
            cli.main(["run", *flags, *design_flag])


@pytest.mark.parametrize("footprint", ["no_run", "empty_run", "temporary_identity", "published_identity"])
def test_resume_zero_update_uses_native_training(tmp_path, design, monkeypatch, footprint):
    scratch, flags, design_flag = batch_flags(tmp_path, design, monkeypatch)
    ready = cli.main(["preflight", *flags, *design_flag])
    assert (ready["phase"], ready["applied_total"]) == ("PREFLIGHT_READY", 0)
    run, ledger = zero_run_paths(scratch)
    assert not run.exists() and not ledger.exists()
    if footprint != "no_run":
        interrupt_native_identity_write(monkeypatch, flags, design_flag, footprint)
        assert run.is_dir() and not (run / "checkpoints/last_model.pt").exists()
        zero = json.loads(ledger.read_bytes())
        assert (zero["phase"], zero["intent"], zero["rows"], zero["commits"]) == ("ZERO", None, [], [])
        stopped = cli.main(["status", *flags])
        assert (stopped["phase"], stopped["applied_total"]) == ("STOPPED", 0)

    complete = cli.main(["resume", *flags, *design_flag])
    assert (complete["phase"], complete["applied_total"]) == ("COMPLETE", 12)
    committed = json.loads(ledger.read_bytes())
    assert [row["step"] for row in committed["rows"]] == [1, 2, 3, 4]
    assert [(row["epoch"], row["step"]) for row in committed["commits"]] == [(1, 2), (2, 4)]
    assert (run / "run_identity.json").is_file()
    assert not (run / "run_identity.json.tmp").exists()
    ledger_bytes = ledger.read_bytes()
    assert cli.main(["resume", *flags, *design_flag])["applied_total"] == 12
    assert ledger.read_bytes() == ledger_bytes


@pytest.mark.parametrize("fault", ["unknown_model_state", "bad_identity", "unowned_run"])
def test_uncertain_zero_update_run_is_blocked(tmp_path, design, monkeypatch, fault):
    scratch, flags, design_flag = batch_flags(tmp_path, design, monkeypatch)
    cli.main(["preflight", *flags, *design_flag])
    run, ledger = zero_run_paths(scratch)
    if fault == "unowned_run":
        # Simulate an existing run without its owner or a durable ZERO ledger.
        run.mkdir(parents=True)
        assert not ledger.exists()
    else:
        interrupt_native_identity_write(monkeypatch, flags, design_flag, "published_identity")
        if fault == "unknown_model_state":
            checkpoint = run / "checkpoints" / "best_model.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"unaccounted model state")
        else:
            (run / "run_identity.json").write_text('{"expected_epochs": 99}', encoding="utf-8")
    original = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    ledger_bytes = ledger.read_bytes() if ledger.exists() else None

    def unexpected_training(*args, **kwargs):
        pytest.fail("uncertain zero-update state must be blocked before train_arm")

    monkeypatch.setattr(cli, "train_arm", unexpected_training)
    with pytest.raises(BlockedUpdate, match="zero-update run|optimizer ledger is missing"):
        cli.main(["resume", *flags, *design_flag])
    assert cli.main(["status", *flags])["phase"] == "BLOCKED_UNCOMMITTED_UPDATE"
    assert {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()} == original
    assert (ledger.read_bytes() if ledger.exists() else None) == ledger_bytes


def test_cli_epoch_resume_archive_and_offline_tamper(tmp_path, design, monkeypatch):
    scratch, flags, design_flag = batch_flags(tmp_path, design, monkeypatch)
    assert cli.main(["preflight", *flags, *design_flag])["phase"] == "PREFLIGHT_READY"
    assert cli.main(["run", *flags, *design_flag, "--stop-after", "1"])["applied_total"] == 2
    with pytest.raises(ValueError, match="fresh committed preflight"):
        cli.main(["run", *flags, *design_flag])
    assert cli.main(["status", *flags])["phase"] == "PAUSED_EPOCH_BOUNDARY"
    with batch_lock(scratch / f".{cli.BATCH}" / "owner.lock"):
        with pytest.raises((OSError, ValueError)):
            cli.main(["resume", *flags, *design_flag])
    with pytest.raises(ValueError, match="already bound"):
        cli.main(["status", "--date", "20261219", "--synthetic-dir", str(scratch)])

    base = scratch / "20261218" / cli.GROUP
    manifest = base / "manifests" / "batches" / cli.BATCH
    ledger = manifest / "l0_updates.json"
    broken = json.loads(ledger.read_text(encoding="utf-8"))
    broken.update(commits=[], phase="APPLIED")
    evidence.durable_json(ledger, broken)
    with monkeypatch.context() as failure:
        def fail_export(*args, **kwargs):
            raise RuntimeError("synthetic analysis failure after committed training")

        failure.setattr(analysis, "export", fail_export)
        with pytest.raises(RuntimeError, match="synthetic analysis failure"):
            cli.main(["resume", *flags, *design_flag])
    stopped = cli.main(["status", *flags])
    assert (stopped["phase"], stopped["TRAINING_COMPLETE"], stopped["applied_total"]) == (
        "ANALYSIS_ARCHIVE_PENDING", "YES", 12)
    assert "synthetic analysis failure" in stopped["events"][-1]["error"]
    ledgers = {arm: (manifest / f"{arm}_updates.json").read_bytes() for arm in ("l0", "full", "base")}
    complete = cli.main(["collect", *flags, *design_flag])
    assert (complete["phase"], complete["applied_total"], complete["ANALYSIS_BUNDLE"]) == ("COMPLETE", 12, "PASS")
    package = Path(complete["bundle"])
    verified = cli.main(["verify", "--bundle", str(package), "--sha256", complete["bundle_sha256"]])
    assert verified["updates"] == 3 * EPOCHS * UPDATES_PER_EPOCH
    assert verified["epochs_evaluated"] == len(REPORT_ARMS) * EPOCHS
    assert cli.main(["collect", *flags, *design_flag])["applied_total"] == 12
    assert cli.main(["resume", *flags, *design_flag])["applied_total"] == 12
    with pytest.raises(ValueError, match="fresh committed preflight"):
        cli.main(["run", *flags, *design_flag])
    assert all((manifest / f"{arm}_updates.json").read_bytes() == data for arm, data in ledgers.items())

    checkpoint_path = base / "runs" / f"l0_s2026_{cli.BATCH}" / "checkpoints" / "last_model.pt"
    last = load_checkpoint(checkpoint_path, torch.device("cpu"))
    receipt = json.loads((manifest / "preflight.json").read_text(encoding="utf-8"))
    assert paired_chain(SEED, receipt["binding"]["initialization"], last,
                        receipt["tape"], receipt["support"]["batches"]) == receipt["rng_chain"]
    wrong_seed = {**last, "experiment": {**last["experiment"], "seed": 100}}
    with pytest.raises(ValueError, match="seed2026 Last"):
        paired_chain(SEED, last["initialization"], wrong_seed, receipt["tape"], receipt["support"]["batches"])
    p = evidence.prepare(True, design)
    train_arm(p.runtime("l0"), tmp_path / "continuous", epochs=2)
    continuous = load_checkpoint(tmp_path / "continuous/checkpoints/last_model.pt", torch.device("cpu"))
    for key in ("model_state_dict", "optimizer_state_dict", "selector", "ema_state_dict",
                "ema_selector", "ema_best_state_dict", "ema_updates"):
        _equal(last[key], continuous[key])
    assert evidence.saved_rng_digest(last["rng_state"]) == evidence.saved_rng_digest(continuous["rng_state"])
    _equal(last["best_checkpoint"]["model_state_dict"], continuous["best_checkpoint"]["model_state_dict"])

    with ZipFile(package) as archive:
        files = {name: archive.read(name) for name in archive.namelist() if name not in {"manifest.json", "SHA256SUMS.txt"}}
    count = assert_population_and_metrics(json.loads(files["results.json"]), json.loads(files["analysis.json"]))
    assert verified["predictions"] == count
    assert {name for name in files if name.endswith((".png", ".svg"))} == {
        f"{stem}.{extension}" for stem in FIGURES for extension in ("png", "svg")}
    with pytest.raises(ValueError, match="outer bundle SHA"):
        analysis.verify(package, expected_sha="a" * 64)
    for name, edit, match in (
        ("results.json", lambda d: d["base"]["Best"]["predictions"][0]["logits"].__setitem__(0, 999), "outputs"),
        ("updates.json", lambda d: d["full"]["rows"].pop(), "durable applied"),
        ("state.json", lambda d: d.update(test_loader_built=1), "HOLD"),
    ):
        altered = dict(files)
        value = json.loads(altered[name])
        edit(value)
        altered[name] = analysis.encode(value)
        with pytest.raises(ValueError, match=match):
            analysis.verify_members(altered)


def test_uncommitted_update_and_damaged_last_block(tmp_path, design):
    journal_path = tmp_path / "updates.json"
    identity = {"trajectory": "l0"}
    journal = Journal(journal_path, identity=identity, limit=2)
    journal.intent(1)
    with pytest.raises(BlockedUpdate, match="unsettled"):
        Journal(journal_path, identity=identity, limit=2)
    journal.applied({"step": 1})
    last = tmp_path / "last_model.pt"
    with pytest.raises(BlockedUpdate, match="without a committed Last"):
        journal.reconcile(last, None)
    last.write_bytes(b"corrupt synthetic checkpoint")
    with pytest.raises(BlockedUpdate, match="failed reconciliation"):
        journal.reconcile(last, None)
    with pytest.raises(ValueError, match="identity changed"):
        Journal(journal_path, identity={"trajectory": "base"}, limit=2)


@pytest.mark.parametrize("trajectory", ["l0", "full", "base"])
def test_formal_optimizer_requires_journal_before_update(design, trajectory):
    # Build through the legal no-Journal CPU preflight interface and exercise
    # the real formal gate in AdamW without opening CUDA or a real dataset.
    prepared = evidence.prepare(True, design)
    runtime = prepared.runtime(trajectory)
    runtime.synthetic_only = False
    before = _state_identity(runtime.model.state_dict())
    actual_updates = []
    with runtime.optimizer.register_step_post_hook(lambda *_: actual_updates.append(True)):
        with pytest.raises(ValueError, match="[Jj]ournal"):
            runtime.train_step(next(iter(runtime.loader("train", epoch=1))))
    assert not actual_updates and not runtime.optimizer.state
    assert runtime.optimizer_steps == runtime.ema_updates == 0
    assert _state_identity(runtime.model.state_dict()) == before


@pytest.mark.parametrize("fault", ["INTENT", "APPLIED_AHEAD", "DAMAGED_LAST", "EMA_COUNT"])
def test_cli_recovery_blocks_ambiguous_optimizer_state(tmp_path, design, monkeypatch, fault):
    scratch, flags, design_flag = batch_flags(tmp_path, design, monkeypatch)
    cli.main(["preflight", *flags, *design_flag])
    cli.main(["run", *flags, *design_flag, "--stop-after", "1"])
    base = scratch / "20261218" / cli.GROUP
    last_path = base / "runs" / f"l0_s2026_{cli.BATCH}" / "checkpoints/last_model.pt"
    ledger_path = base / "manifests/batches" / cli.BATCH / "l0_updates.json"
    ledger = json.loads(ledger_path.read_bytes())
    if fault == "INTENT":
        ledger.update(intent=3, phase="INTENT")
        evidence.durable_json(ledger_path, ledger)
    elif fault == "APPLIED_AHEAD":
        ledger["rows"].append({**ledger["rows"][-1], "step": 3})
        ledger["phase"] = "APPLIED"
        evidence.durable_json(ledger_path, ledger)
    elif fault == "DAMAGED_LAST":
        last_path.write_bytes(b"deliberately truncated Last")
    else:
        last = load_checkpoint(last_path, torch.device("cpu"))
        last["ema_updates"] -= 1
        save_checkpoint_atomic(last_path, last)
        ledger["commits"][-1]["last_sha256"] = sha256_file(last_path)
        evidence.durable_json(ledger_path, ledger)
    original = ledger_path.read_bytes(), sha256_file(last_path)
    calls = []

    def reject_training(*args, **kwargs):
        calls.append(True)
        pytest.fail("an ambiguous optimizer update must never reach the training loop")

    monkeypatch.setattr(cli, "train_arm", reject_training)
    with pytest.raises(BlockedUpdate):
        cli.main(["resume", *flags, *design_flag])
    assert not calls and (ledger_path.read_bytes(), sha256_file(last_path)) == original
    state = cli.main(["status", *flags])
    assert state["phase"] == "BLOCKED_UNCOMMITTED_UPDATE"
    assert state["applied_total"] == len(ledger["rows"])
    with pytest.raises(ValueError, match="external adjudication"):
        cli.main(["resume", *flags, *design_flag])


def test_ema_finalization_requires_complete_raw_last_and_selectors(tmp_path, design):
    prepared = evidence.prepare(True, design)
    run = tmp_path / "raw"
    runtime = prepared.runtime("l0")
    train_arm(runtime, run, epochs=EPOCHS, stop_after=1)
    with pytest.raises(ValueError, match="completed Raw and EMA"):
        runtime.finalize_ema(run)
    assert not (run / "ema_result.json").exists()

    runtime = prepared.runtime("l0")
    train_arm(runtime, run, epochs=EPOCHS, resume=True)
    last_path = run / "checkpoints/last_model.pt"
    last = runtime.validate_ema_endpoint(run)
    assert (last["epoch"], last["optimizer_steps"], last["ema_updates"]) == (EPOCHS, 4, 4)
    for field, wrong, message in (
        ("ema_updates", 3, "EMA checkpoint history, update count"),
        ("ema_history", last["ema_history"][:-1], "EMA checkpoint history"),
        ("ema_best_epoch", 1 if last["ema_best_epoch"] == 2 else 2, "EMA checkpoint selector"),
    ):
        save_checkpoint_atomic(last_path, {**last, field: wrong})
        with pytest.raises(ValueError, match=message):
            runtime.finalize_ema(run)
        assert not (run / "ema_result.json").exists()


def test_candidate_binding_accepts_committed_bytes_only(tmp_path, monkeypatch):
    # Keep Git read-only. A working-file overlay tests both modified and
    # untracked closure members against the real candidate blob identities.
    head = evidence.git_head()
    committed = "models/multidag_cl/graph_core_variants/track.py"
    source = evidence.ROOT / committed
    overlay = tmp_path / committed
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(source.read_bytes())
    untracked = "r3_source_identity_fixture.py"
    (tmp_path / untracked).write_text("# synthetic source\n", encoding="utf-8")
    (tmp_path / "unrelated_historical_document.md").write_text("# dirty history\n", encoding="utf-8")
    git = evidence.git
    original_root = evidence.ROOT
    with monkeypatch.context() as pinned:
        # The production candidate check runs against the real Git tree. Only
        # its working-file root is isolated for the negative cases.
        def read_git(*args):
            with monkeypatch.context() as actual:
                actual.setattr(evidence, "ROOT", original_root)
                return git(*args)

        pinned.setattr(evidence, "git", read_git)
        pinned.setattr(evidence, "ROOT", tmp_path)
        identity = evidence.candidate_source_binding(head, {committed: sha256_file(overlay)})
        assert identity["commit"] == head and set(identity["blobs"]) == {committed}
        assert identity["candidate_verified"] is True
        with pytest.raises(ValueError, match="missing/untracked"):
            evidence.candidate_source_binding(head, {committed: sha256_file(overlay), untracked:
                                                    sha256_file(tmp_path / untracked)})
        overlay.write_bytes(overlay.read_bytes() + b"\n# synthetic drift\n")
        with pytest.raises(ValueError, match="candidate blob differs"):
            evidence.candidate_source_binding(head, {committed: sha256_file(overlay)})
        with pytest.raises(ValueError, match="candidate commit"):
            evidence.candidate_source_binding("0" * len(head), {committed: sha256_file(overlay)})


@pytest.mark.parametrize("net,metrics,expected", [
    (1, {"nll": 1.1, "ece10": 0.3}, "EXPLORATORY_ACC_GAIN"),
    (0, {"nll": 0.9, "ece10": 0.3}, "ACC_TIED_PROBABILITY_QUALITY_GAIN"),
    (-1, {"nll": 1.1, "ece10": 0.1}, "ACC_DOWN_PROBABILITY_QUALITY_GAIN"),
    (0, {"nll": 1.0, "ece10": 0.2}, "NO_EMA_BENEFIT"),
])
def test_ema_scientific_status(net, metrics, expected):
    assert analysis.ema_verdict(net, {"nll": 1.0, "ece10": 0.2}, metrics) == expected


def test_archive_rejects_path_and_duplicate(tmp_path):
    for names in (("../walk",), ("manifest.json", "manifest.json")):
        path = tmp_path / "malformed.zip"
        with ZipFile(path, "w") as out:
            if len(names) == 1:
                out.writestr(names[0], "{}")
            else:
                out.writestr(names[0], "{}")
                with pytest.warns(UserWarning, match="Duplicate"):
                    out.writestr(names[1], "{}")
        with pytest.raises(ValueError, match="unsafe archive|duplicate"):
            analysis.verify(path, expected_sha=sha256_file(path))
