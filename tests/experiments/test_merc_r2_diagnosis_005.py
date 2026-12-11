"""Synthetic qualification of the frozen paired-probe entry points."""

from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import pickle
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.special import softmax
import torch

from datasets.iemocap.tav_full_audit_dataset import DIMS, MANIFEST_FIELDS, SCHEMA as TAV_SCHEMA, VERSION, collate, fingerprint
from models.multidag_cl.deep_integrated_003.model import BLOCKS, DeepIntegrated003, PRODUCT
from scripts.analysis.models.multidag_cl.protocol_b_analysis import SCORE_COLUMNS
from scripts.diagnostics.experiments.merc_r2_diagnosis_005 import LABELS, ROOT, SESSIONS, contract
from scripts.diagnostics.experiments.merc_r2_diagnosis_005 import __main__ as lifecycle
from scripts.diagnostics.experiments.merc_r2_diagnosis_005 import analysis, assets, probe
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_group_isolated.budget import assignments
from scripts.runtime.multidag_cl_group_isolated.protocol import describe
from scripts.runtime.multidag_cl_protocol_b.protocol import (
    GRID, HOLD_RECORD, PAIRS, RULE, SCHEMA, TASK, Population, pair_name, recipe,
    role_manifests, seal, select_budget, synthetic_population,
)
from scripts.runtime.multidag_cl_protocol_b.training import exposure, initialize, tape
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    with probe.single_thread():
        yield


@pytest.fixture(scope="module")
def scratch():
    path = ROOT / "tmp/r2_diagnosis_implementation_005" / ("fixture_" + uuid4().hex)
    path.mkdir(parents=True)
    return path


@pytest.fixture(scope="module")
def synthetic():
    initial = synthetic_population()
    items = list(initial.items.values())
    availability = torch.ones((len(items[1]["utterance_ids"]), 3), dtype=torch.bool)
    availability[0, 0] = False
    items[1] = {**items[1], "availability": availability, "visual_features": items[1]["visual_features"].clone()}
    items[1]["visual_features"][1] = 0.0
    return Population(items, initial.certificate, synthetic=True)


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


@pytest.fixture(scope="module")
def history_fixture(scratch, synthetic):
    """Use original role/tape/budget producers and endpoint schema, with zero V1 updates."""
    cfg = contract()
    step = cfg["protocol_b"]["step"]
    cpu = torch.device("cpu")
    model, init = initialize(cpu)
    roles = role_manifests(synthetic)
    inner = {pair_name(p): tape(synthetic, p, GRID[-1]) for p in PAIRS}
    outer = {s: tape(synthetic, tuple(f for f in SESSIONS if f != s), GRID[-1]) for s in SESSIONS}
    source = {"git_head": "synthetic_fixture"}
    protocol = {"task": TASK, "schema": SCHEMA, "mode": "synthetic", "grid": list(GRID),
                "config": recipe(ROOT), "data": synthetic.certificate, "source": source,
                "roles_sha256": json_identity(roles), "population_sha256": json_identity(synthetic.rows), **HOLD_RECORD}
    split = seal({"identity": protocol, "roles": roles, "inner_tapes": inner, "outer_max_tapes": outer,
                  "real_inferences": 0, "optimizer_updates": 0, "protocol_a_dev_used": False})
    inner_jobs = {}
    for name, schedule in inner.items():
        inner_jobs[name] = {"identity": {"context": {"run_sha256": json_identity(protocol), "kind": "inner", "pair": name},
                                         "tape_sha256": json_identity(schedule), "initialization": init,
                                         "updates": GRID[-1], "save_steps": list(GRID)},
                            "checkpoints": {str(k): json_identity(k) for k in GRID}}
    views = [{"outer": o, "validation": v, "pair": pair_name(pair),
              "role_sha256": roles[f"{o}/{v}/INNER_VALIDATION"]["role_sha256"],
              "fit_role_sha256": roles[f"{o}/{v}/INNER_FIT"]["role_sha256"],
              "checkpoints": inner_jobs[pair_name(pair)]["checkpoints"],
              "metrics": {str(k): {"metrics": {"weighted_f1": 1 / k, "hard_nll": 2}} for k in GRID}}
             for o, v, pair in assignments()]
    lock = seal({"split_sha256": split["sha256"], "run_identity": protocol, "grid": list(GRID),
                 "selection_rule": list(RULE), "roles": roles, "inner_trajectories": inner_jobs, "views": views,
                 "selected": select_budget(views, GRID), **HOLD_RECORD})
    old_run = scratch / "prior_run"
    outer_steps = {s: {**schedule, "order": schedule["order"][:step]} for s, schedule in outer.items()}
    manifest = {}
    for session, schedule in outer_steps.items():
        directory = old_run / "outer" / session
        directory.mkdir(parents=True)
        context = {"budget_sha256": lock["sha256"], "kind": "outer", "session": session}
        identity = {"schema": SCHEMA, "context": context, "initialization": init,
                    "tape_sha256": json_identity(schedule), "updates": step, "save_steps": [step]}
        checkpoint = directory / f"u{step}.pt"
        torch.save({"identity": identity, "step": step, "model": model.state_dict()}, checkpoint)
        first_rng = json_identity(init["first_update_rng"])
        metadata = seal({"identity": identity, "checkpoints": {str(step): sha256_file(checkpoint)},
                         "trajectory": [{"step": n, **batch, "rng_before_sha256": first_rng if n == 1 else json_identity(n - 1),
                                         "rng_after_sha256": json_identity(n)}
                                        for n, batch in enumerate(schedule["order"], 1)],
                         "exposure": exposure(synthetic, schedule), "training_seconds": 0.0})
        write_json_atomic(directory / "complete.json", metadata)
        manifest[session] = {k: metadata[k] for k in ("identity", "checkpoints", "sha256")}
    records = {"protocol_manifest": protocol, "source_identity": source, "data_identity": synthetic.certificate,
               "role_manifests": roles, "budget_lock": lock,
               "sampler_manifest": {"inner": inner, "outer": outer_steps}, "outer_checkpoint_manifest": manifest,
               "test_access_counters": HOLD_RECORD, "split_preflight": split,
               "gpu_preflight": {"status": "NOT_APPLICABLE_SYNTHETIC_CPU", **HOLD_RECORD},
               "run_state": seal({"phase": "analysis_complete", **HOLD_RECORD})}
    files = {name + ".json": json.dumps(value, allow_nan=False).encode() for name, value in records.items()}
    full_logits = np.random.default_rng(1020).normal(size=(len(synthetic.rows), 6))
    predictions = []
    for row, scores in zip(synthetic.rows, full_logits):
        session = row["session"]
        predictions.append({**row, "view": "FULL", "outer_fold": session, "step": step,
                            "budget_sha256": lock["sha256"],
                            "role_sha256": roles[f"{session}/OUTER_EVALUATION"]["role_sha256"],
                            "checkpoint_sha256": manifest[session]["checkpoints"][str(step)],
                            "predicted": int(scores.argmax()), **dict(zip(SCORE_COLUMNS, scores))})
    files.update({"population.csv": csv_bytes(synthetic.rows), "oof_predictions.csv": csv_bytes(predictions)})
    zip_path = scratch / "history.zip"
    with ZipFile(zip_path, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
        archive.writestr("SHA256SUMS.txt", lifecycle.digest_lines(files))
    cfg["protocol_b"]["sha256"] = sha256_file(zip_path)
    return cfg, zip_path, old_run, full_logits


def test_scope_and_no_eval_fit(synthetic):
    roles = role_manifests(synthetic)
    assert len(roles) == 32
    for s in SESSIONS:
        fit, held = (roles[f"{s}/{role}"] for role in ("OUTER_FIT", "OUTER_EVALUATION"))
        assert set(fit["sessions"]) == set(SESSIONS) - {s}
        for field in ("actors", "dialogue_ids"):
            assert not set(fit[field]) & set(held[field])
    x = np.array([[1, 4], [3, 4], [99, 99], [200, 5], [100, 10]], dtype=np.float32)
    visible = np.array([True, True, False, True, False])
    fit = np.array([True, True, True, False, False])
    before, cert = probe.standardize(x, visible, fit, 1e-8)
    assert cert["fit_visible"] == 2 and cert["unit_scale_columns"] == 1
    np.testing.assert_allclose(before[:2], np.array([[-1., 0.], [1., 0.]]) / np.sqrt(2))
    assert (before[~visible] == 0).all()
    x[3] = 9876
    after, altered = probe.standardize(x, visible, fit, 1e-8)
    assert altered == cert
    np.testing.assert_array_equal(before[fit], after[fit])
    with pytest.raises(ValueError, match="no visible"):
        probe.standardize(x, visible, np.array([False, False, True, False, False]), 1e-8)
    with pytest.raises(ValueError, match="non-Train"):
        Population([{**next(iter(synthetic.items.values())), "split": "dev"}], {}, synthetic=True)


def test_private_tap_matches_frozen_full_hook(synthetic):
    model = DeepIntegrated003(PRODUCT).eval().requires_grad_(False)
    selected = list(synthetic.items.values())[:3]
    batch = collate(selected)
    mask = batch["attention_mask"]
    visible = probe.batch_availability(selected, mask)
    masked = visible.clone()
    masked[~mask] = True  # Invalid availability at padding cannot expose it.
    seen = {}
    handles = [model.encoders[name].output_norm.register_forward_hook(
        lambda module, args, result, name=name: seen.__setitem__(name, result.detach())) for name in BLOCKS]
    with torch.inference_mode():
        full = model(**checked_input(batch, torch.device("cpu")), availability=masked)
    for handle in handles:
        handle.remove()
    partial = probe.private_blocks(model, batch, masked)
    for index, name in enumerate(BLOCKS):
        block = partial["p" + name]
        assert not block.requires_grad and block.grad_fn is None
        torch.testing.assert_close(block, full.encoded_modalities[name], atol=0, rtol=0)
        torch.testing.assert_close(block, seen[name].masked_fill(~visible[..., index, None], 0), atol=0, rtol=0)
        assert torch.count_nonzero(block[~visible[..., index]]) == 0
    assert torch.count_nonzero(partial["pV"][1, 1]) > 0  # Visible all-zero raw row stays visible.
    broken = {**batch, "text_features": batch["text_features"].clone()}
    broken["text_features"][~mask] = 1
    with pytest.raises(ValueError, match="padding"):
        probe.private_blocks(model, broken, visible)


def test_logistic_matches_independent_autograd_and_unpenalized_intercept():
    rng = np.random.default_rng(61)
    x = rng.normal(size=(12, 4))
    gold = np.arange(12) % 6
    theta = rng.normal(size=29)
    for penalty in (0.001, 0.0001):
        value, gradient = probe.objective(theta, x, gold, penalty)
        vartheta = torch.tensor(theta, requires_grad=True)
        weight = vartheta[:24].reshape(4, 6)
        bias = torch.cat((vartheta[24:], torch.zeros(1, dtype=torch.float64)))
        loss = torch.nn.functional.cross_entropy(torch.tensor(x) @ weight + bias, torch.tensor(gold))
        loss = loss + penalty * weight.square().sum() / 2
        loss.backward()
        assert value == pytest.approx(float(loss.detach()), abs=1e-12)
        np.testing.assert_allclose(gradient, vartheta.grad.numpy(), atol=1e-12, rtol=0)
    assert LABELS == ("hap", "sad", "neu", "ang", "exc", "fru")
    cases = analysis.pair_scores(np.array([0, 4]), np.zeros((2, 6)), ("hap", "exc"), 20)
    assert cases["auroc_pp"] == 50 and cases["binary_acc_pp"] == 50 and cases["low_support"]


def test_projection_builds_only_train_view(scratch, synthetic, monkeypatch):
    folder = scratch / "projection"
    folder.mkdir()
    asset = {"schema": TAV_SCHEMA, "dataset_version": VERSION, "label_vocab": {"itos": list(LABELS)},
             "feature_spec": {key: {"dimension": d, "dtype": "float32"} for key, d in DIMS.items()},
             "splits": {"train": [], "dev": ["dev_opaque"]}, "dialogues": {"dev_opaque": {}}}
    rows, records = [], []
    for did, item in synthetic.items.items():
        asset["splits"]["train"].append(did)
        ids, gold = item["utterance_ids"], item["labels"].tolist()
        speakers = ["FM"[slot] for slot in item["speaker_ids_int"]]
        asset["dialogues"][did] = {"utterance_ids": ids, "speakers": speakers,
                                   "benchmark_label_ids": gold, "benchmark_labels": [LABELS[y] for y in gold],
                                   **{key: item[key].numpy() for key in DIMS}}
        for i, (uid, label, speaker) in enumerate(zip(ids, gold, speakers)):
            fields = (uid, did, "train", speaker, i + 1, did, i, LABELS[label], label,
                      fingerprint(item["audio_features"][i]))
            rows.append(dict(zip(MANIFEST_FIELDS, fields)))
            records.append((uid, did, label))
    rows.append({**dict.fromkeys(MANIFEST_FIELDS, "OPAQUE"), "split": "dev"})
    (folder / "train_dev_tav.pkl").write_bytes(pickle.dumps(asset))
    (folder / "model_input_manifest.csv").write_bytes(csv_bytes(rows))
    proven = {"schema": "ct_multidag_train_dev_projection_v1", "row_order_identity_sha256": "fixture",
              "sha256": {key: sha256_file(folder / key) for key in ("train_dev_tav.pkl", "model_input_manifest.csv")}}
    observed = describe(records)
    counts = {**assets.COUNTS, "train": {key: observed[key] for key in ("dialogues", "utterances")}}
    reference = {"population": {"train": {**counts["train"], "sha256": observed["order_sha256"]}},
                 "labeled_tape_sha256": {"train": observed["labeled_tape_sha256"]}, "data_identity": {"fixture": True}}
    write_json_atomic(folder / "train_dev_provenance.json", {
        **proven, **HOLD_RECORD, "splits": ["train", "dev"],
        "split_counts": {k: counts[k] for k in ("train", "dev")}, "source_data_identity": reference["data_identity"],
    })
    hashes = {key: sha256_file(folder / key) for key in assets.PROJECTION_FILES}
    monkeypatch.setattr(assets, "read_frozen", lambda root: ({"formal_f0": reference, "certified_projection": proven}, {}))
    monkeypatch.setattr(assets, "COUNTS", counts)
    monkeypatch.setattr(assets, "Population", lambda items, cert, **kwargs: Population(items, cert, synthetic=True))
    result = assets.train_population(folder, hashes)
    assert result.rows == synthetic.rows
    assert all(item["split"] == "train" for item in result.items.values())
    with pytest.raises(assets.AssetHold) as failure:
        assets.train_population(folder, {**hashes, "train_dev_tav.pkl": "0" * 64})
    assert "SHA256 mismatch" in failure.value.failures[0]["reason"]


def test_asset_gates_fail_closed(scratch, history_fixture, synthetic, monkeypatch):
    cfg, archive, directory, full = history_fixture
    with pytest.raises(assets.AssetHold) as missing:
        assets.authenticate_assets(archive, scratch / "missing", cfg, synthetic=True)
    assert {failure["session"] for failure in missing.value.failures} == set(SESSIONS)
    assert all(failure["expected_sha256"] and "complete.json" in failure["reason"] for failure in missing.value.failures)
    wrong = deepcopy(cfg)
    wrong["protocol_b"]["sha256"] = "a" * 64
    with pytest.raises(assets.AssetHold) as changed:
        assets.authenticate_assets(archive, directory, wrong, synthetic=True)
    assert "archive SHA256 mismatch" in changed.value.failures[0]["reason"]
    records, _ = assets.authenticated_zip(archive, cfg["protocol_b"]["sha256"])
    records["test_access_counters"]["test_forward_count"] = 1
    with pytest.raises(ValueError, match="Test policy"):
        assets.authenticate_protocol(records, cfg, synthetic=True)
    with monkeypatch.context() as patch:
        patch.setattr(DeepIntegrated003, "forward", lambda *a, **kw: pytest.fail("preflight did inference"))
        historical = assets.authenticate_assets(archive, directory, cfg, synthetic=True)
        scores, _ = assets.bind_population(historical, synthetic, cfg["protocol_b"]["step"])
        np.testing.assert_array_equal(scores, full)
    historical.rows["oof_predictions"][1] = historical.rows["oof_predictions"][0]
    with pytest.raises(ValueError, match="FULL row identity"):
        assets.bind_population(historical, synthetic, cfg["protocol_b"]["step"])
    file = directory / "outer" / SESSIONS[0] / "u30.pt"
    raw = file.read_bytes()
    try:
        file.write_bytes(raw + b"x")
        with pytest.raises(assets.AssetHold) as bad:
            assets.authenticate_assets(archive, directory, cfg, synthetic=True)
        assert bad.value.failures[0]["session"] == SESSIONS[0]
        assert "checkpoint SHA256 mismatch" in bad.value.failures[0]["reason"]
    finally:
        file.write_bytes(raw)


def test_checkpoint_internal_step_and_strict_state(history_fixture, scratch):
    cfg, _, directory, _ = history_fixture
    path = directory / "outer/Ses01/u30.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    identity = payload["identity"]
    with pytest.raises(ValueError, match="internal"):
        assets.checkpoint(path, sha256_file(path), identity, cfg["protocol_b"]["step"] + 1)
    payload["model"].pop("encoders.T.output_norm.weight")
    broken = scratch / "broken.pt"
    torch.save(payload, broken)
    with pytest.raises(RuntimeError, match="Missing key"):
        assets.checkpoint(broken, sha256_file(broken), identity, cfg["protocol_b"]["step"])


def test_bootstrap_dialogue_indices_and_invalid_denominator(synthetic):
    rows = synthetic.rows
    cfg = contract()
    gold = np.array([r["gold"] for r in rows])
    rng = np.random.default_rng(6100)
    predictions = {key: rng.integers(6, size=len(gold)) for key in cfg["arms"]}
    predictions["FULL"] = gold.copy()
    indices, draws = analysis.bootstrap_indices(rows, 7100, 2000)
    result = analysis.bootstrap(rows, gold, predictions, cfg["bootstrap"])
    assert result["draw_sha256"] == json_identity([draw.tolist() for draw in draws])
    assert result["summary"]["pooled.private_on_full_wrong.net_pp"] == {
        "interval_pp": None, "valid": 0, "invalid": 2000, "invalid_reason": "zero_full_wrong_denominator"}
    for replica in (0, 19, 1999):
        offset = 0
        sampled = []
        for draw in draws:
            sampled.extend(indices[offset + i] for i in draw[replica])
            offset += draw.shape[1]
        picked = np.concatenate(sampled)
        a = analysis.metric_row(gold[picked], predictions["T1024"][picked])
        b = analysis.metric_row(gold[picked], predictions["TAV2948"][picked])
        assert result["samples_pp"]["pooled.raw.weighted_f1_pp"][replica] == pytest.approx(
            b["weighted_f1_pp"] - a["weighted_f1_pp"])
    m = analysis.migration(np.array([True, False, True, False]), np.array([False, True, True, False]), np.arange(4))
    assert [m[k] for k in ("both_correct", "repair", "damage", "both_wrong", "net_pp")] == [1, 1, 1, 1, 0]


def test_hypothesis_gates_require_intervals_and_sensitivity():
    def assessment(raw, private, gap, local=False, full=True):
        return {"thresholds": {k: {"stable_positive": a, "small_interval": b}
                               for k, (a, b) in zip(("raw", "private", "G"), (raw, private, gap))},
                "class_pair_repetitions": {"raw": {"hap/exc": {"local_signal": local}}},
                "full_wrong": {"supports": full}}

    neutral, stable, small = (False, False), (True, False), (False, True)
    h2 = assessment(stable, small, stable)
    h1 = assessment(small, small, neutral)
    assert analysis.adjudicate(h2, h2)["supported"] == {"H1": False, "H2": True, "H3": False}
    assert analysis.adjudicate(h1, h1)["supported"]["H1"]
    assert not analysis.adjudicate(h1, assessment(small, small, neutral, local=True))["supported"]["H1"]
    assert not analysis.adjudicate(h2, assessment(stable, neutral, stable))["supported"]["H2"]
    assert analysis.adjudicate(assessment(stable, stable, neutral), None)["supported"]["H3"]
    assert not analysis.adjudicate(assessment(stable, stable, neutral, full=False), None)["supported"]["H3"]
    with pytest.raises(ValueError, match="sensitivity"):
        analysis.adjudicate(h1, None)


def test_solver_failure_retains_budget_evidence(monkeypatch):
    cfg = contract()
    records = []
    x = np.ones((6, 2))
    y = np.arange(6)
    monkeypatch.setattr(probe, "minimize", lambda f, theta, **kwargs: [
        f(theta) for _ in range(cfg["solver"]["maxfun"] + 1)])
    with pytest.raises(probe.SolverFailure):
        probe.solve(x, y, x, "Ses01", "T1024", "primary", cfg, records.append)
    assert records[0]["evaluations"] == cfg["solver"]["maxfun"]
    assert not records[0]["success"] and "budget exhausted" in records[0]["message"]


def test_synthetic_lifecycle_and_replay(synthetic, history_fixture, scratch):
    cfg, prior_zip, prior_run, expected_full = history_fixture
    history = assets.authenticate_assets(prior_zip, prior_run, cfg, synthetic=True)
    full, budgets = assets.bind_population(history, synthetic, cfg["protocol_b"]["step"])
    np.testing.assert_array_equal(full, expected_full)
    bound = lifecycle.binding(cfg, {"fixture": True}, history, synthetic, budgets, "synthetic")
    receipt = lifecycle.preflight(bound, synthetic, probe.thread_certificate())
    with pytest.raises(ValueError, match="exact successful"):
        lifecycle.check_preflight(receipt, bound, "0" * 64)
    lifecycle.check_preflight(receipt, bound, receipt["sha256"])
    out = scratch / "probe"
    summary = lifecycle.run_once(out, synthetic, history, full, receipt, cfg)
    assert summary["solver_calls"] in (16, 32) and summary["oof_turns"] == len(synthetic.rows)
    assert summary["solver_calls"] == 32  # This fixed fixture triggers the sensitivity branch.
    with pytest.raises(ValueError, match="already owns"):
        lifecycle.run_once(out, synthetic, history, full, receipt, cfg)
    target = scratch / "return.zip"
    collected = lifecycle.collect(out, target, cfg)
    assert lifecycle.verify(target, cfg) == collected
    assert lifecycle.collect(out, target, cfg) == collected
    assert collected["status"] == "PASS" and collected["mode"] == "synthetic"
    with ZipFile(target) as archive:
        assert set(archive.namelist()) == lifecycle.FILES | {"SHA256SUMS"}
        results = json.loads(archive.read("identity.json"))
        oof = json.loads(archive.read("oof.json"))
        data = json.loads(archive.read("analysis.json"))
    assert len({row["utterance_id"] for row in oof}) == len(oof)
    assert results["private_encoded_rows"] == len(synthetic.rows) * 4
    assert data["primary"]["all_modalities_available"]["pooled"]["arms"]["T1024"]["support"] == len(oof) - 1
    assert data["primary"]["pooled"]["migrations"]["private_vs_full"]["all"]["n"] == len(oof)
    assert all(results[key] == value for key, value in HOLD_RECORD.items())
    report = {name: (out / name).read_bytes() for name in lifecycle.FILES}
    bad_rows = deepcopy(oof)
    bad_rows[1] = bad_rows[0]
    with pytest.raises(ValueError, match="population"):
        lifecycle.verify_report({**report, "oof.json": json.dumps(bad_rows).encode()}, cfg)
    # Recomputed softmax is well-defined for the identical six-class ordering.
    assert softmax(oof[0]["branches"]["primary"]["FULL"]["logits"]).sum() == pytest.approx(1)


def test_run_failed_solver_evidence_is_preserved(synthetic, history_fixture, scratch, monkeypatch):
    cfg, prior_zip, prior_run, _ = history_fixture
    history = assets.authenticate_assets(prior_zip, prior_run, cfg, synthetic=True)
    full, budgets = assets.bind_population(history, synthetic, cfg["protocol_b"]["step"])
    bound = lifecycle.binding(cfg, {"fixture": True}, history, synthetic, budgets, "fail")
    receipt = lifecycle.preflight(bound, synthetic, probe.thread_certificate())

    def fail(*args, **kwargs):
        raise FloatingPointError("synthetic optimizer fault")

    monkeypatch.setattr(probe, "minimize", fail)
    out = scratch / "failure"
    with pytest.raises(probe.SolverFailure):
        lifecycle.run_once(out, synthetic, history, full, receipt, cfg)
    records = lifecycle.read_json(out / "solver_records.json")
    failure = lifecycle.read_json(out / "run_failure.json")
    assert len(records) == failure["solver_calls"] == 1
    assert records[0]["message"] == "synthetic optimizer fault" and not records[0]["success"]
    assert not (out / "fit_receipts.json").exists()
    with pytest.raises(ValueError, match="failed run"):
        lifecycle.collect(out, scratch / "failure.zip", cfg)
    with pytest.raises(ValueError, match="already owns"):
        lifecycle.run_once(out, synthetic, history, full, receipt, cfg)
