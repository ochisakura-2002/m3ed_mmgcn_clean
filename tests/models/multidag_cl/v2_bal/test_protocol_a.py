"""Independent coefficient/adjoint oracles and the actual BAL entry points."""

from copy import deepcopy
import io
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.deep_integrated_003.model import PRODUCT, DeepIntegrated003
from scripts.analysis.models.multidag_cl import v2_bal_protocol_a as a
from scripts.runtime.multidag_cl_chain04 import synthetic
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, objectives
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_bal import credit as c, runtime as r
from scripts.workflows.benchmarks import run_merc_bal_protocol_a as cli


@pytest.fixture(scope="module", autouse=True)
def small_thread_pool():
    prior = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(prior)


@pytest.fixture
def task_tmp():
    directory = Path("tmp/MERC-BAL-SOL-001/unit") / uuid4().hex
    directory.mkdir(parents=True)
    return directory


def reference_maps(slots):
    n = len(slots)
    prev = [[float(i == j) for j in range(n)] for i in range(n)]
    layers = []
    for _ in range(4):
        prev = [[sum(prev[k][j] for k in range(i+1)) / (i+1) + .1 * (i == j)
                 for j in range(n)] for i in range(n)]
        layers.append(prev)
    all_rows = np.transpose(np.array(layers), (1, 2, 0))
    orig = np.array([[all_rows[t, j] if j < t else np.zeros(4) for j in range(n)] for t in range(n)])
    bal, rev = np.zeros_like(orig), np.zeros_like(orig)
    for t in range(n):
        for slot in set(slots):
            past = [j for j in range(t) if slots[j] == slot]
            energy = {j: sum(sum(float(coef)**2 for coef in bal[k, j]) for k in range(t)) for j in past}
            for j, b, v in zip(past, sorted(past, key=lambda j: (energy[j], j)), reversed(past)):
                bal[t, b], rev[t, v] = orig[t, j], orig[t, j]
    return all_rows, (orig, bal, rev)


@pytest.mark.parametrize("slots", [(0,), (0, 0), (0, 0, 1), (0, 1, 1, 0, 0, 1, 0), tuple(i % 3 != 0 for i in range(17))])
def test_coefficients_permutation_gram_and_greedy(slots):
    expected, tables = reference_maps(slots)
    actual, _ = c.maps(slots)
    np.testing.assert_allclose(c.coefficients(len(slots)), expected, atol=1e-10, rtol=1e-8)
    for value, ref in zip(actual, tables):
        np.testing.assert_allclose(value, ref, atol=1e-10, rtol=1e-8)
    rng = np.random.default_rng(101)
    for t in range(len(slots)):
        for s in set(slots):
            group = [j for j in range(t) if slots[j] == s]
            original, balanced, reverse = (array[t, group] for array in actual)
            z = rng.normal(size=(4, 7))
            for other in (balanced, reverse):
                assert sorted(map(tuple, original)) == sorted(map(tuple, other))
                np.testing.assert_allclose(original.T @ original, other.T @ other, atol=1e-10, rtol=1e-8)
                np.testing.assert_allclose((original @ z).sum(0), (other @ z).sum(0), atol=1e-10, rtol=1e-8)
                np.testing.assert_allclose(np.linalg.norm(original @ z), np.linalg.norm(other @ z), atol=1e-10, rtol=1e-8)
            if len(group) < 6:
                load = np.square(actual[1][:t, group]).sum((0, 2))
                objective = lambda rows: ((load + np.square(rows).sum(1))**2).sum()
                assert objective(balanced) <= min(objective(original[list(p)]) for p in permutations(range(len(group)))) + 1e-10


def test_128_layer_one_and_hand_calculation():
    slots = tuple(i % 2 for i in range(128))
    tables, identity = c.maps(slots)
    assert len(identity) == 64
    np.testing.assert_array_equal(tables[0][..., 0], tables[1][..., 0])
    np.testing.assert_array_equal(tables[0][..., 0], tables[2][..., 0])
    orig, bal, rev = c.maps((0, 0, 1))[0]
    # Document 03's worked values omit the shared K[2,2] * F1[2,j] = 1/9.
    # The locked recurrence and native TrackCore include it. The swap delta is unchanged.
    np.testing.assert_allclose(orig[2, :2, 1], [1.6/3 + 1/9, .6/3 + 1/9])
    np.testing.assert_allclose(bal[2, :2, 1] - orig[2, :2, 1], [-1/3, 1/3])
    np.testing.assert_array_equal(bal, rev)
    assert (orig[2, :2, 1] @ [1., -1.]) > 0 > (bal[2, :2, 1] @ [1., -1.])


def explicit(delta, readouts, slots, matrix):
    d = delta.shape[-1] // 5
    result = torch.zeros(len(slots), d, dtype=torch.float64, device=delta.device)
    for j, source in enumerate(slots):
        for t in range(j + 1, len(slots)):
            side = 0 if source == slots[t] else d
            for k, weight in enumerate(readouts):
                result[j] += matrix[t, j, k] * (weight.detach().double()[:, side:side+d].T
                                                @ delta[t, (k+1)*d:(k+2)*d].double())
    return result


def test_fp64_adjoint_linear_autograd_finite_difference():
    rng = torch.Generator().manual_seed(19)
    slots = (0, 0, 1, 0, 1)
    _, matrices = reference_maps(slots)
    dtype = torch.float64
    x = torch.randn(5, 3, generator=rng, dtype=dtype, requires_grad=True)
    delta = torch.randn(5, 15, generator=rng, dtype=dtype)
    weights = [torch.randn(3, 6, generator=rng, dtype=dtype) for _ in range(4)]
    values = c.history_adjoint(delta.unsqueeze(0), weights, [slots])[0][0]
    for index, (matrix, value) in enumerate(zip(matrices, values)):
        def linear(point):
            loss = point.new_zeros(())
            for t, target in enumerate(slots):
                for j, source in enumerate(slots[:t]):
                    for k, w in enumerate(weights):
                        side = 0 if source == target else 3
                        loss = loss + matrix[t, j, k] * (delta[t, 3*(k+1):3*(k+2)] @ w[:, side:side+3] @ point[j])
            return loss
        numeric = explicit(delta, weights, slots, matrix)
        torch.testing.assert_close(value, numeric, atol=1e-10, rtol=1e-8)
        torch.testing.assert_close(torch.autograd.grad(linear(x), x)[0], numeric, atol=1e-10, rtol=1e-8)
        if index == 0:
            direction = torch.randn(5, 3, generator=rng, dtype=dtype)
            truth = (linear(x + 1e-4*direction) - linear(x - 1e-4*direction)) / 2e-4
            torch.testing.assert_close(truth, (numeric*direction).sum(), atol=1e-10, rtol=1e-8)
    assert not torch.allclose(values[0], values[1])
    for slot in (0, 1):
        indices = [j for j, speaker in enumerate(slots) if speaker == slot]
        torch.testing.assert_close((values[1] - values[0])[indices].sum(0), torch.zeros(3, dtype=dtype), atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("mode", ("BAL", "REV", "SCALE"))
def test_actual_native_autograd_all_parameters(mode):
    device = torch.device("cpu")
    inputs, labels = synthetic.fixture(device, lengths=(1, 3, 8), seed=236)
    model = DeepIntegrated003(PRODUCT).train()
    weights = [w.weight for w in model.graph_core.readouts]
    params = tuple(model.parameters())
    rng = torch.get_rng_state()
    off = model(**inputs)
    rng_after = torch.get_rng_state()
    ce, _ = masked_cross_entropy(off.logits_ta, labels, off.mask)
    losses, counts = objectives(off, labels, ce)
    raw, delta = torch.autograd.grad(ce, (off.layer_states[0], off.h_ta), retain_graph=True)
    aux = losses["weighted_text_ce"] + losses["weighted_extra_ce"]
    aux_before = torch.autograd.grad(aux, params, retain_graph=True, allow_unused=True)
    native_grads = torch.autograd.grad(losses["objective"], params, retain_graph=True)
    correction = torch.zeros_like(raw)
    for b, slots in enumerate(c.speaker_patterns(off.mask, inputs["speaker_ids_int"])):
        full, maps = reference_maps(slots)
        n = len(slots)
        original, bal, rev = (explicit(delta[b], weights, slots, m) for m in maps)
        own = delta[b, :n, :384].double().clone()
        for j in range(n):
            for k, w in enumerate(weights):
                own[j] += full[j, j, k] * (w.detach().double()[:, :384].T @ delta[b, j, (k+1)*384:(k+2)*384].double())
        torch.testing.assert_close(raw[b, :n].double(), own + original, atol=1e-6, rtol=1e-5)
        target = {"BAL": bal, "REV": rev}.get(mode)
        if mode == "SCALE":
            target = original * (bal.norm() / original.norm()) if original.norm() else original
        correction[b, :n] = target - original
    additional = torch.autograd.grad(off.layer_states[0], params, correction, allow_unused=True)
    torch.set_rng_state(rng)
    on = model(**inputs)
    assert torch.equal(rng_after, torch.get_rng_state())
    assert torch.equal(off.logits_ta, on.logits_ta)
    ce, _ = masked_cross_entropy(on.logits_ta, labels, on.mask)
    combined, _ = objectives(on, labels, ce)
    hook = c.Feedback(mode)
    observed = {}
    incoming_handle = on.layer_states[0].register_hook(lambda grad: observed.update(native=grad.detach().clone()))
    hook.attach(on, inputs["speaker_ids_int"], weights)
    outgoing_handle = on.layer_states[0].register_hook(lambda grad: observed.update(corrected=grad.detach().clone()))
    try:
        aux_after = torch.autograd.grad(combined["weighted_text_ce"] + combined["weighted_extra_ce"],
                                        params, retain_graph=True, allow_unused=True)
        for before, after in zip(aux_before, aux_after):
            if before is None:
                assert after is None
            else:
                torch.testing.assert_close(before, after, atol=0, rtol=0)
        gradients = torch.autograd.grad(combined["objective"], params, retain_graph=True)
        assert hook.rows is not None and len(hook.rows) == len(inputs["lengths"])
        assert not hook.deltas[0][0].requires_grad
        torch.testing.assert_close(observed["native"], raw, atol=0, rtol=0)
        torch.testing.assert_close(observed["corrected"], raw + correction, atol=1e-6, rtol=1e-5)
        for (name, _), got, old, change in zip(model.named_parameters(), gradients, native_grads, additional):
            if name.startswith(("classifier.", "graph_core.readouts.", "auxiliary_heads.")):
                assert change is None
                torch.testing.assert_close(got, old, atol=0, rtol=0)
            else:
                torch.testing.assert_close(got, old + (0 if change is None else change), atol=1e-6, rtol=1e-5)
        with pytest.raises(c.CreditHold, match="repeated"):
            torch.autograd.grad(combined["objective"], params, retain_graph=True)
    finally:
        hook.close()
        incoming_handle.remove()
        outgoing_handle.remove()
    assert not hook.handles
    incoming = torch.autograd.grad(ce, on.layer_states[0])[0]
    torch.testing.assert_close(incoming, raw, atol=0, rtol=0)
    assert counts["hard_ce"] > counts["text_ce"] > 0


def test_scale_zero_and_rejections():
    a0, a1 = torch.zeros(2, 3), torch.ones(2, 3)
    assert not c.scale(a0, a0).any() and not c.scale(a1, a0).any()
    with pytest.raises(c.CreditHold, match="undefined"):
        c.scale(a0, a1)
    with pytest.raises(c.CreditHold):
        c.scale(a1, a1 * float("inf"))
    mx = torch.finfo(torch.float32).max
    with pytest.raises(c.CreditHold, match="range"):
        c.scale(torch.tensor([[1., 0.]]), torch.tensor([[mx, mx]]))
    for mask, ids in (([[True, False, True]], [[0, 0, 1]]), ([[True]*3], [[0, 1, 2]])):
        with pytest.raises(c.CreditHold):
            c.speaker_patterns(torch.tensor(mask), torch.tensor(ids))


def test_off_native_exact_and_active_step_exception(monkeypatch):
    data = r.synthetic_data(tiny=False)
    native = CandidateRuntime(PRODUCT, data, experiment={}, data_identity={}, git_head=r.HEAD, synthetic=True)
    batch = collate([data["train"][0], data["train"][1]])
    row = native.train_step(batch)
    off = r.make_runtime("OFF", 100, r.HEAD, "OFF", datasets=data)
    seen = []
    h = off.model.register_forward_hook(lambda *_: seen.append(1))
    row_off = off.train_step(batch)
    h.remove()
    assert len(seen) == 2  # Native first-step Dev diagnosis plus the sole train forward.
    assert {k: v for k, v in row.items() if k != "update_seconds"} == {
        k: v for k, v in row_off.items() if k not in ("update_seconds", "credit")}
    for a_param, b_param in zip(native.model.parameters(), off.model.parameters()):
        torch.testing.assert_close(a_param, b_param, atol=0, rtol=0)
        torch.testing.assert_close(a_param.grad, b_param.grad, atol=0, rtol=0)
    active = r.make_runtime("BAL", 100, r.HEAD, "BAL", datasets=data)
    def fail(*_):
        raise RuntimeError("injected before optimizer")
    active.before_update = fail
    with pytest.raises(RuntimeError, match="injected"):
        active.train_step(batch)
    assert active.feedback is None and active.optimizer_steps == 0 and not active.optimizer._optimizer_step_pre_hooks
    active.before_update = None
    assert active.train_step(batch)["step"] == 1


def test_native_domain_and_cpu_numerical_report():
    model = DeepIntegrated003(PRODUCT).eval()
    pair = PTrack(model), PTrack(model.deployment())
    assert synthetic.causal_and_domain(pair[1], synthetic.fixture(torch.device("cpu"))[0])["reset"]
    assert pair[1].initial_state().storage_bytes()["sums"] == 12288
    _, report = r.online_batch(*pair, synthetic.fixture(torch.device("cpu"), lengths=(1, 2, 3, 17, 128))[0])
    assert set(report["scores"]) == {"scan", "step", "fixed_x"}


def test_target_adjoint_probe_uses_native_cpu_entry():
    rt = r.make_runtime("BAL", 100, r.HEAD, "probe", datasets=r.synthetic_data(tiny=False))
    evidence = r.device_probe(rt, 8)
    assert evidence["same_point_adjoint"] == "PASS" and evidence["optimizer_updates"] == 0


def test_scoring_archival_boundaries(task_tmp):
    assert a.performance(705, a.GO_WF) == "STRONG_GO"
    assert a.performance(700, a.GO_WF) == "GO"
    assert a.performance(699, a.V1_WF+.007) == "REVIEW"
    assert a.performance(695, a.V1_WF+.0049) == "STOP"
    assert a.performance(700, a.V1_WF) == "REVIEW"
    assert not a.strict_win({"correct": 705, "weighted_f1": .72}, {"correct": 704, "weighted_f1": .72})
    rows = [{"original": {"D": 2}, "bal": {"D": 1.5}, "rev": {"D": 1.5}, "selected": {"D": 1.5}}] * 950
    missing = {mode: {"D": None} for mode in ("original", "bal", "rev", "selected")}
    assert a.mechanism(rows + [missing]*50, early=True)["pass"]
    assert not a.mechanism(rows[:-1] + [missing]*51, early=True)["pass"]
    assert r.resource_gate({"step_p95_ratios": {"synthetic_step": [1.25]*3, "natural_dev_step": [1.25]*3}})
    assert not r.resource_gate({"step_p95_ratios": {"synthetic_step": [1.25]*3, "natural_dev_step": [1.26]*3}})
    old = task_tmp / "historical_failure.csv"
    old.write_bytes(b"second,first\n1,2\n")
    sha = sha256_file(old)
    assert a.table_columns(old.read_bytes(), ["first", "second"], historical=True) == "P2_LEGACY_COLUMN_ORDER"
    with pytest.raises(ValueError, match="order"):
        a.table_columns(old.read_bytes(), ["first", "second"])
    with pytest.raises(ValueError, match="missing"):
        a.table_columns(b"first\n1\n", ["first", "second"], historical=True)
    assert sha256_file(old) == sha
    ref = {"dialogue_id": "d", "utterance_id": "u", "speaker": 0, "position": 0, "true_label": 0,
           "predicted_label": 0, "logits": [0]*6, "probabilities": [1/6]*6}
    with pytest.raises(ValueError, match="keys"):
        a.paired([ref], [{**ref, "utterance_id": "other"}])


def test_checkpoint_arm_identity_and_no_update_replay(task_tmp):
    data = r.synthetic_data(tiny=False)
    bind = "BOUND"
    off = r.make_runtime("OFF", 100, r.HEAD, bind, datasets=data)
    run = task_tmp / "resume"
    entry = {"path": str(run), "binding": bind, "job": {"epochs": 2, "updates": 2, "targets": None}}
    journal = cli.Journal(task_tmp / "journal.json", entry, off)
    journal.observe()
    train_arm(off, run, epochs=2, stop_after=1)
    original = deepcopy(journal.value)
    path = run / "checkpoints/last_model.pt"
    red = r.make_runtime("BAL", 100, r.HEAD, bind, datasets=data)
    with pytest.raises(ValueError, match="experiment"):
        red.validate_checkpoint(load_checkpoint(path, torch.device("cpu")))
    state = load_checkpoint(path, torch.device("cpu"))
    del state["model_state_dict"]["classifier.0.weight"]
    with pytest.raises(ValueError, match="keys"):
        off.validate_checkpoint(state)
    journal.before(2, 1)
    with pytest.raises(c.CreditHold):
        journal.before(3, 1)
    with pytest.raises(ValueError, match="cannot be replayed"):
        cli.Journal(journal.path, entry, off, resume_sha=sha256_file(journal.path))
    # Simulate a separate preserved atomic-boundary fixture, not rollback of a consumed step.
    safe = task_tmp / "separate_journal.json"
    cli.atomic(safe, original)
    with pytest.raises(ValueError, match="SHA256"):
        cli.Journal(safe, entry, off, resume_sha="0"*64)
    resumed = r.make_runtime("OFF", 100, r.HEAD, bind, datasets=data)
    cli.Journal(safe, entry, resumed, resume_sha=sha256_file(safe)).observe()
    train_arm(resumed, run, epochs=2, resume=True)
    continuous = r.make_runtime("OFF", 100, r.HEAD, bind, datasets=data)
    train_arm(continuous, task_tmp / "continuous", epochs=2)
    for before, after in zip(resumed.model.parameters(), continuous.model.parameters()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    for l, rr in zip(resumed.history[-1]["steps"], continuous.history[-1]["steps"]):
        assert {k: v for k, v in l.items() if k != "update_seconds"} == {k: v for k, v in rr.items() if k != "update_seconds"}


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing error uses WinError")
def test_atomic_journal_replace_retries_same_bytes(task_tmp, monkeypatch):
    target = task_tmp / "journal.json"
    target.write_bytes(b"old")
    replace = Path.replace
    attempts = []

    def briefly_locked(part, destination):
        attempts.append(part)
        if len(attempts) == 1:
            raise PermissionError(13, "fixture sharing violation", str(destination), 32)
        return replace(part, destination)

    monkeypatch.setattr(Path, "replace", briefly_locked)
    cli.atomic_bytes(target, b"new")
    assert target.read_bytes() == b"new" and attempts[0] == attempts[1]


@pytest.mark.parametrize("command", ("help", "refuse-formal", "bad-path", "bad-scope"))
def test_cli_early_rejections(command):
    actions = {"help": ["--help"], "refuse-formal": ["run", "--formal"],
               "bad-path": ["plan", "--synthetic", "--batch-id", "../x"],
               "bad-scope": ["preflight", "--synthetic", "--formal"]}
    extra = [] if command == "bad-path" or command == "help" else ["--batch-id", "refusal"]
    if command != "help":
        extra += ["--experiment-date", "20261213"]
    with pytest.raises(SystemExit) as exc:
        code = cli.main(actions[command] + extra)
        raise SystemExit(code)
    assert exc.value.code == {"help": 0, "refuse-formal": 1, "bad-path": 2, "bad-scope": 2}[command]


def test_real_cli_synthetic_lifecycle():
    batch_id = "bal-ci-" + uuid4().hex[:10]
    common = ["--synthetic", "--batch-id", batch_id, "--experiment-date", "20261213"]

    def invoke(action, *extra, ok=True):
        process = subprocess.run([sys.executable, "-B", "-m", cli.ENTRY, action, *common, *extra],
                                 capture_output=True, text=True, encoding="utf-8", timeout=180)
        if not ok:
            assert process.returncode != 0
            return process.stderr
        assert process.returncode == 0, process.stdout + process.stderr
        return json.loads(process.stdout)

    plan = invoke("plan")
    assert [j["mode"] for j in plan["plan"]["jobs"]] == list(c.MODES)
    descriptor = invoke("preflight")["descriptor_sha"]
    assert "SHA256" in invoke("run", "--receipt", "0"*64, ok=False)
    receipt = ("--receipt", descriptor)
    interrupted = invoke("run", *receipt, "--stop-after", "1")
    assert interrupted["executed"] == 2
    assert invoke("resume-training", *receipt, "--journal-sha", interrupted["journal_sha"])["updates"] == 24
    assert invoke("status")["qualify"] == "PASS"
    core = Path("tmp/MERC-BAL-SOL-001/20261213/merc_v2_bal")
    archived_result = core / "runs" / (batch_id + "_bal_s100") / "result.json"
    original = archived_result.read_bytes()
    archived_result.write_bytes(original + b"\n")
    try:
        assert "SHA256" in invoke("analyze", *receipt, ok=False)
    finally:
        archived_result.write_bytes(original)
    assert invoke("resume-analysis", *receipt)["decision"]["scientific"] == "SYNTHETIC_ONLY"
    assert invoke("best-online", *receipt)["deployment"] == "V100_REQUIRED"
    bundle = invoke("collect", *receipt)
    assert invoke("verify", *receipt, "--archive-sha", bundle["archive_sha"])["verification"] == "PASS"
    with ZipFile(bundle["path"]) as archive:
        files = {name: archive.read(name) for name in archive.namelist() if name != "SHA256SUMS"}
    table = "tables/credit.csv"
    files[table] = b"".join(files[table].splitlines(keepends=True)[:-1])
    summary = cli.decode(files["analysis.json"])
    summary["table_sha256"]["credit"] = a.digest(files[table])
    files["analysis.json"] = a.encode(summary)
    state = cli.decode(files["state.json"])
    state["analysis_sha"] = a.digest(files["analysis.json"])
    best = cli.decode(files["best-online.json"])
    best["analysis_sha"] = state["analysis_sha"]
    files["best-online.json"] = a.encode(best)
    state["best_sha"] = a.digest(files["best-online.json"])
    files["state.json"] = a.encode(state)
    damaged = a.bundle(files)
    with pytest.raises(ValueError, match="mechanism table"):
        a.verify_bundle(damaged, a.digest(damaged), descriptor)
    assert invoke("verify", *receipt, "--archive-sha", "0"*64, ok=False)
    assert len(invoke("status")["failures"]) == 3


def target_receipts():
    clean = dict(argmax_flips=0, blockers=[], raw_outside=0)
    row = {"cases": {name: {"scores": {route: deepcopy(clean) for route in ("scan", "step", "fixed_x")},
                            "blockers": [], "raw_outside": 0}
                     for name in ("dev1", "dev2", "one", "short", "medium", "long")},
           "pressure": {str(j): {"raw": {"outside": 0}, "normalized": {"outside": 0}} for j in range(4)},
           "domain": {**dict.fromkeys(("reset", "state_immutable", "supported_numeric_zero", "all_missing_advanced"), True),
                      "rejections": {"invalid": "rejected"}, "interleaved_dialogues": 2,
                      "numeric": {f"{route}_{case}": {"outside": 0} for route in ("dense", "scan")
                                  for case in ("future", "valid_prefix", "id_rename")}},
           "updates": 6, "status": "PASS"}
    receipts = {mode: {"Best": deepcopy(row), "training_probe": {
        "mode": mode, "same_point_adjoint": "PASS", "optimizer_updates": 0, "shape": [16, 128],
        "reserved": 13 << 30, "tiny_disk_bytes": 1, "probed_forward_backward_seconds": 2.0}} for mode in c.MODES}
    receipts["OFF"]["initial"] = {**deepcopy(row), "updates": 0}
    return receipts


@pytest.mark.parametrize("mode", c.MODES)
def test_target_qualification_contract_is_mode_independent(mode):
    receipts = target_receipts()
    best = receipts[mode]["Best"]
    bag = best["cases"]["long"]
    bag["scores"]["step"]["blockers"] = ["U"]
    bag["blockers"] = [["step", "U"]]
    best["status"] = "HOLD"
    q = cli.qualification_summary(receipts, 128)
    assert (q["training"], q["synthetic_deployment"]) == ("PASS", "HOLD")
    assert q["resource_estimate"]["reserved"] == 13 << 30
    with pytest.raises(ValueError, match="training probe"):
        cli.qualification_summary(receipts, 129)
    bad = deepcopy(receipts)
    bad[mode]["Best"]["domain"]["numeric"]["scan_future"]["outside"] = 1
    with pytest.raises(ValueError, match="causal"):
        cli.qualification_summary(bad, 128)
    bag["scores"]["step"]["argmax_flips"] = 1
    with pytest.raises(ValueError, match="flips"):
        cli.qualification_summary(receipts, 128)


def test_formal_head_gate(monkeypatch):
    child = "c" * 40
    responses = {
        ("rev-list", "--parents", "-n", "1", child): f"{child} {cli.BAL_HEAD}",
        ("diff", "--no-renames", "--name-status", cli.BAL_HEAD, child):
            "\n".join("M\t" + path for path in cli.FIX_FILES),
    }
    monkeypatch.setattr(cli, "git", lambda *args: responses[args])
    monkeypatch.setattr(cli, "FIX01_HEAD", child)
    cli.check_fix_head(child, child)
    with pytest.raises(ValueError, match="direct"):
        cli.check_fix_head(child, cli.BAL_HEAD)
    responses[("diff", "--no-renames", "--name-status", cli.BAL_HEAD, child)] += "\nM\tmodel.py"
    with pytest.raises(ValueError, match="whitelist"):
        cli.check_fix_head(child, child)


def test_head_gate_against_real_git_parent_and_diff(monkeypatch):
    # Use the existing FIX-01 commit as a real Git child in the FIX-02 gate.
    first_fix = cli.FIX01_HEAD
    monkeypatch.setattr(cli, "FIX01_HEAD", cli.BAL_HEAD)
    cli.check_fix_head(first_fix, first_fix)
    with pytest.raises(ValueError, match="direct"):
        cli.check_fix_head(first_fix, "0" * 40)
    monkeypatch.setattr(cli, "FIX02_FILES", cli.FIX02_FILES[:-1])
    with pytest.raises(ValueError, match="whitelist"):
        cli.check_fix_head(first_fix, first_fix)


def test_inherit_audited_descriptor_and_seed_maps(task_tmp, monkeypatch):
    archive = os.environ.get("MERC_BAL_FIX02_AUDIT_ARCHIVE")
    if not archive:
        pytest.skip("MERC_BAL_FIX02_AUDIT_ARCHIVE supplies the independently audited FIX-01 evidence")
    task_tmp = task_tmp.resolve()
    child = "e" * 40
    date, name = cli.LEGACY_BATCH
    args = cli.arguments(["inherit", "--formal", "--batch-id", name, "--experiment-date", date,
                          "--approved-head", child, "--receipt", cli.FIX01_EVIDENCE["descriptor.json"],
                          "--approval-file", "approval.json", "--approval-sha", cli.FIX01_EVIDENCE["run-approval.json"]])
    batch = cli.plan(args)
    base = cli.paths(args)
    manifest = base.manifest_root
    previous = manifest / "fix-01"
    destination = manifest / "fix-02"
    output = base.analysis_root / (name + ".zip")
    with tarfile.open(archive) as outer:
        inner = next(m for m in outer if m.name.endswith(".tar.gz"))
        with tarfile.open(fileobj=io.BytesIO(outer.extractfile(inner).read())) as audit:
            members = {m.name.split("/", 1)[1]: audit.extractfile(m).read()
                       for m in audit.getmembers() if m.isfile()}
    before_raw = members["evidence/fix-01/state.json"]
    raw = members["evidence/fix-01/descriptor.json"]
    old = a.decode(raw)
    source = deepcopy(old["source"])
    source["head"] = child
    for path in cli.FIX02_FILES:
        source["files_sha256"][path] = a.digest(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    monkeypatch.chdir(task_tmp)
    monkeypatch.setattr(r, "ROOT", task_tmp)
    previous.mkdir(parents=True)
    for path, body in ((previous / "state.json", before_raw), (previous / "descriptor.json", raw),
                       (Path("approval.json"), members["previous/run-approval.json"]),
                       *((manifest / n, members["evidence/" + n]) for n in cli.LEGACY_SHA)):
        path.write_bytes(body)
    cert = cli.read(previous / "descriptor.json")["certificate"]
    live = {field: cert[field] for field in r.LIVE_CERTIFICATE_FIELDS}
    for field in ("rng_chains", "tapes"):
        integers = {int(seed): sha for seed, sha in live[field].items()}
        assert set(integers) == {42, 100, 2024, 2026, 3407}
        assert cli.json_identity(integers) != cli.json_identity(cert[field])
        live[field] = r.seed_digests(integers)
    cli.atomic(Path("live.json"), live)
    r.validate_history_certificate(cli.read(Path("live.json")), cert)
    live["tapes"]["100"] = "0" * 64
    with pytest.raises(ValueError, match="historical assets"):
        r.validate_history_certificate(live, cert)
    job = batch["jobs"][0]["id"]
    journal = previous / (job + ".journal.json")
    journal.write_bytes(b"{}")
    with pytest.raises(ValueError, match="existing run or journal"):
        cli.inherit_fix01(args, batch, source, manifest, destination, output)
    assert not (destination / "state.json").exists()
    journal.unlink()
    changed = deepcopy(source)
    changed["files_sha256"].pop(next(iter(changed["files_sha256"])))
    with pytest.raises(ValueError, match="loaded closure"):
        cli.inherit_fix01(args, batch, changed, manifest, destination, output)
    receipt = cli.inherit_fix01(args, batch, source, manifest, destination, output)
    assert cli.inherit_fix01(args, batch, source, manifest, destination, output) == receipt
    new = cli.independent(destination / "descriptor.json", receipt["descriptor_sha"])
    state = cli.read(destination / "state.json")
    assert state == {**a.decode(before_raw), "descriptor_sha": receipt["descriptor_sha"]}
    assert state["failures"][0]["priority"] == "P1" and state["gpu_seconds"] == 166.6671109199524
    assert new["qualification"] == old["qualification"] and new["certificate"] == cert
    for parent, entry in zip(old["arms"], new["arms"]):
        assert entry["binding"] != parent["binding"] and entry["tape"] == parent["tape"]
        reconstructed = deepcopy(entry["recipe"])
        reconstructed["git_head"] = cli.FIX01_HEAD
        reconstructed["runtime"]["experiment"]["binding"] = parent["binding"]
        assert reconstructed == parent["recipe"]
    prefix = "arms/qualification/"
    files = {prefix + "fix01-descriptor.json": raw, prefix + "fix01-state.json": before_raw,
             prefix + "fix01-run-approval.json": Path("approval.json").read_bytes(),
             prefix + "run-approval.json": (destination / "run-approval.json").read_bytes()}
    a.verify_inheritance(files, new, state, receipt["descriptor_sha"])
    assert (previous / "descriptor.json").read_bytes() == raw and (previous / "state.json").read_bytes() == before_raw


def fixture_predictions(correct):
    rows = []
    for i in range(980):
        dialogue, turn = divmod(i, 49)
        label = i % 6
        pred = label if i < correct else (label + 1) % 6
        logits = [float(k == pred) for k in range(6)]
        p = np.exp(logits) / np.exp(logits).sum()
        rows.append(dict(utterance_id=f"u{i}", dialogue_id=f"d{dialogue}", position=turn, speaker=turn % 2,
                         true_label=label, predicted_label=pred, logits=logits, probabilities=p.tolist()))
    return rows


@pytest.mark.parametrize("best_fails", (False, True))
def test_formal_screen_uses_original_ledger_and_real_archive(monkeypatch, best_fails):
    # Leave room for original batch IDs and atomic journal names on Windows.
    task_tmp = Path("tmp") / ("bal-formal-" + uuid4().hex[:8])
    task_tmp.mkdir(parents=True)
    child = "c" * 40
    monkeypatch.setattr(cli, "FIX01_HEAD", child)
    date, batch_id = cli.LEGACY_BATCH
    common = ["--formal", "--experiment-date", date, "--batch-id", batch_id, "--approved-head", child]
    monkeypatch.setattr(cli, "paths", lambda args, run_id=None: cli.resolve_output_paths(
        output_base=task_tmp, experiment_date=args.experiment_date, experiment_group=cli.GROUP,
        batch_id=args.batch_id, run_id=run_id))
    monkeypatch.setattr(cli, "sources", lambda args, batch: {"head": child, "fixture": True})
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **_: command[-2:] == [cli.GUARD, "multidag"])
    environment = {"device_uuid": "MOCK_ONLY", "gpu": "FIXTURE"}
    device = torch.device("cpu")
    monkeypatch.setattr(cli, "target_environment", lambda: (device, environment))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 << 30, 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(cli, "configure_online", lambda: None)
    monkeypatch.setattr(cli, "target_suite", lambda *_: pytest.fail("original synthetic qualification was repeated"))
    args = cli.arguments(["plan", *common])
    batch = cli.plan(args)
    base = cli.paths(args)
    manifest = base.manifest_root
    manifest.mkdir(parents=True)
    legacy = cli.initial_state(args, batch, base.analysis_root / (batch_id + ".zip"), None)
    legacy.update(qualify="FAILED", gpu_seconds=104.3661835193634,
                  run_paths=[cli.paths(args, j["id"]).run_root.as_posix() for j in batch["jobs"]])
    cli.atomic(manifest / "descriptor.json", {"plan": batch, "source": {"head": cli.BAL_HEAD},
                                            "qualification": "FAILED", **cli.HOLD})
    legacy["descriptor_sha"] = sha256_file(manifest / "descriptor.json")
    cli.atomic(manifest / "state.json", legacy)
    receipts = target_receipts()
    receipts["SCALE"]["Best"]["cases"]["long"]["blockers"] = [["step", "U"]]
    receipts["SCALE"]["Best"]["cases"]["long"]["scores"]["step"]["blockers"] = ["U"]
    receipts["SCALE"]["Best"]["status"] = "HOLD"
    result_shas = {}
    for mode in c.MODES:
        run = manifest / ("qualification_" + mode.lower())
        (run / "checkpoints").mkdir(parents=True)
        experiment = {"arm": mode, "mode": mode, "seed": 100, "protocol": r.SCHEMA, "binding": "TARGET_SYNTHETIC_ONLY"}
        cli.atomic(run / "run_identity.json", {"git_head": r.HEAD, "expected_epochs": 3, "initialization": {},
                   "runtime": {"experiment": experiment, "synthetic_only": True}})
        checkpoints = {}
        for name in ("best_model.pt", "last_model.pt", "deploy_state_dict.pt"):
            path = run / "checkpoints" / name
            path.write_bytes(mode.encode())
            checkpoints[name] = path
        cli.atomic(run / "result.json", {"experiment": experiment, "initialization": {}, "endpoint_epoch": 3,
                   "optimizer_steps": 6, "synthetic_only": True,
                   "checkpoints": {k: sha256_file(p) for k, p in checkpoints.items()},
                   "checkpoint_paths": {k: p.as_posix() for k, p in checkpoints.items()}, **cli.HOLD})
        result_shas[mode] = sha256_file(run / "result.json")
        receipts[mode]["training_probe"]["tiny_disk_bytes"] = cli.disk_bytes(run, allocated=False)
    cli.atomic(manifest / "target_qualification.json", receipts)
    weights = {path: sha256_file(path) for path in manifest.glob("qualification_*/checkpoints/*.pt")}
    original = {name: sha256_file(manifest / name) for name in cli.LEGACY_SHA}
    monkeypatch.setattr(cli, "LEGACY_SHA", original)
    proof = task_tmp / "proof.json"
    cli.atomic(proof, {"contract": cli.FIX, "original_head": cli.BAL_HEAD, "legacy_sha256": original,
                       "environment": environment, "provenance_reference": "mock event fixture",
                       "synthetic_result_sha256": result_shas})
    reuse = ["--reuse-proof", str(proof), "--reuse-proof-sha", sha256_file(proof)]

    def invoke(action, *extra):
        stage = cli.arguments([action, *common, *extra])
        if action in cli.GPU_ACTIONS:
            authorization = task_tmp / (action + ".approval.json")
            cli.atomic(authorization, cli.approval(stage, batch))
            stage.approval_file, stage.approval_sha = authorization, sha256_file(authorization)
        return cli.dispatch(stage)

    with pytest.raises(ValueError, match="original formal|original date"):
        invoke("preflight")
    proof_args = cli.arguments(["resume-preflight", *common, *reuse])
    _, original_receipts = cli.legacy_evidence(args, batch, manifest)
    assert cli.legacy_reuse(proof_args, manifest, original_receipts, environment, 128)[0]["environment"] == environment
    assert cli.legacy_reuse(proof_args, manifest, original_receipts, dict(environment, device_uuid="other"), 128) is None
    bad_proof_args = cli.arguments(["resume-preflight", *common, "--reuse-proof", str(proof), "--reuse-proof-sha", "0"*64])
    assert cli.legacy_reuse(bad_proof_args, manifest, original_receipts, environment, 128) is None
    assert invoke("status")["fix_01"] == "RESUME_PREFLIGHT_PENDING"
    original_receipt = manifest / "target_qualification.json"
    raw_receipt = original_receipt.read_bytes()
    original_receipt.write_bytes(raw_receipt + b"\n")
    try:
        with pytest.raises(ValueError, match="SHA256"):
            invoke("resume-preflight")
    finally:
        original_receipt.write_bytes(raw_receipt)
    assert not (manifest / "fix-01").exists()
    train_batches = [{"sha256": f"batch{i}", "valid_targets": 690,
                      "dialogue_ids": [f"t{j}" for j in range(i * 14, (i + 1) * 14 + (2 if i == 6 else 0))]}
                     for i in range(7)]
    tape = {"train": {str(i): train_batches for i in range(1, 31)}, "dev": {"1": [{"sha256": "mock-dev"}]}}
    baseline = fixture_predictions(700)
    data = {"train": object(), "dev": object()}
    history = ({}, {"100": tape}, {100: {"predictions": baseline, "e30_predictions": baseline, "best": {}, "curve": []}}, {})
    calls = []
    def certified_inputs(args, *, verify_weights):
        assert args is cli.HISTORICAL
        calls.append(verify_weights)
        fields = dict.fromkeys(r.LIVE_CERTIFICATE_FIELDS, {})
        seeds = {seed: cli.json_identity(seed) for seed in (42, 100, 2024, 2026, 3407)}
        fields.update(structure={"max_train_length": 128, "max_dev_length": 49},
                      tapes=r.seed_digests(seeds), rng_chains=r.seed_digests(seeds))
        if verify_weights:
            fields.update(five_seed_archive={}, weight_certificates={})
        return data, history, fields
    monkeypatch.setattr(r, "certified_history", certified_inputs)

    make_runtime = r.make_runtime
    device_probe = r.device_probe
    probed = []
    def runtime(mode, seed, head, binding, *, datasets=None, history=None, device="cpu"):
        if history is None:
            assert datasets is None and head == child and binding == "TARGET_SYNTHETIC_ONLY"
            return make_runtime(mode, seed, head, binding, device=device)
        assert datasets is data and seed in (100, *r.EXTENSION["seeds"]) and head == child and history is not None
        experiment = {"mode": mode, "seed": seed, "binding": binding}
        rt = SimpleNamespace(identity={"experiment": experiment}, experiment=experiment, git_head=head,
                             initialization={"first_update_rng": {}}, steps_per_epoch=7, optimizer_steps=0,
                             pairing={"population": {"train": {"utterances": 4830}},
                                      "dev": {"batch_sha256": ["mock-dev"]},
                                      "train": {ep: {"batch_sha256": [x["sha256"] for x in train_batches]} for ep in tape["train"]}})
        rt.audit_sampler = lambda *, epochs: tape
        rt.rng_chain = [["fixture seed initialization"]]
        rt.save_epoch = lambda last: last.write_text(str(rt.epoch), encoding="ascii")
        return rt

    def probe(rt, length):
        assert rt.device == device and length == 128 and rt.optimizer_steps == 0
        probed.append(rt.experiment["mode"])
        prior_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            result = device_probe(rt, length)
        finally:
            torch.set_num_threads(prior_threads)
        assert rt.optimizer_steps == 0 and result["optimizer_updates"] == 0
        return {**result, "reserved": 14 << 30}  # Mock only the CUDA memory reading.

    monkeypatch.setattr(r, "make_runtime", runtime)
    monkeypatch.setattr(r, "device_probe", probe)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *a, **kw: pytest.fail("preflight stepped AdamW"))
    monkeypatch.setattr(r, "first_shape", lambda rt, sampled: ["fixture", sampled["dev"]])
    monkeypatch.setattr(cli, "train_arm", lambda *a, **kw: pytest.fail("preflight repeated synthetic training"))
    receipt = invoke("resume-preflight")["descriptor_sha"]
    record = invoke("status")
    directory = manifest / "fix-01"
    descriptor = cli.read(directory / "descriptor.json")
    qualification = descriptor["qualification"]
    assert qualification["synthetic_deployment"] == "HOLD" and qualification["training"] == "PASS"
    assert qualification["training_evidence"] == "CURRENT_ZERO_UPDATE_PROBES"
    assert qualification["resource_estimate"]["reserved"] == 14 << 30
    assert qualification["current_causal"]["reset"]
    assert descriptor["environment"] == environment
    assert probed == list(c.MODES)
    assert not (directory / "reuse-proof.json").exists()
    assert not any(directory.glob("qualification_*"))
    assert record["original_gpu_seconds"] == legacy["gpu_seconds"] <= record["gpu_seconds"] < 7200
    assert record["disk_bytes_current"] >= sum(p["training_probe"]["tiny_disk_bytes"] for p in receipts.values())
    with pytest.raises(ValueError, match="sealed"):
        invoke("resume-preflight")

    started = []
    def train(rt, run, *, epochs, resume, stop_after):
        assert epochs == 30 and stop_after is None
        mode = rt.experiment["mode"]
        started.append((mode, resume))
        last = run / "checkpoints/last_model.pt"
        if not resume:
            last.parent.mkdir(parents=True)
            cli.atomic(run / "run_identity.json", cli._epoch_identity(rt, epochs))
        preds = fixture_predictions(760 if mode == "BAL" else 710)
        summary = a.summarize(preds)
        metrics = {k: summary[k] for k in a.FIELDS}
        metrics["valid_target_count"] = 980
        rows = []
        rng = cli.json_identity({})
        for ep in range(1, epochs + 1):
            steps = []
            for i, job in enumerate(train_batches, 1):
                step = (ep - 1) * 7 + i
                n = job["valid_targets"]
                ids = job["dialogue_ids"]
                credit = {key: None for key in a.COLUMNS["credit"][7:]}
                credit.update(map_sha256="0"*64, original={"D": 2.0, "norm": 1., "first_share": .5},
                              bal={"D": 1.0, "norm": 1., "first_share": .5})
                credit.update(selected=credit["bal"], rev=credit["original"])
                credits = [{**credit, "n": turns} for turns in
                           [n // len(ids) + int(j < n % len(ids)) for j in range(len(ids))]]
                if not resume or ep > 1:
                    rt.before_update(step, n)
                    rt.optimizer_steps = step
                    rt.after_update(step, n)
                steps.append({"step": step, "valid_targets": n, "denominators": {"hard_ce": n},
                              "rng_before_sha256": rng, "rng_after_sha256": rng, "credit": credits,
                              "dropout": [{"shape": [len(ids), 128, 300], "training": True}]})
            rows.append({"epoch": ep, "steps": steps, "dev": metrics, "fit": {**metrics, "valid_target_count": 4830}})
            rt.epoch = ep
            if not resume or ep > 1:
                rt.save_epoch(last)
            if started == [("BAL", False)]:
                raise RuntimeError("fixture interruption after committed epoch")
        checkpoints = {name: run / "checkpoints" / name
                       for name in ("best_model.pt", "last_model.pt", "deploy_state_dict.pt")}
        for name, path in checkpoints.items():
            if path != last:
                path.write_bytes(mode.encode())
        endpoint = {"predictions": preds, "metrics": metrics}
        result = {"experiment": rt.experiment, "initialization": rt.initialization, "synthetic_only": False,
                  "optimizer_steps": 210, "parameter_count": 2326402, "deployment_parameter_count": 2325238,
                  "history": rows, "best_epoch": 1, "endpoint_epoch": 30, "Best": endpoint, "E30": endpoint,
                  "batch_pairing": rt.pairing, "checkpoints": {k: sha256_file(p) for k, p in checkpoints.items()},
                  "checkpoint_paths": {k: p.as_posix() for k, p in checkpoints.items()}, **cli.HOLD}
        cli.atomic(run / "result.json", result)
        return result
    monkeypatch.setattr(cli, "train_arm", train)
    bound = ["--receipt", receipt]
    with pytest.raises(RuntimeError, match="fixture interruption"):
        invoke("run", *bound)
    status = invoke("status")
    arm = status["arms"][batch["jobs"][0]["id"]]["live_journal"]
    assert arm["executed"] == 7
    assert invoke("resume-training", *bound, "--journal-sha", arm["sha256"])["updates"] == 630
    assert started == [("BAL", False), ("BAL", True), ("REV", False), ("SCALE", False)]
    file = Path(descriptor["arms"][0]["path"]) / "result.json"
    raw = file.read_bytes()
    file.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        invoke("analyze", *bound)
    file.write_bytes(raw)
    decision = invoke("resume-analysis", *bound)
    assert decision["decision"]["scientific"] == "BEST_ONLINE_ELIGIBLE"
    with pytest.raises(ValueError, match="authorization"):
        invoke("collect", *bound)
    if best_fails:
        def fail_online(*args):
            raise RuntimeError("fixture Best device failure after authorization")

        monkeypatch.setattr(r, "best_online", fail_online)
        with pytest.raises(RuntimeError, match="fixture Best device failure"):
            invoke("best-online", *bound, "--analysis-sha", decision["analysis_sha"])
        status = invoke("status")
        assert status["best_attempted"] and status["best_status"] == "FAILED" and status["deployment"] == "HOLD"
        bundle = invoke("collect", *bound)
        verified = invoke("verify", *bound, "--archive-sha", bundle["archive_sha"])
        assert verified["scientific"] == "BEST_ONLINE_ELIGIBLE"
        with ZipFile(bundle["path"]) as archive:
            assert "best-online.json" not in archive.namelist()
            assert json.loads(archive.read("state.json"))["failures"][-1]["stage"] == "best-online"
        return
    monkeypatch.setattr(r, "best_online", lambda rt, run, result, tape, seed, history, certificate, budget: {
        "arms": {"BAL": {"00": fixture_predictions(740)}, "V1": {"00": fixture_predictions(690)}},
        "deployment": "PASS"})
    best = invoke("best-online", *bound, "--analysis-sha", decision["analysis_sha"])
    assert best["deployment"] == "PASS"
    bundle = invoke("collect", *bound)
    with ZipFile(bundle["path"]) as archive:
        qualification_root = "arms/qualification/"
        for name, archived in (("state.json", "legacy_state.json"), ("descriptor.json", "legacy_descriptor.json"),
                               ("target_qualification.json", "target_qualification.json")):
            assert archive.read(qualification_root + archived) == (manifest / name).read_bytes()
        assert qualification_root + "reuse-proof.json" not in archive.namelist()
        files = {name: archive.read(name) for name in archive.namelist() if name != "SHA256SUMS"}
    changed = a.decode(files["best-online.json"])
    changed["analysis_sha"] = "0" * 64
    files["best-online.json"] = a.encode(changed)
    archived_state = a.decode(files["state.json"])
    archived_state["best_sha"] = a.digest(files["best-online.json"])
    files["state.json"] = a.encode(archived_state)
    corrupt = a.bundle(files)
    with pytest.raises(ValueError, match="receipt binding"):
        a.verify_bundle(corrupt, a.digest(corrupt), receipt)
    verified = invoke("verify", *bound, "--archive-sha", bundle["archive_sha"])
    assert verified["scientific"] == "AWAITING_EXTENSION_REVIEW"
    assert calls == [True, False, False, False]
    assert original == {name: sha256_file(manifest / name) for name in original}
    assert weights == {path: sha256_file(path) for path in weights}

    # Verify the collected screen at the real extension interface, and run its
    # fresh-target controller with a fake GPU receipt. No extension arm is trained.
    for seed in r.EXTENSION["seeds"]:
        history[1][str(seed)] = tape
        history[2][seed] = history[2][100]
    def fresh_target(device, root, state, shape):
        assert device == torch.device("cpu") and state["gpu_seconds"] == 0 and shape == 128
        cli.atomic(root / "target_qualification.json", receipts)
        return receipts
    monkeypatch.setattr(cli, "target_suite", fresh_target)
    extension = cli.arguments(["preflight", "--formal", "--round", "extension", "--batch-id", "extension-fixture",
                               "--experiment-date", date, "--approved-head", child, "--prior-screen", bundle["path"],
                               "--prior-sha", bundle["archive_sha"], "--prior-descriptor-sha", receipt])
    authorization = task_tmp / "extension.approval.json"
    cli.atomic(authorization, cli.approval(extension, cli.plan(extension)))
    extension.approval_file, extension.approval_sha = authorization, sha256_file(authorization)
    assert cli.dispatch(extension)["arms"] == 12
    extension_desc = cli.read(cli.paths(extension).manifest_root / "descriptor.json")
    assert extension_desc["qualification"]["synthetic_deployment"] == "HOLD"
    assert extension_desc["prior"]["decision"]["scientific"] == "AWAITING_EXTENSION_REVIEW"
