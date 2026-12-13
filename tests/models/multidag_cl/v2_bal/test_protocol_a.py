"""Independent coefficient/adjoint oracles and the actual BAL entry points."""

from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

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
        return json.loads(process.stdout[process.stdout.find("{"):])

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
    assert invoke("verify", *receipt, "--archive-sha", "0"*64, ok=False)
    assert len(invoke("status")["failures"]) == 3
