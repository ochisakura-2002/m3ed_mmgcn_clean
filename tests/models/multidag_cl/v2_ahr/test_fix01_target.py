"""FIX-01 target wiring regression. All report and input fixtures are synthetic."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from models.experimental.v2_ahr import folded
from models.experimental.v2_ahr.online import Session
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import encode
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_ahr import best_online, folded_target, target_receipt, v100
from scripts.runtime.multidag_cl_v2_ahr.folded_evidence import observe_folded, score_folded
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import prepare
from scripts.runtime.multidag_cl_v2_ahr.reference import digest
from scripts.workflows.benchmarks import run_merc_ahr_protocol_a as cli

DATE = "20261212"
HEAD = "a" * 40
ENV = {"gpu": "synthetic-fixture-device", "torch": "synthetic-fixture-build"}
SOURCES = {"fixture.py": "b" * 64}


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def folder():
    path = Path("tmp/MERC-AHR-SOL-001-fix-01") / ("test_" + uuid4().hex[:10])
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_resource_probe_calls_real_backward_outside_inference(monkeypatch):
    fixture, make_model = v100.fixture, v100.make_model
    forwards, gradients, timings = [], [], []
    for name in ("empty_cache", "synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 << 30, 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 200)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 150)

    def reduced(device, *, lengths, **kwargs):
        if len(lengths) > 1:
            assert lengths == (128,) * 16
            assert not torch.is_inference_mode_enabled()
            lengths = (2, 3)
        return fixture(device, lengths=lengths, **kwargs)

    def instrumented(arm):
        model = make_model(arm)
        def record(_module, _args, output):
            forwards.append((arm, torch.is_inference_mode_enabled(), output.logits_ta.grad_fn is not None))
            output.logits_ta.register_hook(lambda grad: gradients.append((arm, bool(grad.isfinite().all()))))
        model.register_forward_hook(record)
        return model

    class TinyState:
        def storage_bytes(self):
            return {"sums": 12288}

    class TimingOnly:
        def initial_state(self):
            return TinyState()

        def step(self, state, **inputs):
            timings.append(torch.is_inference_mode_enabled())
            return None, state

    monkeypatch.setattr(v100, "fixture", reduced)
    monkeypatch.setattr(v100, "make_model", instrumented)
    report = v100.resource_probe({arm: (None, TimingOnly()) for arm in v100.ARMS}, torch.device("cpu"))
    assert forwards == [(arm, False, True) for arm in v100.ARMS]
    assert gradients == [(arm, True) for arm in v100.ARMS]
    assert timings and all(timings)
    assert report["headroom_pass"] and all(row["finite_gradients"] for row in report["B16_L128_training_memory"].values())
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference mode"):
        v100.training_memory(torch.device("cpu"))


def report_fixture(batch, plan_sha, *, raw=False, hold=False, resource_hold=False):
    metric = {"values": 1, "outside": 0, "max_tolerance_ratio": 0.1}
    stress = {"values": 2048 * 2 * 384, "outside": 0, "max_tolerance_ratio": 0.1}
    domains = {"interleaved_dialogues": 2, "state_immutable": True, "reset": True, "rejections": {"bad_state": "rejected"}}
    runs = {}
    counted_raw = 0
    for weights in ("initial", "synthetic_checkpoint"):
        arms = {}
        for arm in v100.ARMS:
            errors = {key: dict(metric) for key in ("U", "C", "anchor_logits", "difference", "increment", "logits",
                      "probabilities", *(f"{k}{i}" for k in ("c", "H", "M") for i in range(1, 5)),
                      *(f"{k}_{i}" for k in ("normalized", "raw") for i in range(4)))}
            blocked = hold and arm == "AHR"
            warn = raw and arm == "AHR"
            if blocked:
                errors["logits"].update(outside=1, max_tolerance_ratio=1.1)
            if warn:
                errors["raw_0"].update(outside=1, max_tolerance_ratio=1.1)
            widths = {"U": 1920, "C": 1920, "difference": 300, "logits": 6, "probabilities": 6,
                      "anchor_logits": 6, "increment": 6, **{f"c{i}": 1 for i in range(1, 5)}}
            def routes(count):
                row = {"errors": {key: {**value, "values": count * widths.get(key, 768)} for key, value in errors.items()},
                       "argmax_flips": 0, "blockers": ["logits"] if blocked else [], "raw_outside": int(warn)}
                return {route: row for route in ("scan", "step", "fixed_x")}
            regular = {case: routes(count) for case, count in target_receipt.REGULAR_TARGETS.items()}
            prefixes = {case: routes(int(case.rsplit("/", 1)[-1])) for case in target_receipt.PREFIXES}
            counted_raw += int(warn) * 3 * (len(regular) + len(prefixes))
            arms[arm] = {"regular": regular, "prefixes": prefixes, "domain": domains,
                         "stress": {str(i): {"raw": stress, "normalized": stress} for i in range(4)}}
        runs[weights] = {"arms": arms}
    ratio = 1.3 if resource_hold else 1.1
    timings = [{"order": order, "arms": {"OFF": {"turn_seconds": [1.] * 12800},
                                        "AHR": {"turn_seconds": [ratio] * 12800}}}
               for order in ("AB", "BA", "AB")]
    card = {"optimizer_updates": 0, "shape": [16, 128], "finite_gradients": True,
            "denominators": {"hard_ce": 2048}, "forward_backward_seconds": 0.5,
            "required_free_bytes": 2 << 30, "free_before_bytes": 3 << 30, "headroom_lower_bound_bytes": 2 << 30}
    return {"schema": "ahr_v100_synthetic_v2", "scope": "V100_SYNTHETIC_ONLY", "date": DATE, "batch": batch,
            "head": HEAD, "environment": ENV, "source_sha256": SOURCES, "plan_sha": plan_sha,
            "atol": v100.ATOL, "rtol": v100.RTOL, "numeric_settings": target_receipt.ONLINE_SETTINGS,
            "cpu_status": "NUMERICAL_HOLD", "real_inputs": 0, "real_updates": 0, "frozen": {"raw_pass": True},
            "models": runs, "blockers": [], "raw_outside": counted_raw, "raw_status": "WARN" if raw else "PASS",
            "numerical": "NUMERICAL_HOLD" if hold else "NUMERICAL_READY", "resource_status": "HOLD" if resource_hold else "PASS",
            "resources": {"shape": [1, 128], "warmup": 20, "repeats": 100, "mode": "unfolded_native",
                          "reports": timings, "ratios": [ratio] * 3, "matched_latency_pass": not resource_hold,
                          "headroom_pass": True, "passed": not resource_hold,
                          "B16_L128_training_memory": {arm: card for arm in v100.ARMS}}}


@pytest.mark.parametrize("weight", ["initial", "synthetic_checkpoint"])
def test_folded_roundtrip_and_actual_native_dense_comparison(weight):
    original = v100.make_model("AHR").eval()
    provenance = {}
    if weight == "synthetic_checkpoint":
        snapshot, provenance = v100.synthetic_checkpoint()
        original.load_state_dict(snapshot, strict=True)
    before = folded.parameter_sha(original.state_dict())
    raw, seal = folded_target.make_artifact(original, weight, provenance.get("serialized_sha256"))
    meta = seal["identity"]
    online = folded.load(raw, expected_sha256=seal["sha256"], expected_identity=meta)
    assert before == folded.parameter_sha(original.state_dict()) == meta["source_parameters_sha256"]
    assert all(not p.requires_grad for p in online.model.parameters())
    w = original.classifier[0].weight.double().split(384, dim=1)
    for i, relation in enumerate(original.base.graph_core.readouts):
        s, o = (w[i + 1] @ relation.weight.double()).float().chunk(2, dim=1)
        assert torch.equal(online.model.readout.same.split(384, dim=1)[i], s)
        assert torch.equal(online.model.readout.other.split(384, dim=1)[i], o)
    assert sum(p.numel() for p in online.model.parameters()) == 1608694
    payload = torch.load(BytesIO(raw), weights_only=True)
    assert not any("graph_core" in name or "auxiliary" in name for name in payload["weights"])
    with pytest.raises(ValueError, match="state keys differ"):
        original.load_state_dict(payload["weights"])
    with pytest.raises(ValueError, match="artifact SHA256"):
        folded.load(raw + b"x", expected_sha256=seal["sha256"], expected_identity=meta)
    with pytest.raises(ValueError, match="provenance"):
        folded.load(raw, expected_sha256=seal["sha256"], expected_identity={**meta, "seed": 42})
    payload["weights"]["readout.same"][0, 0] += 1
    edited = BytesIO()
    torch.save(payload, edited)
    with pytest.raises(ValueError, match="parameter SHA256"):
        folded.load(edited.getvalue(), expected_sha256=digest(edited.getvalue()), expected_identity=meta)
    inputs, _ = v100.fixture(torch.device("cpu"), lengths=(8, 5))
    reference = v100.adapter(original)
    scores = score_folded(observe_folded(reference, online, inputs))
    native = v100.score_paths(v100.observe_native(reference, v100.adapter(original.deployment()), inputs))
    for name, route in scores.items():
        assert route["argmax_flips"] == 0
        assert set(route["blockers"]) <= set(native[name]["blockers"])
        assert {"a_C", "a_U", "difference", "logits", "probabilities"} <= route["errors"].keys()
        assert set(route["diagnostic_errors"]) == {"U", "C"}

    def perturb(_module, _args, out):
        y, a_c, a_u, delta, direct = out
        return y, a_c + 0.001, a_u + 0.001, delta, direct

    with torch.inference_mode():
        handle = online.model.readout.register_forward_hook(perturb)
        try:
            scores = score_folded(observe_folded(reference, online, inputs))
        finally:
            handle.remove()
    assert all({"a_C", "a_U"} <= set(row["blockers"]) and "logits" not in row["blockers"] for row in scores.values())
    turn = v100.step_rows(inputs)[0][3]
    first = Session.start(online, "first")
    second = Session.start(online, "second")
    with pytest.raises(ValueError, match="wrong stream"):
        first.advance(online, stream_id="second", model_hash=second.model_hash, sequence=0, **turn)
    with pytest.raises(ValueError, match="sequence"):
        first.advance(online, stream_id="first", model_hash=first.model_hash, sequence=1, **turn)
    direct, advanced = first.advance(online, stream_id="first", model_hash=first.model_hash, sequence=0, **turn)
    assert advanced.state.storage_bytes()["sums"] == 12288
    assert torch.equal(direct, online.step(online.initial_state(), **turn)[0])
    # A count of 17 with zero-valued past is legal and still uses its actual position.
    late = type(first.state)(first.state.sums, 17, (turn["speaker_id"],))
    logits, _, view = online.step(type(late)(late.sums, late.count, late.speakers,
                                           late.sums.new_zeros(2, 4, dtype=torch.bool)), **turn, observe=True)
    assert view.strict_history.count_nonzero() == 0
    with torch.inference_mode():
        anchor = online.model.readout.anchor(view.h0) + online.model.readout.output.bias
    assert torch.equal(logits, anchor)


@pytest.fixture
def folded_report(folder, monkeypatch):
    root = Path.cwd() / folder / "folded"
    monkeypatch.setattr(folded_target, "TARGET_ROOT", root)
    args = cli.arguments(["preflight", "--arm", "AHR", "--experiment-date", DATE, "--batch-id", "new-target"])
    batch = cli.plan(args)
    bind = {"head": HEAD, "plan_sha": json_identity(batch), "sources": SOURCES, "deployment_gate": folded.SCHEMA}
    report = report_fixture(args.batch_id, bind["plan_sha"], raw=True)
    report.update(schema=folded_target.REPORT_SCHEMA, scope="V100_FOLDED_SYNTHETIC_ONLY", parent=folded_target.PARENT,
                  checkpoint_provenance={"serialized_sha256": "2" * 64},
                  folded_layout={"parameters": 1608694, "matrix_mac": 2156520, "main_state_bytes": 12288})
    path = folded_target.location(DATE, args.batch_id)
    folded_target.reserve_attempt(path.parent, bind, args)
    original = v100.make_model("AHR").eval()
    parent = {"checkpoint_provenance": report["checkpoint_provenance"], "models": {}}
    for label, model in report["models"].items():
        model["identity"] = {"shared": "fixture", "anchor_sha256": "3" * 64}
        target = model["arms"]["AHR"]
        target["domain"] = {**target["domain"], "zero_history_later_turn": True, "session_binding": True,
                            "rejections": {key: "rejected" for key in ("wrong_stream", "wrong_deployment",
                                                                      "repeated_sequence")}}
        for section in ("regular", "prefixes"):
            for routes in target[section].values():
                removed = routes.pop("fixed_x")
                report["raw_outside"] -= removed["raw_outside"]
                for name in ("scan", "step"):
                    row = deepcopy(routes[name])
                    errors = row["errors"]
                    row["diagnostic_errors"] = {key: errors.pop(key) for key in ("U", "C")}
                    errors.update({key: dict(errors["difference"]) for key in ("a_C", "a_U")})
                    routes[name] = row
        parent["models"][label] = {"identity": model["identity"]}
        raw, model["artifact"] = folded_target.make_artifact(
            original, label, report["checkpoint_provenance"]["serialized_sha256"])
        path.with_name(f"{label}.folded.pt").write_bytes(raw)
    monkeypatch.setattr(folded_target, "parent_evidence", lambda: parent)
    report["resources"].update(mode=folded_target.RESOURCE_MODE,
                               timed_weights=folded_target.timing_identity(report["models"]["synthetic_checkpoint"]))
    for group in report["resources"]["reports"]:
        for item in group["arms"].values():
            item["state"] = {"sums": 12288, "support": 0}
    return path, args, bind, batch, report


def test_folded_receipt_summary_preflight_and_refusals(folded_report, monkeypatch, capsys):
    path, args, bind, batch, report = folded_report
    args.accept_raw_warning = True
    def issue(value):
        cli.atomic(path, value)
        args.target_receipt_sha = digest(path.read_bytes())
    issue(report)
    assert folded_target.main(["--summary", "--experiment-date", DATE, "--batch-id", args.batch_id,
                               "--approved-head", HEAD, "--receipt-sha", args.target_receipt_sha]) == 0
    assert "V100_FOLDED_SYNTHETIC_RAW_REVIEW" in capsys.readouterr().out
    result = target_receipt.certify(args, bind, ENV, True)
    assert result["step_p95_ratios"] == [1.1] * 3
    with pytest.raises(ValueError, match="reviewer acknowledgement"):
        target_receipt.certify(args, bind, ENV, False)
    for key, value in (("head", "e" * 40), ("sources", {}), ("plan_sha", "e" * 64)):
        with pytest.raises(ValueError, match="differs"):
            target_receipt.certify(args, {**bind, key: value}, ENV, True)
    with pytest.raises(ValueError, match="environment"):
        target_receipt.certify(args, bind, {}, True)

    monkeypatch.setattr(cli, "binding", lambda *args: bind)
    monkeypatch.setattr(v100, "target_environment", lambda: (torch.device("cpu"), ENV))
    def reached(*_args, **_kwargs):
        raise RuntimeError("native preflight reached")
    monkeypatch.setattr(cli, "prepare", reached)
    with pytest.raises(RuntimeError, match="native preflight reached"):
        cli.execute_arm(args, batch, path.parent, path.parent / "run", path.parent / "analysis", "fixture")
    report["resources"]["ratios"] = [1.26, 1.1, 1.1]
    report["resources"]["reports"][0]["arms"]["AHR"]["turn_seconds"] = [1.26] * 12800
    report["resources"].update(passed=False, matched_latency_pass=False)
    report["resource_status"] = "HOLD"
    issue(report)
    with pytest.raises(ValueError, match="gate did not pass"):
        cli.execute_arm(args, batch, path.parent, path.parent / "run", path.parent / "analysis", "fixture")
    issue(report_fixture(args.batch_id, bind["plan_sha"]))
    with pytest.raises(ValueError, match="folded V100 receipt"):
        target_receipt.certify(args, bind, ENV, True)
    with pytest.raises(FileExistsError):
        folded_target.reserve_attempt(path.parent.with_name("second-attempt"), bind, args)


def test_folded_source_identity_is_independent_of_process_imports(monkeypatch):
    before = cli.source_inventory()
    unrelated = Path.cwd() / "scripts/runtime/multidag_cl_fastkill/runtime.py"
    monkeypatch.setitem(sys.modules, "unrelated_runtime", SimpleNamespace(__file__=str(unrelated)))
    assert cli.source_inventory() == before
    assert cli.FOLD_SOURCE_DELTA <= before.keys()
    assert unrelated.relative_to(Path.cwd()).as_posix() not in before


def test_best_fold_conversion_requires_qualified_review(folder):
    native = v100.make_model("AHR").eval()
    path = folder / "best.folded.pt"
    best_sha = "b" * 64
    deploy, seal = best_online.convert_best(native, best_sha, path, torch.device("cpu"))
    assert deploy.identity["source_scope"] == "formal_best"
    review = {"scope": "FORMAL_BEST_DEV_ONLY", "arm": "AHR", "head": HEAD, "seed": 100, "best_sha": best_sha,
              "resources": {"status": "PASS"}, "arms": {arm: {"numerical": "PASS"} for arm in ("AHR", "OFF")},
              "status": "BEST_ONLINE_RAW_REVIEW", "folded_artifact": seal}
    receipt = encode(review)
    with pytest.raises(ValueError, match="externally reviewed"):
        best_online.load_qualified_best(receipt, path.read_bytes(), receipt_sha=digest(receipt), head=HEAD, best_sha=best_sha)
    online = best_online.load_qualified_best(receipt, path.read_bytes(), receipt_sha=digest(receipt), head=HEAD,
                                             best_sha=best_sha, accept_raw_warning=True)
    assert online.identity == deploy.identity
    with pytest.raises(FileExistsError):
        best_online.convert_best(native, best_sha, path, torch.device("cpu"))


@pytest.mark.parametrize("failure", ("SHA256", "HEAD", "sources", "environment", "batch", "numerical", "resource", "WARN"))
def test_formal_run_rejects_invalid_target_before_real_preparation(folder, monkeypatch, failure):
    batch = {"identity": "fixture"}
    args = cli.arguments(["run", "--arm", "AHR", "--experiment-date", DATE, "--batch-id", "fake-target"])
    path = folder / "qualification.json"
    report = report_fixture(args.batch_id, json_identity(batch), hold=failure == "numerical",
                            resource_hold=failure == "resource", raw=failure == "WARN")
    binding = {"head": HEAD, "plan_sha": json_identity(batch), "sources": SOURCES}
    observed = ENV
    if failure == "HEAD":
        report["head"] = "f" * 40
    if failure == "sources":
        report["source_sha256"] = {"old.py": "b" * 64}
    if failure == "environment":
        observed = {**ENV, "gpu": "other-device"}
    if failure == "batch":
        report["batch"] = "other"
    path.write_bytes(encode(report))
    args.target_receipt_sha = "0" * 64 if failure == "SHA256" else digest(path.read_bytes())
    monkeypatch.setattr(cli, "binding", lambda *a: binding)
    monkeypatch.setattr(v100, "target_environment", lambda: (torch.device("cpu"), observed))
    monkeypatch.setattr(target_receipt, "location", lambda *a: path)
    def fail_on_real(*a, **kw):
        pytest.fail("formal runtime accepted invalid V100 qualification")
    monkeypatch.setattr(cli, "prepare", fail_on_real)
    with pytest.raises(ValueError, match=failure):
        cli.execute_arm(args, batch, folder, folder / "run", folder / "analysis", "fixture-reviewer")


def test_compact_summary_and_explicit_raw_review(folder, monkeypatch, capsys):
    path = folder / "qualification.json"
    path.write_bytes(encode(report_fixture("fake-target", "c" * 64, raw=True)))
    sha = digest(path.read_bytes())
    monkeypatch.setattr(target_receipt, "location", lambda *a: (Path.cwd() / path))
    assert v100.main(["--summary", "--batch-id", "fake-target", "--experiment-date", DATE, "--receipt-sha", sha]) == 0
    assert '"status": "V100_SYNTHETIC_RAW_REVIEW"' in capsys.readouterr().out
    receipt = target_receipt.certify(SimpleNamespace(batch_id="fake-target", experiment_date=DATE, target_receipt_sha=sha),
                                     {"head": HEAD, "plan_sha": "c" * 64, "sources": SOURCES}, ENV, True)
    assert receipt["raw_status"] == "WARN" and receipt["cpu_status"] == "NUMERICAL_HOLD"
    assert set(receipt["arms"]) == set(v100.ARMS) and receipt["step_p95_ratios"] == [1.1] * 3


def test_formal_run_reaches_runtime_only_with_matching_preflight_and_target(folder, monkeypatch):
    date, batch = DATE, {"identity": "fixture"}
    args = cli.arguments(["run", "--arm", "SKIP", "--experiment-date", date, "--batch-id", "fake-target",
                          "--arm-gpu-seconds", "300", "--batch-gpu-seconds", "600"])
    binding = {"head": HEAD, "plan_sha": json_identity(batch), "sources": SOURCES}
    path = folder / "qualification.json"
    path.write_bytes(encode(report_fixture(args.batch_id, binding["plan_sha"])))
    args.target_receipt_sha = digest(path.read_bytes())
    target = target_receipt.summarize(path, args.target_receipt_sha, date, args.batch_id)
    tape = {"scope": "fixture-only"}
    resource = {"arm_gpu_seconds": 300, "batch_gpu_seconds": 600, "estimated_gpu_seconds": 100,
                "storage": {"gpu_required_free_bytes": 2 << 30, "disk_estimate_bytes": 100}}
    desc = {"binding": binding, "certificate": {"target_gpu": target, "training_resources": resource},
            "tape_sha": digest(encode(tape))}
    cli.atomic(folder / "descriptor.json", desc)
    cli.atomic(folder / "sampler_tape.json", tape)
    cli.atomic(folder / "state.json", {"status": "STRUCTURE_PREFLIGHT_PASS", "target_receipt_sha": target["sha256"], **HOLD})
    preflight = digest((folder / "descriptor.json").read_bytes())
    monkeypatch.setattr(cli, "binding", lambda *a: binding)
    monkeypatch.setattr(v100, "target_environment", lambda: (torch.device("cpu"), ENV))
    monkeypatch.setattr(target_receipt, "location", lambda *a: path)
    monkeypatch.setattr(cli, "batch_spend", lambda *a: (0, 0))
    monkeypatch.setattr(cli, "live_storage", lambda *a: {})
    class CheckedBoundary(Exception):
        pass
    def next_stage(*a, **kw):
        raise CheckedBoundary()
    monkeypatch.setattr(cli, "prepare", next_stage)
    args.preflight_sha = "f" * 64
    with pytest.raises(ValueError, match="SHA256"):
        cli.execute_arm(args, batch, folder, folder / "run", folder / "analysis", "fixture-reviewer")
    args.preflight_sha = preflight
    with pytest.raises(CheckedBoundary):
        cli.execute_arm(args, batch, folder, folder / "run", folder / "analysis", "fixture-reviewer")


@pytest.mark.parametrize("arm", ["AHR", "LOCAL"])
def test_best_online_separate_authorization_and_committed_identity(folder, monkeypatch, arm):
    args = cli.arguments(["best-online", "--arm", arm, "--experiment-date", DATE, "--batch-id", "fake-best"])
    plan = cli.plan(args)
    with pytest.raises(ValueError, match="independent"):
        cli.execute(args)
    bind = {"head": HEAD, "plan_sha": json_identity(plan), "sources": SOURCES, "run": "fixture",
            "deployment_gate": folded.SCHEMA}
    env, target = ENV, {"sha256": "f" * 64}
    args.target_receipt_sha = target["sha256"]
    args.arm_gpu_seconds, args.batch_gpu_seconds = 40, 80
    desc = {"binding": bind, "recipe": {"runtime": {"data_identity": {"kind": "fixture"}}},
            "certificate": {"target_gpu": target}}
    args.data_sha = json_identity(desc["recipe"]["runtime"]["data_identity"])
    tape = {"fixture": "dev"}
    desc["tape_sha"] = digest(encode(tape))
    result = {"checkpoints": {"best_model.pt": "9" * 64}}
    run = folder / "run"
    run.mkdir()
    for file, value in ((folder / "descriptor.json", desc), (folder / "sampler_tape.json", tape),
                        (run / "result.json", result), (folder / "journal.json", {"executed": 6, "completed": 6})):
        cli.atomic(file, value)
    args.preflight_sha, args.result_sha = (digest((p).read_bytes()) for p in (folder / "descriptor.json", run / "result.json"))
    args.best_sha = "a" * 64
    state = {"status": "PUBLISHED", "target_receipt_sha": target["sha256"], "archive_sha": "2" * 64,
             "result_sha": args.result_sha, "journal_sha": digest((folder / "journal.json").read_bytes()), **HOLD}
    cli.atomic(folder / "state.json", state)
    monkeypatch.setattr(cli, "binding", lambda *a: bind)
    monkeypatch.setattr(v100, "target_environment", lambda: (torch.device("cpu"), env))
    monkeypatch.setattr(target_receipt, "certify", lambda *a: target)
    monkeypatch.setattr(cli, "batch_spend", lambda *a: (0, 0))
    monkeypatch.setattr(cli, "paths_for", lambda *a: SimpleNamespace(review_root=folder / "review"))
    monkeypatch.setattr(cli, "checked_result", lambda *a: None)
    entered = []
    def fixture_qualification(*a, **kwargs):
        expected = {"folded_artifact": folder / "review/ahr/best.folded.pt"} if arm == "AHR" else {}
        assert kwargs == expected
        entered.append(True)
        return {"status": "BEST_ONLINE_RAW_REVIEW", "scope": "SYNTHETIC_ONLY"}
    monkeypatch.setattr(best_online, "certify_best", fixture_qualification)
    with pytest.raises(ValueError, match="SHA256"):
        cli.execute_arm(args, plan, folder, run, folder / "analysis", "fixture-reviewer")
    assert not entered
    args.best_sha = "9" * 64
    correct_data = args.data_sha
    args.data_sha = "8" * 64
    with pytest.raises(ValueError, match="SHA256"):
        cli.execute_arm(args, plan, folder, run, folder / "analysis", "fixture-reviewer")
    assert not entered
    args.data_sha = correct_data
    sealed = cli.execute_arm(args, plan, folder, run, folder / "analysis", "fixture-reviewer")
    assert sealed["status"] == "BEST_ONLINE_RAW_REVIEW" and entered == [True]
    stored = cli.status(folder)
    assert stored["status"] == "PUBLISHED" and stored["archive_sha"] == state["archive_sha"]
    assert stored["formal_best_online"] == "BEST_ONLINE_RAW_REVIEW"


@pytest.mark.parametrize("arm", ["AHR", "LOCAL"])
def test_best_comparison_real_dense_scan_step_with_synthetic_dev(folder, arm):
    bind = {"synthetic_only": True, "config": cli.config(arm), "head": HEAD}
    runtime, tape, _ = prepare(bind, None, verify_weights=False)
    predicted = runtime.endpoint_report()["predictions"]
    model = runtime.model.eval()
    jobs = best_online.dev_jobs(runtime.dataset("dev"), tape, torch.device("cpu"))
    if arm == "AHR":
        deploy, _ = best_online.convert_best(model, "a" * 64, folder / "best.folded.pt", torch.device("cpu"))
    else:
        deploy = v100.adapter(model.deployment())
    interfaces = v100.adapter(model), deploy
    options = {"local": arm == "LOCAL", "folded_ahr": arm == "AHR"}
    result = best_online.qualify_dev(interfaces, jobs, predicted, **options)
    assert result["numerical"] == "PASS" and result["targets"] == 7
    broken = deepcopy(predicted)
    broken[0]["logits"][0] += .1
    rejected = best_online.qualify_dev(interfaces, jobs, broken, **options)
    assert [1, "committed_dense", "logits"] in rejected["blockers"]
    assert best_online.measure_resources(interfaces, interfaces, jobs, torch.device("cpu"), arm, lambda: None)[
        "status"] == "REMOTE_REQUIRED"
