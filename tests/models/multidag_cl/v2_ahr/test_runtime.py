from copy import deepcopy
import json
from uuid import uuid4

import pytest
import torch

from models.experimental.v2_ahr.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_v2_ahr.runtime import make_runtime, validate_tape
from scripts.runtime.multidag_cl_v2_ahr.spec import STATIC, validate
from scripts.workflows.benchmarks import run_merc_v2_ahr as cli


def runtime(arm):
    return make_runtime(arm, "tiny", synthetic_only=True, binding="unit")


def test_options():
    assert validate(STATIC)["arm"] == "OFF"
    for bad in (dict(seed=True), dict(seed=100.), dict(enabled=0), dict(temperature=1.), dict(test="run"),
                dict(arm="AHR"), dict(enabled=True), dict(enabled=True, arm="DCR")):
        with pytest.raises(ValueError):
            validate(dict(STATIC, **bad))
    with pytest.raises(ValueError):
        make_runtime("AHR", "tiny", synthetic_only=False, binding="unit")
    for bad in (["--real"], ["--split", "other"], ["--seed", "42"], ["--arm", "DCR"]):
        with pytest.raises(SystemExit):
            cli.parser().parse_args(["run", "--batch-id", "bad", "--synthetic", *bad])


def step_record(r):
    assert len({id(p) for g in r.optimizer.param_groups for p in g["params"]}) == len(list(r.model.parameters()))
    order = r.audit_sampler(epochs=3)
    batch = next(iter(r.loader("train", epoch=1)))
    rng = training_rng_identity(r.device)
    snapshot = deepcopy(r.model.state_dict())
    diagnostic = r.diagnose()
    assert training_rng_identity(r.device) == rng
    assert all(p.grad is None for p in r.model.parameters())
    assert all(torch.equal(v, snapshot[k]) for k, v in r.model.named_parameters())
    assert {"graph_core", "classifier", "encoders.T"} <= diagnostic["gradient"].keys()
    before = torch.get_rng_state()
    masks = []
    def observe(layer, args, out):
        if not layer.training:
            assert torch.equal(out, args[0])
            return
        assert layer.p == .4 and args[0].is_contiguous()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(before)
            mask = torch.nn.functional.dropout(torch.ones_like(out), .4, True)
            assert torch.equal(out, args[0] * mask)
            masks.append(mask)
    hook = r.model.classifier[4].register_forward_hook(observe)
    logits = []
    handle = r.model.register_forward_hook(
        lambda m, inputs, out: logits.append(out.logits_ta.detach()) if m.training else None)
    report = r.train_step(batch)
    print("SYN_STEP", r.arm, report["step"], report["valid_targets"])
    assert len(masks) == len(logits) == 1
    hook.remove()
    handle.remove()
    del report["update_seconds"]
    return (report, masks[0], r.initialization, order, logits[0], r.model.state_dict(),
            r.optimizer.state_dict(), [p.grad for p in r.model.parameters()])


def equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            equal(v, b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for l, r in zip(a, b):
            equal(l, r)
    else:
        assert a == b


def test_off_native_and_rng():
    off = runtime("OFF")
    assert type(off) is CandidateRuntime
    original = step_record(off)
    reference = CandidateRuntime(PRODUCT, {s: off.dataset(s) for s in ("train", "dev")},
                                 experiment=off.experiment, data_identity=off.data_identity,
                                 git_head=off.git_head, synthetic=True)
    equal(original, step_record(reference))
    anchors = []
    for arm in ("AHR", "SKIP", "LOCAL"):
        r = runtime(arm)
        record, mask, init, tape, *_ = step_record(r)
        assert torch.equal(mask, original[1]) and tape == original[3]
        assert all(init[k] == v for k, v in original[2].items())
        anchors.append(init["anchor_sha256"])
        for key in ("rng_before_sha256", "rng_after_sha256", "dropout"):
            assert record[key] == original[0][key]
    assert len(set(anchors)) == 1


class Batch:
    def __init__(self, arm):
        self.batch = "unit_" + uuid4().hex[:12]
        self.path = cli.HOME / self.batch
        self.options = ["--synthetic", "--arm", arm, "--batch-id", self.batch]

    def call(self, action, *extra):
        auth = ["--authorize", cli.AUTH[action]] if action in cli.AUTH else []
        args = cli.parser().parse_args([action, *self.options, *auth, *extra])
        info = cli.execute(args)
        if action == "preflight":
            self.options.extend(["--receipt", info["receipt"]])
        if action in ("run", "resume-training"):
            self.options.extend(["--result-sha", info["result_sha"]])
            print("SYN_RUN", self.batch, json.dumps(info))
        return info


def checkpoint(batch, name):
    return load_checkpoint(batch.path / "run/checkpoints" / name, torch.device("cpu"))


@pytest.mark.parametrize("arm,boundary", [("OFF", "epoch"), ("AHR", "batch")])
def test_lifecycle_and_replay(monkeypatch, arm, boundary):
    continuous, interrupted = Batch(arm), Batch(arm)
    assert continuous.call("status")["status"] == "ABSENT" and not continuous.path.exists()
    for batch in (continuous, interrupted):
        batch.call("preflight")
        with pytest.raises(FileExistsError):
            batch.call("preflight")
    assert continuous.call("run")["completed"] == 6
    native = cli.monitor
    def interrupt(*args):
        journal = native(*args)
        runtime = args[0]
        method = "train_step" if boundary == "batch" else "save_epoch"
        call = getattr(runtime, method)
        def broken(*args, **kw):
            result = call(*args, **kw)
            if runtime.optimizer_steps == (3 if boundary == "batch" else 2):
                raise InterruptedError("after real synthetic update")
            return result
        setattr(runtime, method, broken)
        return journal
    with monkeypatch.context() as context:
        context.setattr(cli, "monitor", interrupt)
        with pytest.raises(InterruptedError):
            interrupted.call("run")
    state = interrupted.call("status")
    assert state["completed"] == 2
    with pytest.raises(ValueError):
        interrupted.call("resume-training", "--resume-sha", "0"*64)
    progress = interrupted.call("resume-training", "--resume-sha", state["journal_sha"])
    assert progress["rollbacks"] == [int(boundary == "batch")]
    assert progress["executed"] == 6 + int(boundary == "batch")
    for name in ("last_model.pt", "best_model.pt"):
        one, two = checkpoint(continuous, name), checkpoint(interrupted, name)
        for key in ("model_state_dict", "optimizer_state_dict", "selector", "batch_pairing", "initialization"):
            equal(one[key], two[key])
        for key in ("python", "torch"):
            equal(one["rng_state"][key], two["rng_state"][key])
        import numpy as np
        np.testing.assert_equal(one["rng_state"]["numpy"], two["rng_state"]["numpy"])
        for a, b in zip(one["history"], two["history"]):
            for k in ("dev", "fit", "diagnostic"):
                equal(a[k], b[k])
            for l, r in zip(a["steps"], b["steps"]):
                equal({k: v for k, v in l.items() if k != "update_seconds"},
                      {k: v for k, v in r.items() if k != "update_seconds"})
    equal(checkpoint(continuous, "deploy_state_dict.pt"), checkpoint(interrupted, "deploy_state_dict.pt"))
    for tag in ("Best", "E30"):
        assert cli.read(continuous.path/"run/result.json")[tag] == cli.read(interrupted.path/"run/result.json")[tag]
    if arm == "AHR":
        restored = checkpoint(interrupted, "best_model.pt")
        assert restored["epoch"] == len(restored["history"]) == 1
        assert restored["optimizer_state_dict"]["state"][0]["step"].item() == 2
        print("BEST_IMMUTABLE", restored["epoch"], len(restored["history"]), restored["optimizer_steps"])
    with pytest.raises(ValueError):
        interrupted.call("run")
    with pytest.raises(ValueError):
        interrupted.call("resume-training")
    journal = (interrupted.path / "journal.json").read_bytes()
    with monkeypatch.context() as ctx:
        def fail(*a, **kw):
            raise InterruptedError("before publish")
        ctx.setattr(cli, "publish", fail)
        with pytest.raises(InterruptedError):
            interrupted.call("analyze")
    assert interrupted.call("status")["status"] == "ANALYSIS_FAILED"
    def forbidden(*a, **kw):
        raise AssertionError("analysis entered model or training")
    monkeypatch.setattr(cli, "make_runtime", forbidden)
    monkeypatch.setattr(cli, "train_arm", forbidden)
    assert interrupted.call("resume-analysis")["analysis_updates"] == 0
    assert interrupted.call("collect")["sha256"] == interrupted.call("verify")["sha256"]
    interrupted.call("replot")
    with pytest.raises(FileExistsError):
        interrupted.call("replot")
    with pytest.raises(ValueError):
        interrupted.call("analyze")
    assert journal == (interrupted.path / "journal.json").read_bytes()
    result = cli.read(continuous.path / "run/result.json")
    tape = cli.read(continuous.path / "sampler_tape.json")
    for key in ("true_label", "predicted_label", "probabilities", "logits"):
        forged = deepcopy(result)
        row = forged["Best"]["predictions"][0]
        if key in ("true_label", "predicted_label"):
            row[key] = (row[key]+1) % 6
        else:
            row[key][0] += 10
        with pytest.raises(ValueError):
            cli.analysis.validate_result(forged, tape)
    with pytest.raises(ValueError):
        cli.analysis.validate_result(dict(result, best_epoch=99), tape)
    file = interrupted.path / "analysis/bundle.zip"
    with file.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError):
        interrupted.call("verify")
    tape = cli.read(continuous.path / "sampler_tape.json")
    result = cli.read(continuous.path / "run/result.json")
    result["history"][0]["steps"][0]["rng_after_sha256"] = "0"*64
    with pytest.raises(ValueError):
        validate_tape(result, tape)
    with (continuous.path/"run/checkpoints/last_model.pt").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError):
        continuous.call("analyze")


def test_permissions_lock_and_wrong_receipt():
    b = Batch("AHR")
    for extra in ([], ["--authorize", "analysis"]):
        with pytest.raises(ValueError):
            cli.execute(cli.parser().parse_args(["run", *b.options, *extra]))
    with pytest.raises(ValueError):
        cli.execute(cli.parser().parse_args(["plan", "--batch-id", "../bad", "--synthetic"]))
    b.call("preflight")
    with cli.lock(b.path), pytest.raises(FileExistsError):
        b.call("run")
    with pytest.raises(ValueError):
        b.call("run", "--receipt", "0"*64)
    with pytest.raises(ValueError):
        b.call("run", "--arm", "LOCAL")
    assert not (b.path / "run").exists()
