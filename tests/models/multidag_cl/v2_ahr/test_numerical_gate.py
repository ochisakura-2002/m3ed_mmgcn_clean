"""Additional S00-02 checks. The end-to-end suite is a separate, rejecting CLI."""
from copy import deepcopy

import pytest
import torch

from models.experimental.v2_ahr.model import make_model
from models.experimental.v2_ahr.online import AHROnline, Session
from models.experimental.v2_ahr.ordered_step import BLOCKS, OrderedCPU, ordered_affine
from scripts.runtime.multidag_cl_chain04.checks import step_rows
from scripts.runtime.multidag_cl_chain04.synthetic import fixture, causal_and_domain
from scripts.runtime.multidag_cl_v2_ahr.numerical_gate import (
    NumericalHold, certify_batch, main, require_native, evaluate_suite,
)
from scripts.runtime.multidag_cl_v2_ahr.numerical_trace import observe, compare, fingerprint
from scripts.runtime.multidag_cl_v2_ahr.runtime import make_runtime, checked_input
from scripts.runtime.multidag_cl_v2_ahr.qualification import resources


def test_native_witness_rejects_despite_output_success():
    runtime = make_runtime("AHR", "calendar", synthetic_only=True, binding="counterexample")
    inp = checked_input(next(iter(runtime.loader("dev"))), "cpu")
    m = runtime.model.eval()
    original, deploy = AHROnline(m), AHROnline(m.deployment())
    observations, _ = observe(original, deploy, inp)
    old = compare(observations)
    st = old["step"]
    assert st["errors"]["normalized"]["first"] == [5, 3, 0, 305]
    assert st["errors"]["normalized"]["outside"] == 7
    assert st["argmax_flips"] == st["errors"]["logits"]["outside"] == st["errors"]["probabilities"]["outside"] == 0
    with pytest.raises(NumericalHold, match="step.normalized"):
        require_native(old, 40)
    with pytest.raises(NumericalHold):
        certify_batch(original, deploy, inp)
    repaired = certify_batch(original, OrderedCPU(deploy.candidate), inp)
    for k in "AVT":
        assert repaired["step"]["errors"][k+".affine"]["max_absolute"] == 0


def test_ordered_does_not_certify_a_failing_true_prefix():
    runtime = make_runtime("AHR", "calendar", synthetic_only=True, binding="prefix")
    inp = checked_input(next(iter(runtime.loader("dev"))), "cpu")
    one = {k: x[5:6, :1] for k, x in inp.items() if k != "lengths"}
    one["lengths"] = torch.tensor([1])
    model = runtime.model.eval()
    original, new = AHROnline(model), OrderedCPU(model.deployment())
    full, pos = observe(original, new, inp)
    short, _ = observe(original, new, one)
    i = int(((pos[:, 0] == 5) & (pos[:, 1] == 0)).nonzero()[0, 0])
    assert torch.equal(full["step"]["normalized"][i], short["step"]["normalized"][0])
    assert not torch.equal(full["dense"]["normalized"][i], short["dense"]["normalized"][0])
    require_native(compare(full), 40)
    with pytest.raises(NumericalHold, match="step.normalized"):
        require_native(compare(short), 1)


def test_gate_rejects_missing_state_nonfinite_and_bad_outputs():
    m = make_model("AHR").eval()
    inputs = fixture("cpu", lengths=(1,))[0]
    clean = certify_batch(AHROnline(m), OrderedCPU(m.deployment()), inputs)
    for k in ("logits", "probabilities", "c1"):
        damaged = deepcopy(clean)
        damaged["step"]["errors"][k].update(outside=1, max_tolerance_ratio=1.01)
        with pytest.raises(NumericalHold):
            require_native(damaged, 1)
    for key, value in (("p99", float("nan")), ("values", 1), ("outside", True)):
        damaged = deepcopy(clean)
        damaged["step"]["errors"]["normalized"][key] = value
        with pytest.raises(NumericalHold):
            require_native(damaged, 1)
    damaged = deepcopy(clean)
    damaged["scan"]["argmax_flips"] = 1
    with pytest.raises(NumericalHold):
        require_native(damaged, 1)
    with pytest.raises(NumericalHold):
        require_native({"step": clean["step"]}, 1)
    with pytest.raises(NumericalHold):
        evaluate_suite({"models": {}}, "ordered")


def test_ordered_single_turn_and_numerical_resources():
    m = make_model("AHR", deploy=True).eval()
    adapter = OrderedCPU(m)
    batch = fixture("cpu")[0]
    assert sum(p.numel() for p in m.parameters()) == 2327542
    assert resources()["mac"] == 3580392
    assert sum(sum(BLOCKS[e.input.in_features]) * e.input.out_features for e in m.base.encoders.values()) == 337600
    before = {k: fingerprint(v) for k, v in m.named_parameters()}
    rng = torch.get_rng_state()
    evidence = causal_and_domain(adapter, batch)
    assert len(evidence["rejections"]) >= 27
    row = step_rows(batch)[0][7]
    state = adapter.initial_state()
    assert state.storage_bytes()["sums"] == 12288
    enc = m.base.encoders["A"]
    with pytest.raises(ValueError):
        ordered_affine(enc.input, row["audio_features"])
    with torch.inference_mode(), pytest.raises(ValueError):
        ordered_affine(enc.input, row["audio_features"][None])
    with torch.inference_mode():
        for modality, key in zip("AVT", ("audio", "visual", "text")):
            layer = m.base.encoders[modality].input
            v = row[key+"_features"]
            actual = ordered_affine(layer, v)
            assert actual.dtype == torch.float32
            # Independent measurement only. No FP64 operands in the implementation.
            reference = layer.bias.double() + layer.weight.double() @ v.double()
            gamma = (max(BLOCKS[v.numel()]) + len(BLOCKS[v.numel()])) * 2**-24
            bound = gamma / (1-gamma) * (layer.weight.double().abs() @ v.double().abs() + layer.bias.abs())
            assert ((actual.double()-reference).abs() <= bound).all()
    assert torch.equal(torch.get_rng_state(), rng)
    assert before == {k: fingerprint(v) for k, v in m.named_parameters()}


def test_session_and_supported_masks():
    a = OrderedCPU(make_model("AHR", deploy=True).eval())
    data = fixture("cpu", lengths=(17, 3, 1))[0]
    rows = step_rows(data)[0]
    session = Session.start(a, "single")
    options = dict(stream_id="single", model_hash=session.model_hash, sequence=0)
    _, advanced = session.advance(a, **options, **rows[0])
    for change in ({}, {"stream_id": "other", "sequence": 1}, {"model_hash": "other", "sequence": 1}):
        with pytest.raises(ValueError):
            advanced.advance(a, **dict(options, **change), **rows[0])
    state = a.initial_state()
    for i, row in enumerate(rows[:8]):
        replacement = dict(row)
        for j, feature in enumerate(("audio_features", "visual_features", "text_features")):
            if not row["availability"][j]:
                replacement[feature] = -2 * row[feature] + 7
        y, new = a.step(state, **row)
        y2, other = a.step(state, **replacement)
        assert torch.equal(y, y2) and torch.equal(new.sums, other.sums)
        assert new.count == i+1
        state = new
    for mask in ("T", "A", "V", "TA", "TV", "AV", "TAV"):
        row = rows[7]
        x, s1 = a.step(state, **dict(row, active_modalities=mask))
        y, s2 = a.step(state, **dict(row, availability=torch.tensor([c in mask for c in "AVT"])))
        assert torch.equal(x, y) and torch.equal(s1.sums, s2.sums)
    a.candidate.train()
    with pytest.raises(ValueError):
        a.step(state, **rows[0])


@pytest.mark.parametrize("flag", ["--real", "--checkpoint", "--data", "--split", "--train"])
def test_no_real_flags(flag):
    with pytest.raises(SystemExit):
        main(["--synthetic", "--assess", "ordered", "--batch-id", "deny", flag])


def test_no_implicit_or_unsafe_job():
    assert main(["--synthetic", "--assess", "native", "--batch-id", "../invalid"]) == 2
    with pytest.raises(SystemExit):
        main(["--assess", "ordered", "--batch-id", "deny"])
