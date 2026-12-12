import numpy as np
import pytest
import torch

from models.experimental.v2_ahr.model import make_model
from models.experimental.v2_ahr.online import AHROnline, Session
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import interventions, ledger, paired_interval
from scripts.runtime.multidag_cl_chain04.checks import compare_paths, step_rows
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_chain04.synthetic import fixture, causal_and_domain
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_ahr.qualification import online_report, state_stress, latency_ratios, matched_resources


@pytest.mark.parametrize("lengths", [(1,), (1, 2, 3), (128, 13, 6), (384, 128, 17)])
def test_lengths(lengths):
    report = online_report(lengths)
    assert report["output_pass"]
    for path, data in report["diagnostics"].items():
        failures = {k: v["outside"] for k, v in data.items() if v["outside"]}
        print("INTERMEDIATE", lengths, path, failures)
        assert not set(failures) - {"x", "U", "C"}


@pytest.mark.parametrize("arm", ["AHR", "SKIP", "LOCAL"])
def test_invariance_and_rejections(arm):
    x, _ = fixture("cpu")
    d = make_model(arm).eval()
    a = AHROnline(d.deployment())
    report = causal_and_domain(a, x)
    assert len(report["rejections"]) >= 27
    assert compare_paths(AHROnline(d), a, x)[0]["required_pass"]
    data = step_rows(x)[0]
    session = Session.start(a, "s1")
    options = dict(sequence=0, stream_id="s1", model_hash=session.model_hash)
    y, nxt = session.advance(a, **options, **data[0])
    assert torch.equal(y, a.step(a.initial_state(), **data[0])[0])
    for override in (dict(sequence=True), dict(sequence=0), dict(sequence=2), dict(stream_id="x"),
                     dict(model_hash="wrong")):
        with pytest.raises(ValueError):
            nxt.advance(a, **{**options, "sequence": 1, **override}, **data[1])
    with torch.no_grad():
        a.candidate.anchor.weight.add_(.01)
    with pytest.raises(ValueError):
        nxt.advance(a, **dict(options, sequence=1), **data[1])


def test_missing_and_padding():
    x, labels = fixture("cpu", lengths=(17, 3, 2))
    m = make_model("AHR").eval()
    output = m(**x, collect_mechanism=True)
    valid = output.mask
    assert not output.logits_ta[~valid].any()
    assert (output.prob_ta[~valid] == 1/6).all()
    for key in ("layer_states", "encoded_modalities", "factors", "auxiliary", "interactions"):
        a = getattr(output, key)
        b = getattr(m.base(**x, collect_mechanism=True), key)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for i, name in enumerate(("audio_features", "visual_features", "text_features")):
        changed = {**x, name: x[name].masked_fill((valid & ~x["availability"][..., i])[..., None], 200.)}
        assert torch.equal(output.logits_ta, m(**changed).logits_ta)
    for selector in ("T", "A", "V", "TA", "TV", "AV", "TAV"):
        assert torch.equal(m(**x, active_modalities=selector).logits_ta,
                           m(**{**x, "availability": x["availability"] & torch.tensor(
                               [c in selector for c in "AVT"])}).logits_ta)
    x["availability"].zero_()
    empty = m.train()(**x)
    loss, _ = masked_cross_entropy(empty.logits_ta, labels, valid)
    losses, n = objectives(empty, labels, loss)
    assert n["text_ce"] == n["extra_ce"] == 0 and loss == losses["objective"]
    losses["objective"].backward()
    assert all(p.grad is not None and not p.grad.any() for p in m.base.auxiliary_heads.parameters())


def test_stream_stress():
    report = state_stress()
    for level, stats in report.items():
        print("RAW_WARN", level, stats["raw"]["outside"])
        assert not stats["normalized"]["outside"]
    pairs = [(k, [1.]*20, [1.25]*19 + [3.]) for k in ("AB", "BA", "AB")]
    assert latency_ratios(pairs, n=20)[1]
    pairs[1][2][0] = 1.2501
    assert not latency_ratios(pairs, n=20)[1]


def test_resource_receipt_artificial():
    def timing(t):
        return {"warmup": 20, "repeats": 100, "step_L128": {
            "turn_seconds": [[t]*128]*100, "persistent_state": {"sums": 12288},
            "peak_allocated_bytes": 1000, "peak_reserved_bytes": 2000}}
    a, b = timing(1.), timing(1.24)
    pairs = [("AB", a, b), ("BA", b, a), ("AB", a, b)]
    assert matched_resources(pairs) == ([1.24]*3, True)
    pairs[1] = ("BA", timing(1.26), a)
    assert not matched_resources(pairs)[1]
    a["warmup"] = 1
    with pytest.raises(ValueError):
        matched_resources(pairs)


def test_views_and_relative_ledger():
    x, labels = fixture("cpu", lengths=(17, 7, 1))
    valid = x["attention_mask"]
    predictions = []
    for a in (PTrack(make_model().eval()), AHROnline(make_model("AHR").eval())):
        z, inference = interventions(a, x)
        torch.testing.assert_close(inference["S"] + inference["O"], z["11"]-z["00"], atol=1e-6, rtol=1e-5)
        predictions.append({k: v.argmax(-1).numpy() for k, v in z.items()})
    y = labels[valid].numpy()
    book = ledger(y, *predictions)
    assert all(abs(book[k]["identity_error"]) < 1e-10 for k in ("ACC", "W-F1"))
    print("SYNTHETIC_LEDGER", book)
    toy = lambda p: {"00": np.array([1, 0, 1, 0]), "01": p, "10": p, "11": p}
    r = ledger(np.array([0, 1, 0, 1]), toy(np.array([0, 1, 0, 1])), toy(np.array([0, 0, 1, 0])))
    assert r["AHR"]["history"][0] > 0 and r["ACC"]["Delta_H"] < 0 and r["W-F1"]["Delta_H"] < 0
    ids = [0]*17+[1]*7+[2]
    ci = paired_interval(y, predictions[0]["11"], predictions[0]["11"], ids)
    assert np.array_equal(ci["ci_pp"], np.zeros((2, 2)))


@pytest.mark.parametrize("single", [True, False])
def test_one_sided_history(single):
    x, _ = fixture("cpu", lengths=(3,))
    x["speaker_ids_int"][0] = torch.tensor([0, 0, 0 if single else 1])
    x["availability"].fill_(True)
    z, _ = interventions(AHROnline(make_model("AHR").eval()), x)
    assert torch.equal(z["00"][-1], z["01" if single else "10"][-1])
    assert not torch.equal(z["00"][-1], z["11"][-1])
