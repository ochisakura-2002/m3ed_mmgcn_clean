"""CPU-only synthetic R37 checks. No corpus, historical weights or user files are needed."""
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import FACTOR
from scripts.runtime.multidag_cl_paper_validation import engine as checkpoint, training as validation
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_r37 import training
from scripts.runtime.multidag_cl_seed_study import evidence, models, training as study
from scripts.runtime.multidag_cl_speaker_bridge import training as bridge

CPU = torch.device("cpu")
DS = "iemocap"


@pytest.fixture(scope="module", autouse=True)
def isolated():
    state, threads = checkpoint.rng(CPU), torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        checkpoint.restore(state, CPU)
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    raw, data, opts, _, _ = evidence.inputs_for(True, tmp_path_factory.mktemp("r37_np"), False, seeds=(42,))
    rec = training.bind(raw, (DS,))
    assert rec["r37_training"]["parent_binding"] == raw["binding_sha256"]
    assert "r37_training" not in raw and rec["meld"] == raw["meld"]
    assert rec["r37_training"]["max_fits"] == 6
    assert rec["r37_training"]["max_updates"] == 24
    assert all(rec[DS]["initial"]["42"][m] == rec[DS]["initial"]["42"]["no_prototype"]
               for m in training.MODES)
    return raw, rec, data[DS], study.initial_stream(data, opts, 42)


def test_scope_and_backward(panel, tmp_path):
    raw, rec, data, stream = panel
    assert training.LOSS == "no_prototype"
    assert training.MODES == ("np_adjacent", "np_adjacent_matched", "np_no_tracks", "np_last_hop",
                              "np_no_balance", "np_no_change")
    assert all(rec[DS]["sizes"][m] == 2346882 and rec[DS]["deployed_sizes"][m] == 2345718
               for m in training.MODES)
    before = torch.get_rng_state()
    probe = training.probe(DS, data, rec, CPU)
    assert torch.equal(torch.get_rng_state(), before)
    assert probe["updates"] == 0 and probe["backward"] == 6
    with pytest.raises(ValueError, match="registration"):
        training.bind(raw, (DS, "meld"))
    with pytest.raises(ValueError, match="scope"):
        training.probe("meld", data, rec, CPU)
    with pytest.raises(ValueError, match="IEMOCAP"):
        training.build("np_last_hop", True, 42)
    with pytest.raises(ValueError, match="unregistered"):
        training.fit(tmp_path, DS, "no_prototype", data, rec, CPU, stream, 42)
    with pytest.raises(ValueError, match="split"):
        training.fit(tmp_path, DS, "np_no_change", dict(data, unexpected=[]), rec, CPU, stream, 42)
    bad = deepcopy(rec)
    bad["r37_training"]["prototype_weight"] = 1
    with pytest.raises(ValueError, match="receipt"):
        training.probe(DS, data, bad, CPU)
    with pytest.raises(ValueError, match="archive"):
        training._control_tapes(tmp_path/"absent.zip", rec)


@pytest.mark.parametrize("mode", training.MODES)
def test_both_views_no_prototype_preserve_auxiliaries_and_deployment(mode):
    args = _synthetic_inputs(42, CPU)
    mask = args["attention_mask"]
    labels = (torch.arange(mask.numel()).reshape(mask.shape) % 6).masked_fill(~mask, -1)
    model = training.build(mode, False, 42)
    with torch.no_grad():
        model.change.weight[:, :FACTOR].copy_(.25 * torch.eye(FACTOR))
    rng = torch.get_rng_state()
    corrected = bridge._alternate(model, "shared", args)
    plain = model(**args)
    if mode == "np_no_change":
        assert torch.equal(corrected.logits_ta, plain.logits_ta)
    else:
        assert not torch.equal(corrected.logits_ta, plain.logits_ta)

    def term(out):
        ce = F.cross_entropy(out.logits_ta[mask], labels[mask])
        return validation.objectives(out, labels, ce)[0]["objective"]

    expected = (term(plain)+term(corrected))*.5
    expected.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    after = torch.get_rng_state()
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    actual = models.objective(model, training.LOSS, args, labels, False, 25)
    actual.backward()
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(actual, expected)
    assert all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), grads))
    assert all(p.grad.abs().sum() > 0 for p in model.auxiliary_heads.parameters())
    with torch.no_grad():
        out = model.eval()(**args).logits_ta
        deploy = model.deployment()
        assert deploy.strength == .5 and deploy.ablation == mode[3:]
        assert torch.equal(out, deploy(**args).logits_ta)
        changed = {k: v.clone() for k, v in args.items()}
        changed["text_features"][0, 3:].neg_()
        assert torch.equal(out[0, :3], deploy(**changed).logits_ta[0, :3])


def test_resume_selection_pairing_and_content(panel, tmp_path, monkeypatch):
    _, rec, data, stream = panel
    calls = []

    def checked(*args):
        calls.append(args[3])
        return original(*args)

    original = study.train_epoch
    monkeypatch.setattr(study, "train_epoch", checked)
    mode = "np_adjacent_matched"
    args = DS, mode, data, rec, CPU, stream, 42
    folder = tmp_path/"resumed"
    assert training.fit(folder, *args, pause=1) is None
    with pytest.raises(ValueError, match="mismatch"):
        training.fit(folder, DS, "np_no_balance", data, rec, CPU, stream, 42)
    resumed = training.fit(folder, *args)
    assert training.read_result(folder, rec, DS, mode, 42) == resumed
    direct = training.fit(tmp_path/"direct", *args)
    assert calls == ["no_prototype"]*4
    assert all(resumed[k] == direct[k] for k in ("selected", "best", "last", "best_sha256"))
    assert resumed["selected"] == max(direct["history"], key=training.mr.selection)["epoch"]
    paired = dict(synthetic=False, r37_training={"control_tapes": {
        "42": [training._tape(row) for row in direct["history"]]}})
    for row, ref in zip(resumed["history"], direct["history"]):
        assert row["steps"] == ref["steps"]
        training._paired(paired, DS, 42, row)
    for k in ("targets", "batch", "rng_in", "rng_out"):
        changed = deepcopy(resumed["history"][0])
        changed["steps"][0][k] = "different"
        with pytest.raises(ValueError, match="R19"):
            training._paired(paired, DS, 42, changed)
    (folder/"best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="committed run"):
        training.read_result(folder, rec, DS, mode, 42)
