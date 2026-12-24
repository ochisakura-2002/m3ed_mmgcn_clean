"""Five paired synthetic streams, fixed development order and R18 numerical parity."""
from copy import deepcopy

import pytest
import torch

from scripts.runtime.multidag_cl_paper_validation import engine as original, training as r18
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ordered_turns, synthetic_chain
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.runtime import Routing
from scripts.runtime.multidag_cl_seed_study import training as tr
from scripts.runtime.multidag_cl_seed_study.models import build
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from scripts.runtime.multidag_cl_v2_ahr.runtime import synthetic
from scripts.runtime.multidag_cl_v2_r03.preflight import static_support

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def ready():
    previous = original.rng(CPU)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        iemo = {"train": synthetic("train", 17), "dev": synthetic("dev", 3)}
        meld, meta = mr.synthetic()
        data = dict(iemocap=iemo, meld=meld)
        opts = dict(synthetic=True, data={"synthetic": True}, head="fixture", binding="preflight")
        anchor = Routing(iemo, "speaker", **opts)
        tape = anchor.audit_sampler(epochs=2)
        batches = static_support(ordered_turns(iemo["train"]), tape["train"], formal=False)["batches"]
        sig = synthetic_chain(anchor, batches)
        opts.update(tape=tape, signatures=sig, batches=batches)
        parent = dict(tape=tape, signatures=sig, epochs=2, seed=2026, synthetic=True)
        counts = {k: [len(v), sum(len(row["labels"]) for row in v)] for k,v in iemo.items()}
        rec = dict(parent, streams=tr.plans(data, opts, parent, True),
                   iemocap=dict(epochs=2, steps=2, batch_size=16, counts=counts),
                   meld=dict(meta, epochs=2, steps=2, batch_size=3))
        yield data, opts, rec
    finally:
        original.restore(previous, CPU)
        torch.set_num_threads(threads)


def test_streams(ready):
    data, opts, rec = ready
    assert set(rec["streams"]) == set(map(str, SEEDS))
    assert rec["streams"]["2026"] == dict(tape=rec["tape"], signatures=rec["signatures"])
    first = set()
    orders = {"iemocap": set(), "meld": set()}
    for seed in SEEDS:
        stream = tr.initial_stream(data, opts, seed)
        original.restore(stream, CPU)
        first.add(rng_digest(CPU))
        assert rng_digest(CPU) == rec["streams"][str(seed)]["signatures"][0][0]
        for ds in orders:
            ids = [i for batch, _, _ in tr._training_batches(ds, data[ds], rec, CPU, 1, seed) for i in batch]
            assert len(ids) == len(set(ids)) == len(data[ds]["train"])
            orders[ds].add(tuple(ids))
    assert len(first) == len(SEEDS)
    assert all(len(o) == len(SEEDS) for o in orders.values())
    with pytest.raises(ValueError):
        tr.initial_stream(data, opts, 7)


def run(ready, ds, seed, mode, legacy=False):
    data, opts, rec = ready
    model = r18.build(mode, ds == "meld") if legacy else build(mode, ds == "meld", seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, eps=1e-6, weight_decay=0, foreach=False)
    stream = original.initial_stream(data["iemocap"], opts) if legacy else tr.initial_stream(data, opts, seed)
    original.restore(stream, CPU)
    result = []
    for epoch in (1, 2):
        args = model, optimizer, ds, mode, data[ds], rec, epoch, CPU
        row, scores = r18.train_epoch(*args) if legacy else tr.train_epoch(*args, seed)
        row.pop("seconds")
        assert r18.evaluate(model, ds, data[ds], rec, CPU) == (row["dev"], scores)
        result.append((row, scores))
    return result


@pytest.mark.parametrize("ds", ["iemocap", "meld"])
def test_exact_2026(ready, ds):
    assert run(ready, ds, 2026, "shared") == run(ready, ds, 2026, "shared", True)


@pytest.mark.parametrize("ds", ["iemocap", "meld"])
def test_arm_pairing(ready, ds):
    def trajectory(mode):
        return [(x["batch"], x["rng_in"], x["rng_out"]) for row,_ in run(ready, ds, 100, mode)
                for x in row["steps"]]
    assert trajectory("shared") == trajectory("adjacent_matched")


def test_wrong_rng_rejected_before_update(ready):
    data, opts, rec = ready
    bad = deepcopy(rec)
    bad["streams"]["42"]["signatures"][0][0] = "0"*64
    with pytest.raises(ValueError, match="RNG before"):
        run((data, opts, bad), "iemocap", 42, "shared")
