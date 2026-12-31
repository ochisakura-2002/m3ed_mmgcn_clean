"""Offline R35 resume, evidence and privacy tests with a tiny CPU-only encoder."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.workflows.benchmarks import run_merc_r35 as run
from utils.output_paths import resolve_output_paths


class Tokenizer:
    bos_token_id, pad_token_id, eos_token_id = 0, 1, 2

    def encode(self, sentence, add_special_tokens):
        return [ord(c) for c in sentence]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Embedding(128, 8)
        self.dropout = torch.nn.Dropout(.1)
        self.out = torch.nn.Linear(8, 7)

    def forward(self, input_ids, attention_mask):
        z = (self.encoder(input_ids)*attention_mask.unsqueeze(-1)).mean(1)
        return SimpleNamespace(logits=self.out(self.dropout(z)))


def build(root, seed, device):
    torch.manual_seed(seed)
    model = Model()
    return Tokenizer(), model, torch.optim.AdamW(model.parameters(), lr=.005, foreach=False)


@pytest.fixture
def case(tmp_path, monkeypatch):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    monkeypatch.setattr(run.text, "build", build)
    p = resolve_output_paths(output_base=tmp_path, experiment_date="20261231",
                             experiment_group="merc_r35", batch_id="r35_meld")
    p.manifest_root.mkdir(parents=True)
    cfg = dict(run.recipe(), epochs=2, seeds=[42, 100], updates_per_epoch=2, fits=6, updates=24)
    rec = dict(plan=cfg, synthetic=True, hold=run.HOLD, sources=run.source_files())
    rows = [dict(Dialogue_ID=str(i//4), Utterance_ID=str(i%4), Utterance="private_text_"+str(i),
                 Speaker="x" if i % 2 else "y") for i in range(19)]
    target = torch.arange(19) % 7
    data = rows, rows[:15], target, target[:15], {s:torch.randn(15, 7) for s in cfg["seeds"]}
    try:
        yield p, rec, tmp_path, data, torch.device("cpu")
    finally:
        torch.set_rng_state(rng)
        torch.set_num_threads(threads)


def test_archived_and_resumed(case):
    assert run.execute("preflight", *case)["phase"] == "READY"
    assert run.execute("resume", *case, pause=True)["completed"] == 1
    with pytest.raises(ValueError, match="resume"):
        run.execute("collect", *case)
    assert run.execute("resume", *case)["fits"] == 6
    info = run.execute("collect", *case)
    assert run.execute("collect", *case) == info
    assert info["synthetic"] and info["updates"] == 24
    target = Path(info["archive"])
    with ZipFile(target) as z:
        assert all(n.endswith((".txt",".csv",".json")) and b"private_text_" not in z.read(n) for n in z.namelist())
        assert all("prediction" not in n and "logits" not in n for n in z.namelist())
        assert json.loads(z.read("report.json"))["primary"]["mode"] == "text75_shared25"
        assert len(list(csv.DictReader(z.read("summary.csv").decode().splitlines()))) == 9
        assert len(list(csv.DictReader(z.read("epochs.csv").decode().splitlines()))) == 12
        assert "last_paired.csv" in z.namelist()
    target.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        run.execute("collect", *case)


def test_epoch_recovery_exact_and_bound(case):
    paths, rec, root, data, device = case
    identity = dict(mode="focus", seed=42, synthetic=True, binding="example")
    def fit(name, pause=None):
        return run.training.fit(root/name, root/"slots", identity, rec["plan"], root, data, device, pause=pause)
    control = fit("full")
    assert fit("interrupted", pause=1) is None
    restored = fit("interrupted")
    for field in ("history", "best", "last", "selected"):
        assert restored[field] == control[field]
    assert fit("broken", pause=1) is None
    (root/"slots"/"slot1.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        fit("broken")
    (root/"full"/"best.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="weight"):
        fit("full")
