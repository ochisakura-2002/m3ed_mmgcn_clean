"""Offline synthetic checks for the R35 text branch. No tokenizer downloads or private data."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.runtime.multidag_cl_r35 import text


class Characters:
    bos_token_id, pad_token_id, eos_token_id = 0, 1, 2

    def encode(self, value, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in value]


def row(pos, speaker, utterance, dialogue=7):
    return dict(Dialogue_ID=str(dialogue), Utterance_ID=str(pos), Speaker=speaker,
                Utterance=utterance, Emotion="ignored", Season="ignored")


def render(batch, i):
    tokens = batch["input_ids"][i][batch["attention_mask"][i].bool()].tolist()
    assert tokens[0] == 0 and tokens[-1] == 2
    return "".join("|" if t == 2 else chr(t) for t in tokens[1:])


class Tiny(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.embedding = nn.Embedding(256, 8)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(8, 7)
        self.sizes = []

    def forward(self, input_ids, attention_mask):
        self.sizes.append(len(input_ids))
        x = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
        return SimpleNamespace(logits=self.classifier(self.dropout(x.sum(1))))


@pytest.fixture(scope="module", autouse=True)
def isolate():
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_rng_state(state)
        torch.set_num_threads(threads)


@pytest.mark.parametrize("kind", text.MODES)
def test_input_order_boundaries_no_future_or_extra_columns(kind):
    rows = [row(4, "A", "now"), row(0, "X", "another", 8), row(0, "U", "old"),
            row(1, "B", "one"), row(3, "C", "three"), row(2, "A", "two"), row(5, "Y", "future")]
    batch = text.encode(Characters(), rows, kind)
    expected = {"current": "now|", "prefix": "B: one|A: two|C: three||now|",
                "focus": "Other U: old|Other B: one|Same A: two|Other C: three||Target A:|now|"}
    assert render(batch, 0) == expected[kind]
    assert render(batch, 1) == ("Target X:|another|" if kind == "focus" else "another|")
    assert batch["input_ids"].shape == (7, 128)
    modified = [dict(r, Emotion="changed", Season="123", Dialogue_ID=str(1 + int(r["Dialogue_ID"])))
                for r in rows[:-1]]
    other = text.encode(Characters(), modified, kind)
    assert all(torch.equal(batch[k][:-1], other[k]) for k in batch)
    with pytest.raises(ValueError, match="duplicate"):
        text.encode(Characters(), rows + rows[:1], kind)


def test_focus_priority_and_length():
    rows = [row(0, "A", "first"), row(1, "A", "mine")] + [row(i, "B", str(i)) for i in range(2, 9)]
    rows.append(row(9, "A", "now"))
    body = render(text.encode(Characters(), rows, "focus"), -1)
    assert body == "Same A: mine|Other B: 4|Other B: 5|Other B: 6|Other B: 7|Other B: 8||Target A:|now|"
    rows[8]["Utterance"] = "L"*200
    body = render(text.encode(Characters(), rows, "focus"), -1)
    assert body.startswith("Same A: mine|Other B:L") and body.endswith("||Target A:|now|")
    rows[-1]["Utterance"] = "X"*200
    for kind in text.MODES:
        assert render(text.encode(Characters(), rows, kind), -1) == "X"*126 + "|"


def test_schedule_and_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="local"):
        text.build(tmp_path, 42, torch.device("cpu"))
    with pytest.raises(ValueError, match="mode"):
        text.encode(Characters(), [row(0, "A", "hello")], "unknown")
    with pytest.raises(ValueError, match="Speaker"):
        text.encode(Characters(), [row(0, "", "hello")], "focus")
    assert text.EFFECTIVE_BATCH == 16 and text.MICRO_BATCH == 4
    assert len(torch.arange(9989).split(text.EFFECTIVE_BATCH)) == 625
    schedule = [text._factor(i, 3125) for i in range(1, 3126)]
    assert schedule[0] == pytest.approx(1/313) and schedule[312] == 1 and schedule[-1] > 0
    assert all(a < b for a, b in zip(schedule[:312], schedule[1:313]))
    assert all(a > b for a, b in zip(schedule[312:], schedule[313:]))


@pytest.mark.parametrize("kind", text.MODES)
def test_effective_batch_gradient_matches_weighted_reference(kind):
    torch.manual_seed(7)
    n = 21
    batch = text.encode(Characters(), [row(i, "A", str(i)) for i in range(n)], kind)
    labels = torch.tensor([0]*12 + [1]*4 + [2, 3, 4, 5, 6])
    model = Tiny()
    ref = deepcopy(model)
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    full = torch.optim.SGD(ref.parameters(), lr=.01)
    result = text.epoch(model, opt, batch, labels, 42, 1, "cpu", kind)
    assert model.sizes == [4, 4, 4, 4, 4, 1] and result["steps"] == 2
    order = torch.randperm(n, generator=torch.Generator().manual_seed(4200001))
    weights = labels.bincount().float().pow(-.15) if kind == "focus" else torch.ones(7)
    numerator = 0.
    for update, idx in enumerate(order.split(16), 1):
        full.param_groups[0]["lr"] = .01 * text._factor(update, 10)
        full.zero_grad(set_to_none=True)
        scores = ref(**{k: v[idx] for k, v in batch.items()}).logits
        loss = F.cross_entropy(scores, labels[idx], weight=weights, reduction="sum")
        numerator += loss.item()
        (loss / weights[labels[idx]].sum()).backward()
        nn.utils.clip_grad_norm_(ref.parameters(), 1.)
        full.step()
    assert result["lr"] == full.param_groups[0]["lr"]
    assert result["loss"] == pytest.approx(numerator/weights[labels].sum().item(), rel=1e-6)
    for actual, expected in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(actual, expected)
    scores = text.logits(model, batch, "cpu")
    assert scores.shape == (n, 7) and not scores.requires_grad and not model.training
    torch.testing.assert_close(scores, ref(**batch).logits)
    with pytest.raises(ValueError, match="labels"):
        text.epoch(model, opt, batch, labels+7, 42, 1, "cpu", kind)
    with pytest.raises(ValueError, match="fields"):
        text.logits(model, dict(batch, labels=labels), "cpu")


def test_epoch_resume_and_head_rate():
    batch = text.encode(Characters(), [row(i, "B", str(i)) for i in range(17)], "prefix")
    labels = torch.arange(17) % 7

    def build():
        net = Tiny(.2)
        optimizer = torch.optim.AdamW([
            dict(params=net.embedding.parameters(), lr=text.LR),
            dict(params=net.classifier.parameters(), lr=text.HEAD_LR),
        ], weight_decay=text.WEIGHT_DECAY, foreach=False)
        return net, optimizer

    net, opt = build()
    text.epoch(net, opt, batch, labels, 100, 1, "cpu", "prefix")
    resumed, restored = build()
    resumed.load_state_dict(deepcopy(net.state_dict()))
    restored.load_state_dict(deepcopy(opt.state_dict()))
    direct = text.epoch(net, opt, batch, labels, 100, 2, "cpu", "prefix")
    torch.rand(100)
    after = text.epoch(resumed, restored, batch, labels, 100, 2, "cpu", "prefix")
    assert direct == after and after["head_lr"] == pytest.approx(2.5 * after["lr"])
    assert torch.equal(text.logits(net, batch, "cpu"), text.logits(resumed, batch, "cpu"))
