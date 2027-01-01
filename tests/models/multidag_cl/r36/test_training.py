"""CPU-only checks of the three isolated R36 changes and replay boundaries."""
from types import SimpleNamespace

import pytest
import torch

from scripts.runtime.multidag_cl_r35 import text as original
from scripts.runtime.multidag_cl_r36 import text, training


class Tokenizer:
    bos_token_id, pad_token_id, eos_token_id = 0, 1, 2

    def encode(self, sentence, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, sentence))


def turn(i, speaker, sentence, dialogue=7):
    return dict(Dialogue_ID=str(dialogue), Utterance_ID=str(i), Speaker=speaker, Utterance=sentence)


def phrase(batch, i):
    ids = batch["input_ids"][i][batch["attention_mask"][i].bool()].tolist()
    assert ids[0] == 0 and ids[-1] == 2
    return "".join("|" if t == 2 else chr(t) for t in ids[1:])


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(128, 8)
        self.drop = torch.nn.Dropout(.2)
        self.out = torch.nn.Linear(8, 7)
        self.seen = []

    def forward(self, input_ids, attention_mask):
        self.seen.append(tuple(input_ids.shape))
        x = self.embed(input_ids)*attention_mask.unsqueeze(-1)
        return SimpleNamespace(logits=self.out(self.drop(x.mean(1))))


def build(root, seed, device):
    torch.manual_seed(seed)
    model = Encoder().to(device)
    opt = torch.optim.AdamW([dict(params=model.embed.parameters(), lr=text.LR),
                             dict(params=model.out.parameters(), lr=text.HEAD_LR)],
                            weight_decay=text.WEIGHT_DECAY, foreach=False)
    return Tokenizer(), model, opt


@pytest.fixture(scope="module", autouse=True)
def isolated():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_rng_state(state)
        torch.set_num_threads(threads)


@pytest.mark.parametrize("mode", text.MODES)
def test_focus_inputs_chronological_and_isolated(mode):
    rows = [turn(3, "A", "now"), turn(0, "B", "unrelated", 4), turn(1, "A", "mine"),
            turn(2, "C", "after"), turn(0, "B", "old"), turn(4, "A", "future")]
    batch = text.encode(Tokenizer(), rows, mode)
    reference = original.encode(Tokenizer(), rows, "focus")
    assert batch["input_ids"].shape == (6, 192 if mode == "long192" else 128)
    for key in batch:
        assert torch.equal(batch[key][:, :128], reference[key])
    assert phrase(batch, 0) == "Other B: old|Same A: mine|Other C: after||Target A:|now|"
    assert phrase(batch, 1) == "Target B:|unrelated|"
    short = text.encode(Tokenizer(), [dict(r, Emotion="ignored") for r in rows[:-1]], mode)
    assert all(torch.equal(batch[k][:-1], short[k]) for k in batch)
    with pytest.raises(ValueError, match="duplicate"):
        text.encode(Tokenizer(), rows + rows[:1], mode)


def test_history_priority_with_and_without_truncation():
    rows = [turn(0, "A", "mine")] + [turn(i, "B", str(i)) for i in range(1, 8)] + [turn(8, "A", "now")]
    old = original.encode(Tokenizer(), rows, "focus")
    for mode in ("long192", "no_weight"):
        batch = text.encode(Tokenizer(), rows, mode)
        assert phrase(batch, -1) == phrase(old, -1)
        assert phrase(batch, -1).startswith("Same A: mine|Other B: 3|")
    recent = text.encode(Tokenizer(), rows, "recent6")
    assert phrase(recent, -1) == "".join(f"Other B: {i}|" for i in range(2, 8)) + "|Target A:|now|"

    # Both A and B are inside the last six. A must have no budget priority for recent6.
    rows = [turn(1, "A", "mine"), turn(2, "B", "x"*130), turn(3, "A", "now")]
    old = original.encode(Tokenizer(), rows, "focus")
    no_weight = text.encode(Tokenizer(), rows, "no_weight")
    assert all(torch.equal(no_weight[k], old[k]) for k in old)
    assert phrase(old, -1).startswith("Same A: mine|Other B:x")
    assert phrase(text.encode(Tokenizer(), rows, "recent6"), -1).startswith("Other B:x")
    long = text.encode(Tokenizer(), rows, "long192")
    assert phrase(long, -1) == "Same A: mine|Other B: " + "x"*130 + "||Target A:|now|"
    net = Encoder()
    text.logits(net, long, "cpu")
    assert 128 < net.seen[-1][1] <= 192
    for mode in text.MODES:
        long_target = text.encode(Tokenizer(), [turn(0, "A", "x"*200)], mode)
        assert phrase(long_target, 0) == "x"*(text.LIMITS[mode]-2) + "|"


@pytest.mark.parametrize("mode", text.MODES)
def test_reference_losses_and_gradients_with_short_tail(mode):
    # Same tokens for all three arms so that weighting is the only possible change.
    rows = [turn(i % 3, "A", "hello", i//3) for i in range(21)]
    labels = torch.tensor([0]*12 + [1]*4 + [2, 3, 4, 5, 6])
    batch = text.encode(Tokenizer(), rows, mode)
    focus = original.encode(Tokenizer(), rows, "focus")
    assert all(torch.equal(batch[k][:, :128], focus[k]) for k in batch)
    _, model, opt = build(None, 42, "cpu")
    _, ref, ref_opt = build(None, 42, "cpu")
    log = text.epoch(model, opt, batch, labels, 42, 1, "cpu", mode)
    assert [b for b, _ in model.seen] == [4, 4, 4, 4, 4, 1]
    # R35 current supplies plain CE, using the already encoded focus tokens.
    kind = "current" if mode == "no_weight" else "focus"
    expected = original.epoch(ref, ref_opt, focus, labels, 42, 1, "cpu", kind)
    assert log == expected and log["steps"] == 2
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), ref.parameters()))
    assert torch.equal(text.logits(model, batch, "cpu"), original.logits(ref, focus, "cpu"))
    with pytest.raises(ValueError, match="labels"):
        text.epoch(model, opt, batch, labels+7, 42, 1, "cpu", mode)


@pytest.mark.parametrize("mode", text.MODES)
def test_committed_resume_and_checksums(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(text, "build", build)
    cfg = dict(modes=list(text.MODES), epochs=3, seeds=[42], updates_per_epoch=2)
    rows = [turn(i, "A" if i % 9 == 0 else "B", "long"*40 if i == 1 else str(i)) for i in range(19)]
    labels = torch.arange(19) % 7
    data = rows, rows[:11], labels, labels[:11], {}
    identity = dict(mode=mode, seed=42, synthetic=True, binding="fixture")

    def fit(name, pause=None, ident=identity):
        return training.fit(tmp_path/name, tmp_path/"slots", ident, cfg, tmp_path, data,
                            torch.device("cpu"), pause=pause)

    control = fit("full")
    assert fit("paused", 2) is None
    with pytest.raises(ValueError, match="continuation"):
        fit("paused", ident=dict(identity, binding="changed"))
    resumed = fit("paused")
    for field in ("history", "selected", "best", "last"):
        assert resumed[field] == control[field]
    assert fit("paused") == resumed
    assert fit("partial", 1) is None
    (tmp_path/"slots"/"slot1.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest"):
        fit("partial")
    (tmp_path/"full"/"best.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="weight"):
        fit("full")


def test_registered_scope_only():
    assert text.MODES == ("no_weight", "recent6", "long192")
    assert text.MICRO_BATCH == 4 and text.EFFECTIVE_BATCH == 16 and text.EPOCHS == 5
    assert text.build is original.build
    with pytest.raises(ValueError, match="mode"):
        text.encode(Tokenizer(), [turn(1, "A", "x")], "focus")
    with pytest.raises(ValueError, match="Speaker"):
        text.encode(Tokenizer(), [turn(1, "", "x")], "long192")
