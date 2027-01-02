"""Synthetic checks for MELD-only R38 training and isolation."""
from types import SimpleNamespace

import pytest
import torch

from scripts.runtime.multidag_cl_r35 import text as original
from scripts.runtime.multidag_cl_r35.assets import LABELS
from scripts.runtime.multidag_cl_r36 import text as long
from scripts.runtime.multidag_cl_r38 import text, training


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


def test_scope_and_schedule():
    assert text.MODES == ("target_first", "wide256", "surprise_aux")
    assert text.LIMITS == {"target_first": 192, "wide256": 256, "surprise_aux": 192}
    assert LABELS[text.SURPRISE] == "surprise" and text.AUX_WEIGHT == 0.3
    assert text.WIDE_TURNS == 12 and text.MAX_TOKENS == 256
    assert text.MICRO_BATCH == 4 and text.EFFECTIVE_BATCH == 16 and text.EPOCHS == 5
    assert text.build is original.build
    with pytest.raises(ValueError, match="mode"):
        text.encode(Tokenizer(), [turn(1, "A", "x")], "long192")


@pytest.mark.parametrize("mode", text.MODES)
def test_no_future_labels_cross_dialogue_or_reordering(mode):
    rows = [turn(3, "A", "now"), turn(0, "B", "unrelated", 4), turn(1, "A", "mine"),
            turn(2, "C", "after"), turn(0, "B", "old"), turn(4, "A", "future")]
    batch = text.encode(Tokenizer(), rows, mode)
    assert batch["input_ids"].shape == (6, text.LIMITS[mode])
    history = "Other B: old|Same A: mine|Other C: after"
    target = "Target A:|now"
    parts = (target, history) if mode == "target_first" else (history, target)
    assert phrase(batch, 0) == "||".join(parts) + "|"
    assert phrase(batch, 1) == "Target B:|unrelated|"
    short = text.encode(Tokenizer(), [dict(r, Emotion="ignored") for r in rows[:-1]], mode)
    assert all(torch.equal(batch[k][:-1], short[k]) for k in batch)
    with pytest.raises(ValueError, match="duplicate"):
        text.encode(Tokenizer(), rows + rows[:1], mode)
    with pytest.raises(ValueError, match="Speaker"):
        text.encode(Tokenizer(), [turn(1, "", "x")], mode)


def test_same_speaker_priority_and_wide_depth():
    rows = [turn(0, "A", "mine")] + [turn(i, "B", str(i)) for i in range(1, 16)] + [turn(16, "A", "now")]
    ref = long.encode(Tokenizer(), rows, "long192")
    old = text.encode(Tokenizer(), rows, "surprise_aux")
    assert all(torch.equal(ref[k], old[k]) for k in ref)
    first = text.encode(Tokenizer(), rows, "target_first")
    wide = text.encode(Tokenizer(), rows, "wide256")
    assert phrase(first, -1) == ("Target A:|now||Same A: mine|" + "".join(f"Other B: {i}|" for i in range(11, 16)))
    assert phrase(wide, -1) == ("Same A: mine|" + "".join(f"Other B: {i}|" for i in range(5, 16)) + "|Target A:|now|")


@pytest.mark.parametrize("mode", text.MODES)
def test_full_width_and_target_protection(mode):
    rows = [turn(0, "A", "mine"), turn(1, "B", "x"*400), turn(2, "A", "now")]
    batch = text.encode(Tokenizer(), rows, mode)
    assert phrase(batch, 1) == "x"*(text.LIMITS[mode]-2) + "|"
    assert int(batch["attention_mask"][-1].sum()) == text.LIMITS[mode]
    current = phrase(batch, -1)
    assert "Same A: mine|" in current and "Target A:|now|" in current
    if mode == "target_first":
        old = long.encode(Tokenizer(), rows, "long192")
        history, target = phrase(old, -1)[:-1].split("||")
        assert current == target + "||" + history + "|"
    model = Encoder()
    assert text.logits(model, batch, "cpu").shape == (3, 7)
    assert model.seen == [(3, text.LIMITS[mode])]


def test_binary_loss_is_exact_and_stable():
    z = torch.randn(9, 7, dtype=torch.double, requires_grad=True)
    y = torch.arange(9) % 7
    probs = z.softmax(1)
    ce = -probs[torch.arange(len(y)), y].log()
    p = probs[:, 1]
    expected = ce - 0.3*torch.where(y == 1, p, 1-p).log()
    actual = text._losses(z, y, "surprise_aux")
    torch.testing.assert_close(actual, expected)
    for mode in ("target_first", "wide256"):
        torch.testing.assert_close(text._losses(z, y, mode), ce)
    weight = torch.bincount(y)[y].double().pow(-0.15)
    grad = lambda v: torch.autograd.grad((v*weight).sum()/weight.sum(), z, retain_graph=True)[0]
    torch.testing.assert_close(grad(actual), grad(expected))
    # Even if a softmax would round to 0 or 1 the log-odds formula must remain finite.
    extreme = torch.zeros(2, 7)
    extreme[:, 1] = torch.tensor([1e4, -1e4])
    loss = text._losses(extreme.requires_grad_(), y[:2], "surprise_aux")
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(extreme.grad).all()


@pytest.mark.parametrize("mode", text.MODES)
def test_optimizer_and_incomplete_tail(mode):
    rows = [turn(0, "A", "hello", i) for i in range(21)]
    labels = torch.tensor([0]*12 + [1]*4 + [2, 3, 4, 5, 6])
    batch = text.encode(Tokenizer(), rows, mode)
    ref_batch = long.encode(Tokenizer(), rows, "long192")
    _, model, opt = build(None, 42, "cpu")
    _, ref, ref_opt = build(None, 42, "cpu")
    log = text.epoch(model, opt, batch, labels, 42, 1, "cpu", mode)
    assert [b for b, _ in model.seen] == [4, 4, 4, 4, 4, 1]
    base = long.epoch(ref, ref_opt, ref_batch, labels, 42, 1, "cpu", "long192")
    assert log["lr"] == base["lr"] and log["head_lr"] == base["head_lr"] and log["steps"] == 2
    equal = all(torch.equal(a, b) for a, b in zip(model.parameters(), ref.parameters()))
    if mode == "surprise_aux":
        assert log["loss"] > base["loss"] and not equal
    else:
        assert log == base and equal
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
