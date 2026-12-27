"""No corpus or weights. Exercise the real restricted decoder and R29 NPZ reader on synthetic data."""
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
import pytest

from scripts.runtime.multidag_cl_meld_tuning import project_once as p


def fixture(root, monkeypatch, full=False):
    """Build only artificial training and development dialogues with identifiable rows."""
    if not full:
        monkeypatch.setattr(p.legacy, "_SPLITS", {"train": ((0, 2), 5), "dev": ((1039,), 3)})
    bundle = [{} for _ in range(7)] + [set(), None, None]
    for split, (ids, count) in p.legacy._SPLITS.items():
        for i, did in enumerate(ids):
            n = count // len(ids) + int(i < count % len(ids))
            bundle[0][did] = list(range(1, 2*n + 1, 2))
            bundle[1][did] = np.eye(9, dtype=np.int64)[np.arange(n) % 9]
            bundle[2][did] = [j % 7 for j in range(n)]
            for _, slot, width in p.legacy._FEATURES:
                bundle[slot][did] = np.full((n, width), did + slot, dtype=np.float32)
            bundle[5][did][-1] = 0
            bundle[6][did] = ["synthetic"] * n
            bundle[7].add(did)
    expected, info = p.legacy._project(bundle)
    info.update(batch_size=32, population={s: p.mr.population(rows) for s, rows in expected.items()})
    rec = dict(meld=info)
    info["dev_keys"] = p.inputs.population("meld", expected, rec)
    # Protocol 3 spells GLOBAL without a length prefix. Match the original NumPy 1 namespace.
    raw = pickle.dumps(bundle, protocol=3).replace(b"cnumpy._core.multiarray\n", b"cnumpy.core.multiarray\n")
    monkeypatch.setattr(p.legacy, "MELD_SIZE", len(raw))
    info["sha256"] = sha256(raw).hexdigest()
    monkeypatch.setattr(p, "SOURCE", info["sha256"])
    source = root / "synthetic.pkl"
    source.write_bytes(raw)
    return source, root / "out" / "split", rec, expected


@pytest.fixture
def pair(tmp_path, monkeypatch):
    return fixture(tmp_path, monkeypatch)


def assert_same(actual, expected):
    assert set(actual) == set(expected) == {"train", "dev"}
    for split in expected:
        assert len(actual[split]) == len(expected[split])
        for a, b in zip(actual[split], expected[split]):
            assert set(a) == set(b) and a["id"] == b["id"]
            for k in ("speakers", "labels", "text", "audio", "visual"):
                assert a[k].dtype == b[k].dtype and p.torch.equal(a[k], b[k])


def test_exact_roundtrip_and_idempotence(pair, monkeypatch):
    source, dest, rec, expected = pair
    decoder, calls = p.legacy._Restricted, []

    class Guard:
        def __init__(self, obj, allowed):
            self.obj, self.allowed = obj, allowed

        def __getitem__(self, key):
            assert key in self.allowed
            return self.obj[key]

        def __iter__(self):
            pytest.fail("must not enumerate source records")

    class Spy(decoder):
        def load(self):
            calls.append("load")
            bundle = super().load()
            columns = [Guard(bundle[j], {0, 2, 1039}) for j in range(7)]
            return Guard(columns, set(range(7)))

    monkeypatch.setattr(p.legacy, "_Restricted", Spy)
    actual, proof, n = p.project(dest, rec, "rev", source=source)
    assert n == 1 and proof["mixed_decodes"] == 1 and proof["test_forward_count"] == 0
    assert_same(actual, expected)
    assert {f.name for f in dest.iterdir()} == {"manifest.json", "dev.npz", "train.npz"}
    for name in p.FILES:
        with np.load(dest/name, allow_pickle=False) as z:
            assert set(z.files) == {"dialogue_ids", "lengths", "labels", "speakers", "text", "audio", "visual"}
            assert all(not z[k].dtype.hasobject for k in z.files)
    source.unlink()
    for mode in (source, None):
        data, repeated, n = p.project(dest, rec, "rev", source=mode)
        assert_same(data, expected)
        assert n == 0 and repeated == proof
    assert calls == ["load"]


@pytest.mark.parametrize("case", ["hash", "size", "destination", "no-permission", "lock"])
def test_refuse_before_decode(pair, monkeypatch, case):
    source, dest, rec, _ = pair
    ticket = dest.parent / p.TICKET
    monkeypatch.setattr(p, "_extract", lambda _: pytest.fail("decoder reached"))
    if case == "hash":
        monkeypatch.setattr(p, "SOURCE", "0"*64)
    if case == "size":
        source.write_bytes(b"short")
    if case == "destination":
        dest.mkdir(parents=True)
    if case == "no-permission":
        source = None
    if case == "lock":
        ticket.mkdir(parents=True)
        with p.batch_lock(ticket/"export.lock"):
            with pytest.raises((OSError, ValueError)):
                p.project(dest, rec, "rev", source=source)
    else:
        with pytest.raises(ValueError):
            p.project(dest, rec, "rev", source=source)
    assert not (ticket/"DECODE_STARTED").exists()


def test_failure_never_reopens_source(pair, monkeypatch):
    source, dest, rec, _ = pair
    calls = []

    def fail(_):
        calls.append(1)
        raise ValueError("private value")

    monkeypatch.setattr(p, "_extract", fail)
    with pytest.raises(RuntimeError, match="stopped") as err:
        p.project(dest, rec, "rev", source=source)
    assert "private value" not in str(err.value)
    assert (dest.parent/p.TICKET/"DECODE_STARTED").is_file()
    with pytest.raises(ValueError):
        p.project(dest, rec, "rev", source=source)
    assert calls == [1] and not dest.exists()


@pytest.mark.parametrize("missing", ["dev.npz", "manifest.json", "receipt.json"])
def test_interrupted_export(pair, monkeypatch, missing):
    source, dest, rec, expected = pair
    save = p._new

    def crash(path, raw):
        if path.name == missing:
            raise OSError("interrupted")
        save(path, raw)

    monkeypatch.setattr(p, "_new", crash)
    with pytest.raises(OSError, match="interrupted"):
        p.project(dest, rec, "rev", source=source)
    assert not dest.exists()
    source.unlink()
    monkeypatch.setattr(p, "_new", save)
    if missing == "dev.npz":
        with pytest.raises(ValueError, match="incomplete"):
            p.project(dest, rec, "rev", source=source)
        assert not dest.exists()
    else:
        with pytest.raises(ValueError, match="no completed export"):
            p.project(dest, rec, "rev")
        assert not dest.exists()
        data, _, n = p.project(dest, rec, "rev", source=source)
        assert n == 0
        assert_same(data, expected)


@pytest.mark.parametrize("field", ["population", "zero_rows", "mask", "source"])
def test_no_publish_on_reference_mismatch(pair, field):
    source, dest, rec, _ = pair
    if field == "population":
        rec["meld"]["population"]["train"] = "bad"
    elif field == "zero_rows":
        rec["meld"]["zero_rows"]["dev"]["visual"] += 1
    elif field == "mask":
        rec["meld"]["dev_keys"][0][-1] = not rec["meld"]["dev_keys"][0][-1]
    else:
        rec["meld"]["sha256"] = "bad"
    with pytest.raises(ValueError):
        p.project(dest, rec, "rev", source=source)
    assert not dest.exists()


@pytest.mark.parametrize("name", ["train.npz", "dev.npz", "manifest.json", "extra", "receipt.json"])
def test_tampering_never_reexports(pair, name):
    source, dest, rec, _ = pair
    p.project(dest, rec, "rev", source=source)
    bad = (dest.parent/p.TICKET if name == "receipt.json" else dest)/name
    if bad.exists():
        bad.chmod(0o600)
    bad.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        p.project(dest, rec, "rev", source=source)
    assert bad.read_bytes() == b"tampered"


def test_dev_replay_is_dev_only(monkeypatch):
    forbidden = object()
    dev = object()
    rec = dict(environment=dict(process_diagnostics=dict(math_environment={})), meld=dict(population={}))
    model = object()
    monkeypatch.setattr(p.inputs, "formal_environment", lambda _: None)
    monkeypatch.setattr(p.freeze, "manifest", lambda: {"meld": {"population": {}, "batch_size": 32}})
    monkeypatch.setattr(p, "_read", lambda path, limit: json.dumps({}).encode())
    monkeypatch.setattr(p.evidence, "FROZEN", p.mr.digest({}))
    monkeypatch.setattr(p.freeze, "load_model", lambda d, ds, device: model if ds == "meld" else None)

    def evaluate(actual, rows, size, device):
        assert actual is model and rows is dev and size == 32
        return {}, []

    monkeypatch.setattr(p.mr, "evaluate", evaluate)
    monkeypatch.setattr(p.freeze, "_check_replay", lambda spec, ds, metrics, rows: ds)
    assert p.replay_dev(dict(train=forbidden, dev=dev), rec) == "meld"


def test_original_dialogue_counts_synthetic(tmp_path, monkeypatch):
    import tempfile

    threads = p.torch.get_num_threads()
    try:
        p.torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=tmp_path) as folder:
            src, dest, rec, reference = fixture(Path(folder).resolve(), monkeypatch, full=True)
            data, proof, n = p.project(dest, rec, "rev", source=src)
            assert_same(data, reference)
            assert n == 1 and proof["counts"] == {"train": [1038, 9989], "dev": [114, 1109]}
            assert tuple(p.legacy._SPLITS["train"][0]) == tuple(i for i in range(1039) if i != 60)
            assert tuple(p.legacy._SPLITS["dev"][0]) == tuple(range(1039, 1153))
            src.unlink()
            data, repeated, n = p.project(dest, rec, "rev")
            assert repeated == proof and n == 0
            assert_same(data, reference)
    finally:
        p.torch.set_num_threads(threads)
