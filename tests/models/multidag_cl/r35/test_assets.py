"""Synthetic transfers only, including the simulated HTTPS response."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
from types import SimpleNamespace
from urllib.request import Request
from zipfile import ZipFile, ZipInfo

import pytest
import torch

from scripts.runtime.multidag_cl_r35 import assets as a


def pin(monkeypatch, key, content):
    monkeypatch.setitem(a.HASHES, key, sha256(content).hexdigest())
    monkeypatch.setitem(a.SIZES, key, len(content))


@pytest.fixture
def files(monkeypatch):
    rows = (b"Utterance,Speaker,Dialogue_ID,Utterance_ID,Emotion\n"
            b"a,X,0,0,neutral\nb,Y,0,2,surprise\nc,X,0,3,fear\n")
    scores = torch.eye(7)[:3].tolist()
    ref = dict(hold="HOLD", labels=a.LABELS, seeds=a.SEEDS,
               keys=[[1039, 0, 0, 0], [1039, 1, 1, 1], [1039, 2, 0, 2]],
               shared={str(s): dict(scores=scores, correct=3) for s in a.SEEDS})
    items = {k: k.encode() for k in a.HASHES}
    items.update({"input/train_sent_emo.csv": rows, "input/dev_sent_emo.csv": rows,
                  "input/shared_meld.json": json.dumps(ref).encode()})
    for k, raw in items.items():
        pin(monkeypatch, k, raw)
    monkeypatch.setattr(a, "COUNTS", {"train": (1, 3), "dev": (1, 3)})
    monkeypatch.setattr(a, "build_opener", lambda *args: pytest.fail("unexpected network"))
    return items


def archive(home, items, monkeypatch, *, lite=False, link=False):
    path = home / ("R35_inputs.zip" if lite else "R21_MELD_only.zip")
    with ZipFile(path, "w") as z:
        for k, raw in items.items():
            if not lite or k != a.WEIGHT:
                member = ZipInfo(a.NAME + "/" + k)
                if link and k == "roberta/config.json":
                    member.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(member, raw)
        if not lite:
            z.writestr(a.NAME + "/r21.py", b"raise RuntimeError('must never run')")
            z.writestr("../unexpected", b"do not extract")
    monkeypatch.setitem(a.ARCHIVES, path.name, (path.stat().st_size, sha256(path.read_bytes()).hexdigest()))
    return path


def response(monkeypatch, raw):
    calls = []

    def open_url(url, timeout):
        calls.append((url, timeout))
        stream = BytesIO(raw)
        stream.status, stream.headers = 200, {}
        return stream

    monkeypatch.setattr(a, "build_opener", lambda handler: SimpleNamespace(open=open_url))
    return calls


def test_full_offline_reuse_and_r21_schema(tmp_path, files, monkeypatch):
    archive(tmp_path, files, monkeypatch, lite=True)
    original = archive(tmp_path, files, monkeypatch)
    root = a.stage(tmp_path, tmp_path / "stage")
    assert set(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == set(files)
    assert not (tmp_path / "unexpected").exists()
    tr, dv, yt, yd, scores = a.load(root)
    assert tr == dv and set(dv[0]) == {"Utterance", "Speaker", "Dialogue_ID", "Utterance_ID"}
    assert yd.tolist() == yt.tolist() == [0, 1, 2] and yd.dtype == torch.long
    assert list(scores) == list(a.SEEDS) and all(x.dtype == torch.float64 for x in scores.values())
    assert a.stage(tmp_path, root) == root
    root.rename(tmp_path / a.NAME)
    assert a.stage(tmp_path, tmp_path / "unused") == tmp_path / a.NAME
    assert not (tmp_path / "unused").exists() and original.is_file()


def test_light_resume_without_publishing_partial_or_wrong_weight(tmp_path, files, monkeypatch):
    archive(tmp_path, files, monkeypatch, lite=True)
    dest = tmp_path / "private"
    raw = files[a.WEIGHT]
    for bad in (raw[:-1], raw + b"x", b"!" * len(raw)):
        calls = response(monkeypatch, bad)
        with pytest.raises(RuntimeError, match="R21_MELD_only.zip"):
            a.stage(tmp_path, dest)
        assert calls == [(a.URL, 90)] and a._present(dest) == set(files) - {a.WEIGHT}
        assert not list(dest.glob(".r35-*"))
    before = (dest / "input/shared_meld.json").stat().st_mtime_ns
    calls = response(monkeypatch, raw)
    assert a.stage(tmp_path, dest) == a.stage(tmp_path, dest) == dest
    assert (dest / "input/shared_meld.json").stat().st_mtime_ns == before
    assert (dest / a.WEIGHT).read_bytes() == raw and len(calls) == 1


def test_invalid_bundle_and_member_never_download(tmp_path, files, monkeypatch):
    dest = tmp_path / "stage"
    path = archive(tmp_path, files, monkeypatch, lite=True)
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="SHA-256"):
        a.stage(tmp_path, dest)
    archive(tmp_path, files, monkeypatch, lite=True, link=True)
    with pytest.raises(ValueError, match="archive member"):
        a.stage(tmp_path, dest)
    assert not dest.exists()
    archive(tmp_path, files, monkeypatch, lite=True)
    monkeypatch.setitem(a.HASHES, "input/shared_meld.json", "0"*64)
    with pytest.raises(ValueError, match="SHA-256"):
        a.stage(tmp_path, dest)
    assert not (dest / a.WEIGHT).exists()


def test_refuses_existing_bad_input_and_link(tmp_path, files, monkeypatch):
    archive(tmp_path, files, monkeypatch)
    dest = tmp_path / "stage"
    p = dest / "input/train_sent_emo.csv"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"do not replace")
    with pytest.raises(ValueError, match="file or size"):
        a.stage(tmp_path, dest)
    assert p.read_bytes() == b"do not replace"
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == p.parent or original(path))
    with pytest.raises(ValueError, match="link"):
        a.stage(tmp_path, dest)
    assert p.read_bytes() == b"do not replace"


@pytest.mark.parametrize("kind", ["hold", "speaker", "score", "order"])
def test_load_detects_semantic_drift_even_when_hash_rebound(tmp_path, files, monkeypatch, kind):
    archive(tmp_path, files, monkeypatch)
    root = a.stage(tmp_path, tmp_path / "stage")
    k = "input/shared_meld.json"
    ref = json.loads(files[k])
    if kind == "hold":
        ref["hold"] = "changed"
    elif kind == "speaker":
        ref["keys"][2][2] = 1
    elif kind == "score":
        ref["shared"]["42"]["correct"] = 0
    raw = json.dumps(ref).encode()
    if kind == "order":
        k = "input/dev_sent_emo.csv"
        raw = files[k].replace(b"Y,0,2", b"Y,0,0")
    pin(monkeypatch, k, raw)
    (root/k).write_bytes(raw)
    with pytest.raises(ValueError):
        a.load(root)


def test_redirect_allowlist():
    follow = a._Redirect().redirect_request
    for u in ("http://huggingface.co/foo", "https://huggingface.co.evil.invalid/a",
              "https://host@huggingface.co/a", "https://huggingface.co:8080/a"):
        with pytest.raises(ValueError, match="redirect"):
            follow(Request(a.URL), None, 302, "", {}, u)
    safe = "https://cas-bridge.xethub.hf.co/a"
    assert follow(Request(a.URL), None, 302, "", {}, safe).full_url == safe


def test_old_incomplete_tree_preserved_with_full_zip(tmp_path, files, monkeypatch):
    archive(tmp_path, files, monkeypatch)
    old = tmp_path / a.NAME / "roberta/config.json"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"unrelated")
    dest = a.stage(tmp_path, tmp_path / "new")
    assert (dest / "roberta/config.json").read_bytes() == files["roberta/config.json"]
    assert old.read_bytes() == b"unrelated"


def test_interrupt_does_not_publish_partial_file(tmp_path, files, monkeypatch):
    archive(tmp_path, files, monkeypatch, lite=True)

    class Interrupted(BytesIO):
        status, headers = 200, {}

        def read(self, size):
            if self.tell():
                raise KeyboardInterrupt
            return super().read(1)

    def interrupt(*args, **kwargs):
        return Interrupted(files[a.WEIGHT])

    dest = tmp_path / "resume"
    monkeypatch.setattr(a, "build_opener", lambda handler: SimpleNamespace(open=interrupt))
    with pytest.raises(KeyboardInterrupt):
        a.stage(tmp_path, dest)
    assert not (dest / a.WEIGHT).exists() and not list(dest.glob(".r35-*"))
    calls = response(monkeypatch, files[a.WEIGHT])
    assert a.stage(tmp_path, dest) == dest and len(calls) == 1
