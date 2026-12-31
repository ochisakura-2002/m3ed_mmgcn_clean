"""Stage only seven pinned R21 files. Never import or execute code from a transfer."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import ZipFile

NAME = "R21_MELD_only"
WEIGHT = "roberta/model.safetensors"
URL = ("https://huggingface.co/FacebookAI/roberta-base/resolve/"
       "e2da8e2f811d1448a5b465c236feacd80ffbac7b/model.safetensors")
HASHES = {
    "input/train_sent_emo.csv": "d2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db",
    "input/dev_sent_emo.csv": "2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c",
    "input/shared_meld.json": "83e0b93ab5d8cb686044e07f98ab79d55a987e11240bf59df25c4abfe7ddc666",
    "roberta/config.json": "ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9",
    "roberta/tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "roberta/tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    WEIGHT: "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
}
SIZES = {"input/train_sent_emo.csv": 1119290, "input/dev_sent_emo.csv": 121640,
         "input/shared_meld.json": 786166, "roberta/config.json": 481,
         "roberta/tokenizer_config.json": 25, "roberta/tokenizer.json": 1355863, WEIGHT: 498818054}
ARCHIVES = {
    NAME + ".zip": (500244934, "2041c1bc89343da3edf2b1671948faf32267a5e8e1bc610cbccb01ee6ef61ce5"),
    "R35_inputs.zip": (1314846, "6ce3272411a8cf63fb20d79c293b7be9dd627206a2670614372e7349d872cca7"),
}
SEEDS = (42, 100, 2024, 2026, 3407)
LABELS = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
COUNTS = {"train": (1038, 9989), "dev": (114, 1109)}
BLOCK = 4 << 20


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _safe(path):
    p = Path(path).absolute()
    _need(not p.is_symlink() and p.resolve() == p, "unsafe R35 path or link")
    return p


def _transfer(source, size, digest, target=None):
    """Bound reads even when a server supplies no Content-Length."""
    h, left = sha256(), size
    while left:
        block = source.read(min(left, BLOCK))
        _need(0 < len(block) <= left, "truncated or oversized R35 input")
        h.update(block)
        if target is not None:
            target.write(block)
        left -= len(block)
    _need(not source.read(1) and h.hexdigest() == digest, "R35 length or SHA-256 mismatch")


def _verify(path, size, digest):
    _need(_safe(path).is_file() and path.stat().st_size == size, "incorrect R35 file or size")
    with path.open("rb") as source:
        _transfer(source, size, digest)


def _present(root, folders=("input", "roberta")):
    """Check each existing file before reuse. Refuse extra tokenizer/model inputs."""
    found = set()
    for folder in folders:
        base = _safe(root / folder)
        if not base.exists():
            continue
        _need(base.is_dir(), "R35 asset folder required")
        for path in base.iterdir():
            key = folder + "/" + path.name
            _need(key in HASHES, "unexpected R35 asset")
            _verify(path, SIZES[key], HASHES[key])
            found.add(key)
    return found


def _publish(root, key, source):
    """A temporary file never appears under input/ or roberta/. Publish without replacing."""
    dest = _safe(root / key)
    dest.parent.mkdir(mode=0o700, exist_ok=True)
    _need(not dest.exists(), "refusing to overwrite R35 input")
    with NamedTemporaryFile(dir=root, prefix=".r35-", delete=False) as target:
        temp = Path(target.name)
        try:
            _transfer(source, SIZES[key], HASHES[key], target)
            target.flush()
            os.fsync(target.fileno())
            target.close()
            os.link(temp, _safe(dest))
        finally:
            target.close()
            temp.unlink(missing_ok=True)


class _Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        host = u.hostname or ""
        _need(u.scheme == "https" and u.port in (None, 443) and u.username is None and u.password is None
              and (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))),
              "unsafe model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(root):
    try:
        with build_opener(_Redirect()).open(URL, timeout=90) as response:
            size = response.headers.get("Content-Length")
            _need(response.status == 200 and (size is None or int(size) == SIZES[WEIGHT]), "invalid model response")
            _publish(root, WEIGHT, response)
    except Exception:
        raise RuntimeError("RoBERTa download or verification failed. Upload the original R21_MELD_only.zip "
                           "to the same home directory and retry.") from None


def _stage_zip(path, dest, have):
    lite = path.name == "R35_inputs.zip"
    wanted = set(HASHES) - ({WEIGHT} if lite else set())
    size, digest = ARCHIVES[path.name]
    _need(path.is_file() and path.stat().st_size == size, "wrong R35 archive size")
    with path.open("rb") as source:
        _transfer(source, size, digest)
        source.seek(0)
        with ZipFile(source) as archive:
            names = archive.namelist()
            _need(len(set(names)) == len(names) and (not lite or len(names) == len(wanted)),
                  "unexpected R35 archive inventory")
            members = {}
            for key in wanted:
                name = NAME + "/" + key
                _need(name in names, "missing R35 archive member")
                item = archive.getinfo(name)
                _need(stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG)
                      and item.file_size == SIZES[key] and not (item.flag_bits & 1), "invalid R35 archive member")
                members[key] = item
            dest.mkdir(mode=0o700, parents=True, exist_ok=True)
            for key in sorted(wanted - have):
                with archive.open(members[key]) as stream:
                    _publish(dest, key, stream)
    if lite:
        present = _present(dest)
        _need(present == wanted, "light transfer requires six verified inputs and no model")
        _download(dest)
    _need(_present(dest) == set(HASHES), "incomplete staged R35 inputs")
    return dest


def stage(home: Path, dest: Path) -> Path:
    """Use a complete read-only R21 tree, an existing stage, the full ZIP, then the light ZIP."""
    home, dest = _safe(home), _safe(dest)
    source = _safe(home / NAME)
    if source.is_dir():
        try:
            if _present(source) == set(HASHES):
                return source
        except (OSError, ValueError):
            # A damaged old checkout can be bypassed only with the full, independently
            # authenticated ZIP. Do not repair it or silently initiate a download.
            if not _safe(home / (NAME + ".zip")).is_file():
                raise
    _need(source != dest and source not in dest.parents, "R21 input directory is read-only")
    have = _present(dest)
    if have == set(HASHES):
        return dest
    for name in ARCHIVES:
        path = _safe(home / name)
        if path.exists():
            return _stage_zip(path, dest, have)
    raise FileNotFoundError("Provide R21_MELD_only.zip or R35_inputs.zip in " + str(home))


def load(root: Path):
    """Return R21-compatible text rows, CPU labels and seed-indexed frozen Dev logits."""
    import torch

    root = _safe(root)
    _need(_present(root, ("input",)) == {k for k in HASHES if k.startswith("input/")}, "missing R35 text input")
    folder = root / "input"
    ref = json.loads((folder / "shared_meld.json").read_bytes())
    _need(ref["hold"] == "HOLD" and ref["seeds"] == list(SEEDS) and ref["labels"] == list(LABELS)
          and set(ref["shared"]) == {str(s) for s in SEEDS}, "wrong R21 identity or HOLD")

    def split(name):
        with (folder / (name + "_sent_emo.csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [(int(r["Dialogue_ID"]), int(r["Utterance_ID"])) for r in rows]
        _need(ids == sorted(set(ids)) and (len({d for d, _ in ids}), len(rows)) == COUNTS[name],
              "incorrect MELD order or coverage")
        y = torch.tensor([LABELS.index(r["Emotion"]) for r in rows], dtype=torch.long)
        keep = ("Utterance", "Speaker", "Dialogue_ID", "Utterance_ID")
        return [{k: r[k] for k in keep} for r in rows], y

    tr, yt = split("train")
    dv, yd = split("dev")
    _need(len(dv) == len(ref["keys"]), "Dev key coverage changed")
    # The CSV utterance IDs have gaps. R19/R21 use contiguous positions within each dialogue.
    seen, speakers = {}, {}
    for row, y, key in zip(dv, yd.tolist(), ref["keys"]):
        did = int(row["Dialogue_ID"]) + 1039
        pos = seen.get(did, 0)
        ids = speakers.setdefault(did, {})
        speaker = ids.setdefault(row["Speaker"], len(ids))
        _need(key == [did, pos, speaker, y], "MELD Dev row alignment changed")
        seen[did] = pos + 1
    scores = {}
    for seed in SEEDS:
        entry = ref["shared"][str(seed)]
        x = torch.tensor(entry["scores"], dtype=torch.float64)
        _need(tuple(x.shape) == (len(dv), len(LABELS)) and torch.isfinite(x).all()
              and int((x.argmax(-1) == yd).sum()) == entry["correct"], "invalid frozen MELD Dev logits")
        scores[seed] = x
    return tr, dv, yt, yd, scores
