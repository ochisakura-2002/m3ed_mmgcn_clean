"""Stream from the pinned R30 Git object in the original checkout. Standard library only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

FROZEN = "0eec4b9538fe144c57d39e294db9406e81706aefda603a2aed0a78b4c75ad4b7"
SOURCE = "outputs/20261222/merc_paper_validation/frozen_r16"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plain(path):
    return path.resolve() == path and not path.is_symlink() and path.is_file()


def check(ok, reason):
    if not ok:
        raise SystemExit("STOP " + str(reason))


def inventory(root):
    """List only Train/Dev candidates and stat exact dependencies. No feature decoding."""
    meld = root.parent / "data/MELD"
    iemo = root.parent / "data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1"
    r19 = root / "outputs/20261224/merc_seed_study/analysis/batches/seed_study_2026"
    for folder in (meld, root.parent/"data/meld", root.parent/"datasets/MELD", root.parent/"MELD_features"):
        if not folder.is_dir() or folder.resolve() != folder:
            continue
        for path in sorted(folder.iterdir()):
            name = path.name.lower()
            if "test" not in name and any(s in name for s in ("train", "dev", "project", "split", "cache")):
                print("CANDIDATE", folder.name, path.name)
    for folder in ("data/MELD", "data/meld", "datasets/MELD", "MELD_features"):
        for split in ("train", "dev"):
            path = root / folder / (split + "_data_roberta_mm.json.feature")
            if plain(path):
                print("CANDIDATE", path.relative_to(root), path.stat().st_size)
    for folder, names in (
        (meld/"r29_train_dev_v1", ("manifest.json", "train.npz", "dev.npz")),
        (iemo, ("train_dev_tav.pkl", "train_dev_provenance.json", "model_input_manifest.csv")),
        (r19, ("seed_study_2026.zip",)),
    ):
        for name in names:
            path = folder/name
            print(name, path.stat().st_size if plain(path) else "MISSING_OR_LINK")
            if name == "manifest.json" and plain(path) and 0 < path.stat().st_size <= 16384:
                raw = path.read_bytes()
                print("MANIFEST_SHA256", sha(raw))
                try:
                    obj = json.loads(raw)
                    print("MELD_SOURCE", obj.get("schema"), obj.get("source_sha256"))
                except (ValueError, AttributeError):
                    print("INVALID_MANIFEST")


def export(root):
    src = root / SOURCE

    def read(name, limit):
        path = src / name
        check(plain(path) and 0 < path.stat().st_size <= limit, path)
        return path.read_bytes()

    files = {"receipt.json": read("receipt.json", 16384)}
    rec = json.loads(files["receipt.json"])
    check(sha(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()) == FROZEN, "R16 receipt mismatch")
    for name, digest in rec["files"].items():
        files[name] = read(name, 128 << 20)
        check(sha(files[name]) == digest, name+" SHA256 mismatch")
    meta = {k:dict(bytes=len(v), sha256=sha(v)) for k,v in files.items()}
    print("R16_MATCH", json.dumps(meta, sort_keys=True))
    base = root / "outputs/20261227/merc_r30_private/analysis/batches"
    check(base.resolve() == base, base)
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="r16_", dir=str(base))) / "R30_R16_private.zip"
    with ZipFile(out, "x") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("transfer.json", json.dumps(dict(source=str(src), files=meta), indent=2)+"\n")
    with ZipFile(out) as archive:
        check(archive.testzip() is None, "zip CRC")
    digest = sha(out.read_bytes())
    out.with_suffix(".zip.sha256").write_text(digest+"  "+out.name+"\n", encoding="ascii")
    print("ZIP", out)
    print("SHA256", digest)
    return out


if __name__ == "__main__":
    os.umask(0o077)
    root = Path.cwd()
    check(root.name == "m3ed_mmgcn_clean" and
          Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()) == root,
          "run in original checkout")
    subprocess.run(["python3", "-B", "scripts/dev/check_workstream.py", "multidag"], check=True)
    inventory(root)
    export(root)
