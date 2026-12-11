"""Authenticate historical Train/Dev evidence and derive the locked 274-ID cohort."""

from csv import DictReader
from hashlib import sha256
from io import StringIO
import json
from pathlib import PurePosixPath
import tarfile

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_r01_r.reference import ReferenceError

from .spec import ROOT

FROZEN = {
    "r03": ("V2-R03", "20261210/merc_v2_r03/analysis/batches/r2_v2_r03_seed100_01.tar.gz",
            "534e81ec226250a82267ae0187a36a70583aa6cad5c3e215e27502c627663112", 35),
    "r03_bce": ("V2-R03-BCE", "20261210/merc_v2_r03_bce/analysis/batches/r2_v2_r03_bce_seed100_01.tar.gz",
                "67bb7fb2080db8f85b9033485ee8f77e070d263ee6b1ddb68ff42dc9db2adb04", 40),
    "r04": ("V2-R04", "20261211/merc_v2_r04/analysis/batches/r2_v2_r04_seed100_fix01_01.tar.gz",
            "067b025137b93daecfa5ab1c06be52745c8ee3ab5e93cfec2d2e58b67861a614", 36),
}
DIAGNOSIS_005_GPT_SHA = "0792bdee8d787d69e6f844416fd10556e61adbc8775f410ac429d31aea64596a"


def arguments(parser):
    from pathlib import Path
    for key, (_, path, _, _) in FROZEN.items():
        parser.add_argument("--" + key.replace("_", "-") + "-archive", type=Path, default=ROOT / "outputs" / path)


def asset_paths(args):
    return {key: getattr(args, key + "_archive") for key in FROZEN}


def indexed_archive(path, expected, count):
    if sha256_file(path) != expected:
        raise ReferenceError(f"unexpected historical outer SHA256: {path.name}")
    with tarfile.open(path, "r:gz") as tar:
        entries = tar.getmembers()
        names = {member.name for member in entries}
        index_name = "analysis_bundle_manifest.json"
        if len(names) != len(entries) or any(not member.isfile() or
                PurePosixPath(member.name).is_absolute() or ".." in PurePosixPath(member.name).parts
                or "\\" in member.name for member in entries):
            raise ReferenceError("unsafe or duplicate historical archive member")
        def raw(name):
            return tar.extractfile(name).read()
        index = json.loads(raw(index_name))
        identity = json.loads(raw("identity.json"))
        validate_hold(index)
        validate_hold(identity)
        if (count != len(index["files"]) or names != set(index["files"]) | {index_name}
                or index["mode"] != "formal" or index["updates"] != 210
                or identity["recipe"]["training"]["seed"] != 100
                or any(sha256(raw(name)).hexdigest() != digest for name, digest in index["files"].items())):
            raise ReferenceError("historical member hashes, run budget or scope differ")
        rows = list(DictReader(StringIO(raw("tables/predictions.csv").decode("utf-8"))))
    if sha256_file(path) != expected:
        raise ReferenceError("historical archive changed during read")
    return rows


def cohort(args, reference):
    old = reference.paired["references"][PRODUCT]["Best"]["predictions"]
    base = {(row["dialogue_id"], row["utterance_id"]): (row["true_label"], row["predicted_label"])
            for row in old}
    common = {key for key, (label, pred) in base.items() if label != pred}
    paths = asset_paths(args)
    for key, (arm, _, digest, count) in FROZEN.items():
        rows = indexed_archive(paths[key], digest, count)
        for selected_arm in (arm, PRODUCT):
            selected = [row for row in rows if row["endpoint"] == "Best" and row["arm"] == selected_arm]
            pairs = {(row["dialogue_id"], row["utterance_id"]):
                     (int(row["true_label_id"]), int(row["predicted_label_id"])) for row in selected}
            if (len(selected) != 980 or pairs.keys() != base.keys() or any(
                    gold != base[k][0] or pred not in range(6) for k, (gold, pred) in pairs.items())
                    or selected_arm == PRODUCT and pairs != base):
                raise ReferenceError("historical cohort identities or predictions differ from V1")
            common.intersection_update(k for k, (gold, pred) in pairs.items() if gold != pred)
    if len(common) != 274:
        raise ReferenceError("authenticated historical common error population is not 274")
    keys = [list(k) for k in sorted(common)]
    return {"keys": keys, "sha256": json_identity(keys), "count": len(keys),
            "archives": {key: digest for key, (_, _, digest, _) in FROZEN.items()},
            "diagnosis_005_gpt": {"sha256": DIAGNOSIS_005_GPT_SHA, "authenticated_members": 7}}
