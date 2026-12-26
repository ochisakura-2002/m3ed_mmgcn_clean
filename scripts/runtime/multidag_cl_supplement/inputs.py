"""Bind R29 to the R19 receipt and the authenticated Train/Dev projections.

The IEMOCAP stage uses only the SHA-pinned Train/Dev projection. It does
not probe any MELD files. The later MELD stage also needs IEMOCAP to
reproduce the R19 seed-2026 RNG initialization, and this separate input:
../data/MELD/r29_train_dev_v1/{manifest.json,train.npz,dev.npz}
manifest.json: {"schema":"meld_train_dev_v1","source_sha256":<R19 source digest>,
                "sha256":{"train.npz":<digest>,"dev.npz":<digest>}}
Each split contains only int64 dialogue_ids and lengths [D], int64 speakers
and labels [N], and float32 text [N,600], audio [N,300], visual [N,342].
Use the original dialogue order, with contiguous unpadded utterance blocks.
The local manifest pins repeatability. Complete-input replay independently
checks numerical agreement with the historical predictions.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch
import torch.distributed.nn  # noqa: F401  Keep generated helper stable in collection.

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import load_projected_train_dev
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_paper_validation.training import population
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    FORMAL_ROOT, ROOT, candidate_source_binding, git_head, inside, ordered_turns, require, validate_chain,
)
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory
from scripts.runtime.multidag_cl_seed_study import bundle, evidence
from scripts.runtime.multidag_cl_seed_study.spec import CONFIG, PLAN, SEEDS
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.runtime.multidag_cl_v2_r01_r.spec import PROJECTION, PROJECTION_HASHES
from scripts.runtime.multidag_cl_v2_r03.preflight import static_support
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment

ARCHIVE_SHA256 = "8e06564ec1f78734eec36d23507966c4b395e9a20af63bcde7ffc027836cbed0"
MELD_PROJECTION = Path("../data/MELD/r29_train_dev_v1")
SPLITS = ("train", "dev")
WIDTHS = {"text": 600, "audio": 300, "visual": 342}


def _archive(path):
    require(path.is_file() and sha256_file(path) == ARCHIVE_SHA256, "missing or changed R19 archive")
    with ZipFile(path) as source:
        rec = json.loads(source.read("receipt.json"))
    require(not rec["synthetic"] and bundle._receipt(rec) == list(SEEDS), "incorrect historical seed panel")
    return rec


def _projected_utterances(raw, info, split):
    dialogues, count = info["counts"][split]
    fields = {"dialogue_ids", "lengths", "speakers", "labels", *WIDTHS}
    with ZipFile(BytesIO(raw)) as archive:
        require(len(archive.infolist()) == len(fields)
                and set(archive.namelist()) == {k + ".npy" for k in fields}
                and sum(item.file_size for item in archive.infolist()) <= (128 << 20),
                f"unexpected MELD {split} array inventory")
    with np.load(BytesIO(raw), allow_pickle=False) as package:
        arrays = {k: package[k] for k in fields}
    for key, values in arrays.items():
        if key in WIDTHS:
            require(values.shape == (count, WIDTHS[key]) and values.dtype == np.float32
                    and np.isfinite(values).all()
                    and int((~values.any(axis=1)).sum()) == info["zero_rows"][split][key],
                    f"invalid MELD {split} features or visibility: {key}")
        else:
            n = dialogues if key in ("dialogue_ids", "lengths") else count
            require(values.shape == (n,) and values.dtype == np.int64, f"invalid MELD {split} {key}")
    lengths, ids = arrays.pop("lengths").tolist(), arrays.pop("dialogue_ids").tolist()
    require(sum(lengths) == count and min(lengths) > 0 and len(set(ids)) == dialogues,
            "inconsistent MELD projection boundaries")
    x = {k: torch.from_numpy(v) for k, v in arrays.items()}
    rows, offset = [], 0
    for did, n in zip(ids, lengths):
        rows.append(dict(id=did, **{k: t[offset:offset+n] for k, t in x.items()}))
        offset += n
    require(mr.population(rows) == info["population"][split], f"MELD {split} identities or labels changed")
    return rows


def _meld(directory, info):
    require(directory.is_dir(), "missing Train/Dev-only MELD projection")
    manifest = inside(directory / "manifest.json", directory)
    require(manifest.is_file(), "incomplete MELD projection")
    raw = manifest.read_bytes()
    spec = json.loads(raw)
    require(set(spec) == {"schema", "source_sha256", "sha256"} and spec["schema"] == "meld_train_dev_v1"
            and spec["source_sha256"] == info["sha256"] and set(spec["sha256"]) == {"train.npz", "dev.npz"},
            "unrecognized MELD Train/Dev manifest")
    data = {}
    for split in SPLITS:
        name = split + ".npz"
        path = inside(directory / name, directory)
        require(path.is_file() and path.stat().st_size <= 128 << 20, f"missing or oversized {name}")
        binary = path.read_bytes()
        require(sha256(binary).hexdigest() == spec["sha256"][name], f"changed MELD projection: {name}")
        data[split] = _projected_utterances(binary, info, split)
    return data, dict(status="PROJECTION", manifest_sha256=sha256(raw).hexdigest(), **spec)


def _iemocap(rec, head):
    directory = inside(ROOT / PROJECTION, FORMAL_ROOT)
    for name, digest in PROJECTION_HASHES.items():
        require(sha256_file(inside(directory / name, directory)) == digest, f"changed Train/Dev projection {name}")
    identity = SimpleNamespace(manifest={"data_identity": rec["data"]})
    data, _ = load_projected_train_dev(directory, identity)
    turns = ordered_turns(data["train"])
    for seed in SEEDS:
        row = rec["streams"][str(seed)]
        runtime = PairedRuntime(PRODUCT, data, seed=seed, experiment={"seed": seed}, data_identity=rec["data"],
                                git_head=head, synthetic=False, tape=row["tape"])
        tape = runtime.audit_sampler(epochs=rec["iemocap"]["epochs"])
        require(tape == row["tape"], f"seed {seed} sampler changed")
        support = static_support(turns, tape["train"], formal=True)
        validate_chain(runtime.initialization, row["signatures"], support["batches"])
        del runtime
    return data


def _refresh(rec, paths, head):
    sources, generated = bound_inventory(False, paths)
    require(all(sources.get(path) == digest for path, digest in rec["sources"].items()),
            "historical R19 source bytes changed")
    rec.update(head=head, historical_source_paths=paths, sources=sources, generated_modules=generated,
               git_identity=candidate_source_binding(head, sources))


def prepare(tiny, root, archive, dataset="iemocap"):
    """Return a fresh process-bound receipt, available datasets and R19 RNG options."""
    require(type(tiny) is bool and dataset in ("iemocap", "meld"), "invalid dataset stage")
    if tiny:
        rec, data, opts, _, _ = evidence.inputs_for(True, root, False, seeds=(42,))
        rec.pop("binding_sha256")
        rec["supplement_inputs"] = dict(stage=dataset, meld={"status": "SYNTHETIC"},
                                        iemocap={"status": "SYNTHETIC"})
    else:
        require(json.loads((ROOT / CONFIG).read_bytes()) == PLAN, "historical sampling recipe changed")
        rec = _archive(inside(Path(archive), ROOT))
        head = git_head()
        parent = dict(head=rec["head"], binding=rec.pop("binding_sha256"), archive_sha256=ARCHIVE_SHA256)
        paths = sorted(rec["sources"])
        _refresh(rec, paths, head)
        env = rec["environment"]
        rec["environment"] = formal_environment(dict(
            environment=env, math_environment=env["process_diagnostics"]["math_environment"]))
        data = {"iemocap": _iemocap(rec, head)}
        status = {"status": "NOT_REQUESTED"}
        if dataset == "meld":
            data["meld"], status = _meld(inside(ROOT / MELD_PROJECTION, FORMAL_ROOT), rec["meld"])
        for ds, splits in data.items():
            require(population(ds, splits, rec) == rec[ds]["dev_keys"], f"{ds} Dev identity changed")
        rec["supplement_inputs"] = dict(parent=parent, stage=dataset, meld=status,
                                        iemocap=dict(status="PROJECTION", sha256=PROJECTION_HASHES))
        _refresh(rec, paths, head)
        opts = dict(synthetic=False, data=rec["data"], head=head, tape=rec["tape"], signatures=rec["signatures"])
    rec = json.loads(json.dumps(rec, allow_nan=False))
    rec["binding_sha256"] = mr.digest(rec)
    opts.update(binding=rec["binding_sha256"])
    return rec, data, opts
