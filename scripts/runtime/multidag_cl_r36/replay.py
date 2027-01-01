"""Read R35's signed-off MELD Dev return and re-score both endpoints without a model."""
import csv
from hashlib import sha256
import io
import json
from math import isclose
from zipfile import ZipFile

import torch

from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_r35 import analysis, assets, training
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file

R35_SHA = "bd7e7193a386cf899f21ff58bba6d45e51037dc7af71ad41be096c668bba5c76"
R35_HEAD = "392c55e1516d1dab88111227b2ab1b2b9bf808fb"


def _rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf8"))))


def _compare(archive, name, actual):
    """Require exact identities/counts and allow only floating point roundoff in rates."""
    expected = _rows(archive, name)
    require(len(actual) == len(expected), "R35 row count changed: " + name)
    for n, (old, new) in enumerate(zip(expected, actual), 1):
        require(old.keys() == new.keys(), "R35 columns changed: " + name)
        for key, value in new.items():
            if isinstance(value, float):
                ok = isclose(float(old[key]), value, rel_tol=0, abs_tol=1e-12)
            else:
                ok = old[key] == str(value)
            require(ok, f"R35 replay mismatch: {name} row {n} field {key}")


def _receipt(paths, archive, digest, tiny):
    # The R35 packer embeds the original receipt in report.json with four extra fields.
    report = json.loads(archive.read("report.json"))
    receipt = {k: v for k, v in report.items() if k not in ("counts", "failures", "primary", "exploratory")}
    checks = json.loads(archive.read("preflight.json"))
    binding = sha256(bundle.as_json(receipt)).hexdigest()
    cfg = receipt["plan"]
    require(receipt["synthetic"] is tiny and cfg["test"] == "HOLD" and checks["updates"] == 0
            and cfg["modes"] == list(analysis.TEXT) and cfg == json.loads(archive.read("plan.json")),
            "R35 protocol mismatch")
    require(len(cfg["seeds"]) == 2 if tiny else
            (receipt["head"] == R35_HEAD and receipt["assets"] == assets.HASHES
             and cfg["seeds"] == list(assets.SEEDS) and cfg["fits"] == 15
             and set(checks["token_digests"]) == set(analysis.TEXT)), "R35 identity mismatch")
    # Local copies need not survive archival. If present, they must agree with the pinned return.
    for name, expected in (("receipt.json", receipt), ("preflight.json", checks)):
        path = inside(paths.manifest_root / name, paths.experiment_root)
        if path.exists():
            require(json.loads(path.read_bytes()) == expected, "R35 metadata mismatch: " + name)
    state_path = inside(paths.manifest_root / "state.json", paths.experiment_root)
    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        require(state["phase"] == "ARCHIVED" and state["binding"] == binding and state["sha256"] == digest
                and state["completed"] == {r["mode"] + "_" + r["seed"]: r["result_sha256"]
                                           for r in _rows(archive, "manifest.csv")}, "R35 ledger mismatch")
    return receipt, checks, binding


def _results(paths, archive, cfg, binding, labels, tiny):
    panel = _rows(archive, "manifest.csv")
    runs = {(r["mode"], int(r["seed"])): r for r in panel}
    jobs = [(m, s) for m in analysis.TEXT for s in cfg["seeds"]]
    require(len(panel) == len(jobs) == cfg["fits"] and set(runs) == set(jobs), "R35 manifest incomplete")
    records, history = {}, []
    for mode, seed in jobs:
        key = f"{mode}_{seed}"
        run = runs[mode, seed]
        path = inside(paths.runs_root / key / "result.json", paths.experiment_root)
        if not path.is_file():
            raise FileNotFoundError(f"R35 score file missing: {path}")
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == run["result_sha256"], f"R35 score digest mismatch: {key}")
        item = json.loads(raw)
        identity = dict(mode=mode, seed=seed, binding=binding, synthetic=tiny)
        # validate recomputes metrics and the exact Dev selection rule. read() would touch best.pt.
        training.validate(item, identity, labels, cfg, True)
        require(run["checkpoint_sha256"] == item["best_sha256"] and int(run["train_params"]) == item["parameters"]
                and int(run["selected_epoch"]) == item["selected"], f"R35 manifest mismatch: {key}")
        records[mode, seed] = item
        for row in item["history"]:
            history.append(dict(dataset="meld", split="Dev", mode=mode, seed=seed, source="enhanced_roberta",
                                **row, selected=int(row["epoch"] == item["selected"])))
    _compare(archive, "epochs.csv", history)
    return records


@torch.no_grad()
def load(paths, data, *, tiny=False):
    """Return private records for in-process use and a separate aggregate-only replay receipt."""
    _, _, _, labels, shared = data
    target = inside(paths.analysis_root / "r35_meld.zip", paths.experiment_root)
    if not target.is_file():
        raise FileNotFoundError(f"Restore the original R35 archive at {target}")
    digest = sha256_file(target) if tiny else R35_SHA
    bundle.verify(target, digest)
    with ZipFile(target) as archive:
        receipt, checks, binding = _receipt(paths, archive, digest, tiny)
        cfg = receipt["plan"]
        records = _results(paths, archive, cfg, binding, labels, tiny)
        count = matrices = 0
        for key, prefix in (("best", ""), ("last", "last_")):
            chosen = {job: torch.tensor(r[key], dtype=torch.float64) for job, r in records.items()}
            tables = analysis.tables(chosen, shared, labels, tiny=tiny)
            for name, rows in tables.items():
                _compare(archive, prefix + name, rows)
                count += 1
            matrices += len(tables["per_seed.csv"])
    require(count == 14 and matrices == 2 * 9 * len(cfg["seeds"]), "R35 replay coverage changed")
    proof = dict(sha256=digest, head=receipt.get("head"), binding=binding, synthetic=tiny,
                 token_digests=checks.get("token_digests", {}), fits=len(records),
                 matrices=matrices, tables=count, forwards=0, updates=0)
    return records, proof
