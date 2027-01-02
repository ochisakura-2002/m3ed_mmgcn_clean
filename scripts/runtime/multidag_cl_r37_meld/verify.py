"""Bind the two historical archives and replay all required control endpoints before fusion."""
from hashlib import sha256
import json
from math import isclose
from zipfile import ZipFile

from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_r35 import assets, training
from scripts.runtime.multidag_cl_r36 import replay
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import analysis, protocol


def _receipt(paths, z, proof, digest, seeds, tiny):
    report = json.loads(z.read("report.json"))
    rec = {k: v for k, v in report.items() if k not in ("counts", "failures", "fusion_sha256", "exploratory")}
    binding = sha256(bundle.as_json(rec)).hexdigest()
    cfg, checks = rec["plan"], json.loads(z.read("preflight.json"))
    require(rec["synthetic"] is tiny and cfg["test"] == "HOLD" and checks["updates"] == 0
            and cfg["seeds"] == seeds and cfg["modes"] == list(analysis.r36.NEW_TEXT)
            and cfg == json.loads(z.read("plan.json")) and cfg["probability_weights_pct"] == analysis.r36.MIXES
            and json.loads(z.read("r35_replay.json")) == proof, "R36 identity or R35 linkage mismatch")
    require(len(seeds) == 2 if tiny else
            (rec["head"] == protocol.R36_HEAD and cfg == protocol.previous.recipe()
             and rec["assets"] == assets.HASHES and checks["token_digests"]["no_weight"] == proof["token_digests"]["focus"]
             and checks["token_digests"]["long192"] == [
                 "d3002fb8cf6f14fa01c1506fe071cf001f16d5c612c0c3e0bd91612adc6b4302",
                 "85bc9e508acbc7caba9ca8c91a858128f78b45ab94986c41484a8d24bbe6040b"]),
            "R36 inputs or token metadata changed")
    for name, expected in (("receipt.json", rec), ("preflight.json", checks)):
        path = inside(paths.manifest_root/name, paths.experiment_root)
        if path.exists():
            require(json.loads(path.read_bytes()) == expected, "R36 metadata changed: "+name)
    panel = replay._rows(z, "manifest.csv")
    jobs = {(m, str(s)) for m in cfg["modes"] for s in seeds}
    require(len(panel) == len(jobs) == cfg["fits"] and {(r["mode"], r["seed"]) for r in panel} == jobs,
            "R36 manifest incomplete")
    state_path = inside(paths.manifest_root/"state.json", paths.experiment_root)
    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        require(state["sha256"] == digest and state["phase"] == "ARCHIVED" and state["binding"] == binding
                and state["completed"] == {r["mode"]+"_"+r["seed"]: r["result_sha256"] for r in panel},
                "R36 ledger mismatch")
    audit = dict(sha256=digest, head=rec["head"], synthetic=tiny, binding=binding,
                 token_digests=checks.get("token_digests", {}), forwards=0, updates=0)
    return cfg, [r for r in panel if r["mode"] == "long192"], audit


def _long(paths, rows, audit, cfg, labels):
    results = {}
    for row in rows:
        mode, seed = row["mode"], int(row["seed"])
        key = f"{mode}_{seed}"
        path = inside(paths.runs_root/key/"result.json", paths.experiment_root)
        if not path.is_file():
            raise FileNotFoundError(f"R36 score file missing: {path}")
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == row["result_sha256"], "R36 score digest mismatch: "+key)
        item = json.loads(raw)
        identity = dict(binding=audit["binding"], mode=mode, seed=seed, synthetic=audit["synthetic"])
        # R36 used R35's validator. read() would touch a checkpoint, validate() does not.
        training.validate(item, identity, labels, cfg, True)
        require(row["checkpoint_sha256"] == item["best_sha256"] and int(row["train_params"]) == item["parameters"]
                and int(row["selected_epoch"]) == item["selected"], "R36 selection mismatch: "+key)
        results[mode, seed] = item
    return results


def _compare(z, name, modes, actual):
    rows = [r for r in replay._rows(z, name) if r["mode"] in modes]
    require(len(rows) == len(actual), "R36 row count changed: "+name)
    for index, (old, new) in enumerate(zip(rows, actual), 1):
        require(old.keys() == new.keys(), "R36 columns changed: "+name)
        for key, v in new.items():
            ok = isclose(float(old[key]), v, rel_tol=0, abs_tol=1e-12) if isinstance(v, float) else old[key] == str(v)
            require(ok, f"R36 replay mismatch: {name} row {index} field {key}")


def _compare_controls(z, results, endpoint, seeds, n):
    for stage, modes in (("fusion", analysis.BASES), ("text", ("long192",))):
        prefix = stage + ("_" if endpoint == "best" else "_last_")
        scores, cells = [], []
        for seed in seeds:
            for mode in modes:
                item = results[mode, seed]
                scores.append(analysis.per_seed(mode, seed, item, n))
                for i, row in enumerate(item[3]):
                    for j, count in enumerate(row):
                        cells.append(dict(analysis._meta(mode), seed=seed, true_id=i, pred_id=j, count=count))
        _compare(z, prefix+"per_seed.csv", modes, scores)
        _compare(z, prefix+"confusion.csv", modes, cells)


def load(paths36, paths35, data, *, tiny=False):
    labels, shared = data[3:]
    seeds = sorted(shared)
    records, old_proof = replay.load(paths35, data, tiny=tiny)
    target = inside(paths36.analysis_root/"r36_meld.zip", paths36.experiment_root)
    if not target.is_file():
        raise FileNotFoundError(f"Restore the original R36 archive at {target}")
    digest = sha256_file(target) if tiny else protocol.R36_SHA
    bundle.verify(target, digest)
    controls = {}
    with ZipFile(target) as z:
        cfg, rows, proof = _receipt(paths36, z, old_proof, digest, seeds, tiny)
        records.update(_long(paths36, rows, proof, cfg, labels))
        for endpoint in ("best", "last"):
            results = analysis.evaluate(records, shared, labels, endpoint, controls=True, tiny=tiny)
            _compare_controls(z, results, endpoint, seeds, len(labels))
            controls[endpoint] = results
    proof.update(matrices=sum(map(len, controls.values())), tables=8, score_files=len(rows))
    return records, controls, dict(r35=old_proof, r36=proof)
