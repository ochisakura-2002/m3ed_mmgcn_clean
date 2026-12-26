"""Only aggregate Dev results, provenance, mask positions and plotting source leave the host."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import graph, paired, plots, probes, training

METRICS = ("weighted_f1", "accuracy", "macro_f1", "uar")


def as_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["no_eligible_results"])
        w.writeheader()
        for row in rows:
            w.writerow({k: as_json(v).decode() if isinstance(v, (list, dict)) else v for k, v in row.items()})


def _rates(samples):
    out = {}
    for field in METRICS:
        values = [100 * row[field] for row in samples]
        out[field + "_mean"] = mean(values)
        out[field + "_sd"] = stdev(values) if len(values) > 1 else None
    return out


def contrasts(rows, refs, ds, seeds):
    block = {(r["mode"], r["seed"]): r for r in rows}
    require(len(rows) == len(block) == len(seeds) * len(graph.MODES), "training panel incomplete")
    summaries, pairs, aggregate = [], [], []
    for mode in graph.MODES:
        samples = [block[mode, s] for s in seeds]
        summaries.append(dict(dataset=ds, mode=mode, seeds=len(samples), unit="percent", **_rates(samples)))
    if refs:
        for left, right in (("joint_same", "joint_adjacent"), ("shared", "last_hop"),
                            ("shared", "mmgcn_prefix")):
            diffs = []
            for seed in seeds:
                before = block.get((left, seed))
                after = block[right, seed]
                if before is None:
                    ref = refs[ds, left, seed]
                    before = dict(ref["dev"], uar=mean(ref["dev"]["recall"]),
                                  weight_sha256=ref["weight_sha256"], epoch=ref["epoch"], version=ref["version"])
                delta = {k: before[k] - after[k] for k in METRICS}
                diffs.append(delta)
                pairs.append(dict(dataset=ds, split="dev", seed=seed, left=left, right=right,
                                  left_version=before["version"], right_version=after["version"],
                                  left_sha256=before["weight_sha256"], right_sha256=after["weight_sha256"],
                                  left_epoch=before["epoch"], right_epoch=after["epoch"],
                                  **{k + "_pp": 100 * v for k, v in delta.items()}))
            aggregate.append(dict(dataset=ds, left=left, right=right, seeds=len(diffs),
                                  unit="percentage_points", **_rates(diffs)))
    return summaries, pairs, aggregate


def verify(path, digest):
    require(sha256_file(path) == digest, "outer ZIP checksum mismatch")
    with ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        require(len(z.namelist()) == len(meta) + 1 and set(z.namelist()) == set(meta) | {"manifest.json"},
                "member set changed")
        for name, sha in meta.items():
            require(name == Path(name).name and name.endswith((".csv", ".json", ".svg", ".py", ".txt"))
                    and sha256(z.read(name)).hexdigest() == sha, "unexpected or corrupted return file")
        receipt = json.loads(z.read("report.json"))
        validate_hold(receipt["hold"])
    return dict(archive=str(path), sha256=digest, files=len(meta)+1, **receipt["counts"])


def seal(path, files):
    """A fixed ordered allowlist. Never walk training folders or include checkpoints."""
    manifest = {k: sha256(v).hexdigest() for k, v in files.items()}
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with ZipFile(part, "w") as z:
            for name, raw in sorted(dict(files, **{"manifest.json": as_json(manifest)}).items()):
                z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
        digest = sha256_file(part)
        result = verify(part, digest)
        if path.exists():
            require(sha256_file(path) == digest, "refusing to overwrite a different return")
        else:
            part.replace(path)
        sidecar = inside(path.with_suffix(".sha256"), path.parent)
        text = digest + "  " + path.name + "\n"
        if sidecar.exists():
            require(sidecar.read_text(encoding="ascii") == text, "checksum already exists but differs")
        else:
            with sidecar.open("x", encoding="ascii", newline="") as stream:
                stream.write(text)
        return dict(result, archive=str(path))
    finally:
        part.unlink(missing_ok=True)


def collect(target, paths, rec, ds, checks, state, refs):
    seeds = rec["seed_list"]
    root = paths.runs_root
    rows, missing, proof, timing, validated = [], [], [], [], []
    # Align predictions to the pseudonymous order used for the CSL intersections.
    # This directory is deliberately outside the ZIP allowlist.
    private = inside(root / "private", root)
    private.mkdir(exist_ok=True)
    turns = paired.classify(rec[ds]["dev_keys"])
    _table(inside(private / "dev_order.csv", private), turns)
    predictions = []
    for name, digest in state["replay"].items():
        fp = inside(root / "replay" / name / "audit.json", root)
        require(sha256_file(fp) == digest, "replay changed: " + name)
        result = json.loads(fp.read_bytes())
        if result.get("reason"):
            missing.append(dict(job=name, reason=result["reason"]))
            continue
        meta = result["meta"]
        require(meta["dataset"] == ds and f"{meta['mode']}/s{meta['seed']}" == name, "replay identity mismatch")
        validated.append(dict(meta, frozen_r16=result["frozen_r16"], zero_check=result["zero_check"]))
        require(len(result["prediction"]) == len(turns), "missing Dev predictions")
        predictions.append(dict(meta, pred=result["prediction"]))
        rows.extend(result["rows"])
        proof.extend(result["proof"])
        timing.extend(result["timing"])
    out = inside(target.parent / "aggregate", target.parent)
    out.mkdir(parents=True, exist_ok=True)
    graphs = ("p1_runs.csv", "p1_seed_means.csv", "p1_summary.csv", "p1_missing.csv",
              "p1_curves.svg", "p1_heatmap.svg")
    for name in graphs:
        inside(out / name, out)
    plots.write_reports(rows, out)
    train, epochs = [], []
    truth = [r[3] for r in rec[ds]["dev_keys"]]
    for mode in graph.MODES:
        for seed in seeds:
            name = f"{mode}/s{seed}"
            folder = inside(root / "train" / name, root)
            require(sha256_file(inside(folder / "result.json", folder)) == state["train"][name],
                    "fit changed: " + name)
            fit = training.read_result(folder, rec, ds, mode, seed)
            chosen = fit["history"][fit["selected"] - 1]
            scores = probes.summary(truth, chosen["predicted"], 7 if ds == "meld" else 6)
            require(scores["confusion"] == chosen["dev"]["confusion"], "invalid confusion")
            info = dict(dataset=ds, split="dev", mode=mode, seed=seed, version=rec["head"],
                        epoch=fit["selected"], weight_sha256=fit["best_sha256"],
                        intervention="full", mask_id="native", added_fraction=0,
                        native_rule="T, nonzero A/V" if ds == "meld" else "all valid TAV")
            predictions.append(dict(info, pred=chosen["predicted"]))
            train.append(dict(info, **scores, seconds=sum(h["seconds"] for h in fit["history"]),
                              warnings=fit["warnings"], parameters=rec[ds]["sizes"][mode]))
            for h in fit["history"]:
                epochs.append(dict(dataset=ds, mode=mode, seed=seed, epoch=h["epoch"],
                                   is_selected=h["epoch"] == fit["selected"], dev_loss=h["dev"]["loss"],
                                   dev_wf1=h["dev"]["weighted_f1"], correct=h["dev"]["correct"],
                                   steps=len(h["steps"]), seconds=h["seconds"], lr=h["lr"]))
    details = [dict(dataset=ds, mode=x["mode"], seed=x["seed"], epoch=x["epoch"],
                    weight_sha256=x["weight_sha256"], policy=x.get("policy", "full"),
                    channels=x.get("channels", ""), pct=x.get("pct", 0), repeat=x.get("repeat", 0),
                    prediction_in_dev_order=x["pred"]) for x in predictions + rows if x.get("policy") != "full"]
    _table(inside(private / "aligned_predictions.csv", private), details)
    summary, pairs, aggregate = contrasts(train, refs, ds, seeds)
    tables = dict(p1_verified=validated, replay_failures=missing, p2_proof=proof, p2_timing=timing,
                  p3_runs=train, p3_epochs=epochs, p3_summary=summary, p3_pairs=pairs, p3_contrasts=aggregate)
    files = {name: (out / name).read_bytes() for name in graphs}
    for name, table in tables.items():
        fp = inside(out / (name+".csv"), out)
        _table(fp, table)
        files[fp.name] = fp.read_bytes()
    counts = dict(dataset=ds, synthetic=rec["synthetic"], replayed=len(validated),
                  skipped=len(missing), probes=len(rows), fits=len(train),
                  updates=sum(r["steps"] for r in epochs))
    require(counts["updates"] == rec["supplement"]["new_updates"], "update budget mismatch")
    report = dict(schema="r29_dev_v1", hold=rec["hold"], head=rec["head"], binding=rec["binding_sha256"],
                  stage=ds, seed_list=seeds, counts=counts, active_plan=rec["supplement"], exploratory=True,
                  frozen_health=checks["audit"]["frozen"], inputs=rec["supplement_inputs"],
                  scoring="Dev only. Rates are fractions. Summary units indicated in CSV. No new Holm tests.",
                  privacy="Per-turn rows and checkpoints retained on host only. No raw inputs returned.")
    files["report.json"] = as_json(report)
    files["plan.json"] = as_json(rec["r29_plan"])
    files["plots.py"] = Path(plots.__file__).read_bytes()
    files["probes.py"] = Path(probes.__file__).read_bytes()
    files["readme.txt"] = (
        "R29 exploratory, single dataset per ZIP. The other corpus is pending a separate batch.\n"
        "See replay_failures.csv before interpreting missing cells. No refitting after intervention.\n"
        "Masks are strings in original Dev order. A=1, V=2, T=4. Raw zero differs from visibility off.\n"
        "Positive drop_pp = full minus masked. Sample SD uses five training seeds, not mask repetitions.\n"
        "Redraw from this release's repository with python -m scripts.runtime.multidag_cl_supplement.plots <folder>\n"
        "Timing excludes input extraction and transfer. All per-turn details stay on host.\n"
    ).encode()
    return seal(target, files)
