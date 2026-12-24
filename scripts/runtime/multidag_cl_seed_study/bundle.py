"""R19 development evidence. A seed is a paired replicate, never another set of examples."""
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import NamedTemporaryFile
import zipfile

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_paper_validation.spec import PLAN as R18
from scripts.runtime.multidag_cl_paper_validation.training import metrics
from scripts.runtime.multidag_cl_r3_screen.evidence import require, inside
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from .spec import BASE_MODES, DATASETS, MODES, PLAN, SEEDS


PAIRS = [("shared", m) for m in MODES if m != "shared"] + [
    ("multidag_aux", "multidag_matched"), ("gru_aux", "uni_gru"),
    ("no_prototype", "multidag_aux"), ("no_prototype", "gru_aux"),
    ("hard_ce", "multidag_matched"), ("hard_ce", "uni_gru"),
]
RATES = ("weighted_f1", "accuracy", "macro_f1")
README = """Train and Dev only. Test HOLD. No weights or input features.
runs/<seed>.json holds both datasets, all methods, epochs and endpoint logits.
Dev order in receipt[dataset].dev_keys: dialogue, position, speaker, label, transition, visual_present.
Run rates are fractions. Analysis and CSV rates use percent, gaps use percentage points.
Each dataset is separate. Rows in per_seed.csv have equal weight within method.
seed2026.csv is a view of those rows, included exactly once in the aggregate.
Formal seed 2026 base modes reuse R18. All synthetic runs are new.
summary.csv reports arithmetic means and sample SD across seeds. SD is empty for n=1.
Paired comparisons subtract right from left on the same seed before aggregation.
Win/tie/loss counts use selected Dev weighted F1. No pooling, ensembling or seed selection.
Last five uses available epochs for short synthetic runs. E8 is blank if unavailable.
Drop is selected weighted F1 minus the indicated endpoint. Latency excludes input loading.
manifest.json lists SHA-256 of each other member. Verify the full ZIP with the external digest.
"""


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _receipt(rec):
    validate_hold(rec["hold"])
    require(rec["plan"] == PLAN and rec["binding_sha256"] == mr.digest(
        {k: v for k, v in rec.items() if k != "binding_sha256"}), "invalid receipt binding")
    seeds = rec["seed_list"]
    require(type(rec["synthetic"]) is bool and rec["modes"] == list(MODES)
            and len(set(MODES)) == 21 and len(DATASETS) == 2, "invalid study plan")
    require(isinstance(seeds, list) and seeds and all(type(s) is int for s in seeds)
            and len(seeds) == len(set(seeds)) and set(seeds) <= set(SEEDS)
            and (rec["synthetic"] or seeds == list(SEEDS)), "invalid seed coverage")
    for ds in DATASETS:
        info = rec[ds]
        if not rec["synthetic"]:
            require(set(rec["reused"][ds]) == set(BASE_MODES), "incomplete R18 digests")
            require(info["epochs"] == R18[ds]["epochs"] and
                    info["epochs"] * info["steps"] == R18[ds]["updates"], "invalid formal budget")
        keys = info["dev_keys"]
        require(len(keys) == info["counts"]["dev"][1] and
                len({r[0] for r in keys}) == info["counts"]["dev"][0], "invalid Dev coverage")
        for mode in MODES:
            require(len({info["initial"][str(s)][mode] for s in seeds}) == len(seeds),
                    "repeated initialization across seeds")
    return seeds


def _check_dev(row, targets, classes):
    pred, dev = row["predicted"], row["dev"]
    require(len(pred) == len(targets) == dev["n"], "missing Dev predictions")
    cm = [[0]*classes for _ in range(classes)]
    for y, p in zip(targets, pred):
        require(type(p) is int and 0 <= p < classes and 0 <= y < classes, "invalid label")
        cm[y][p] += 1
    tp = [x[i] for i, x in enumerate(cm)]
    actual = list(map(sum, cm))
    predicted = list(map(sum, zip(*cm)))
    f1 = [2*t/max(1, a+b) for t, a, b in zip(tp, actual, predicted)]
    require(cm == dev["confusion"] and sum(tp) == dev["correct"] and dev["loss"] >= 0
            and math.isclose(dev["accuracy"], sum(tp)/len(pred))
            and math.isclose(dev["macro_f1"], mean(f1))
            and math.isclose(dev["weighted_f1"], sum(a*f for a, f in zip(actual, f1))/len(pred)),
            "Dev metrics disagree with epoch predictions")


def _run(rec, seed, ds, mode, run, reference):
    info = rec[ds]
    ident, hist = run["identity"], run["history"]
    reused = not rec["synthetic"] and seed == 2026 and mode in BASE_MODES
    if reused:
        require(rec["reused"][ds][mode] == mr.digest(run), "R18 record changed")
    require(ident == dict(dataset=ds, mode=mode, seed=seed, initial=info["initial"][str(seed)][mode],
                          binding=ident["binding"] if reused else rec["binding_sha256"]),
            "run identity mismatch")
    require(set(run) == {"identity", "history", "selected", "best", "last", "profile",
                         "warnings", "best_sha256"}, "unexpected run contents")
    require(len(hist) == len(reference) == info["epochs"] and
            run["selected"] == max(hist, key=mr.selection)["epoch"], "invalid trajectory or selection")
    targets, classes = [r[3] for r in info["dev_keys"]], R18[ds]["classes"]
    fields = ["batch", "targets"]
    if mode in rec["paired"]:
        fields.extend(["rng_in", "rng_out"])
    for e, (row, ref) in enumerate(zip(hist, reference), 1):
        require(row["epoch"] == e and row["lr"] == R18["lr" if e <= 8 else "lr_after_epoch8"]
                and len(row["steps"]) == len(ref["steps"]) == info["steps"]
                and sum(x["targets"] for x in row["steps"]) == info["counts"]["train"][1] == row["fit"]["n"]
                and row["seconds"] >= 0 and row["reserved_bytes"] >= 0, "invalid epoch accounting")
        for left, right in zip(row["steps"], ref["steps"]):
            require(all(left[k] == right[k] for k in fields), "unpaired training batches or randomness")
        _check_dev(row, targets, classes)
    for endpoint, epoch in (("best", run["selected"]), ("last", len(hist))):
        row = hist[epoch-1]
        scores = run[endpoint]
        checked = metrics(targets, scores, classes)
        # Different CPU reductions can change only the final bits of a floating-point loss.
        require(all(math.isclose(v, row["dev"][k], rel_tol=1e-12, abs_tol=1e-14)
                    if isinstance(v, float) else v == row["dev"][k] for k, v in checked.items())
                and [x.index(max(x)) for x in scores] == row["predicted"], "endpoint mismatch")
    p = run["profile"]
    times = p["batch_ms"]
    require(times and min(times) >= 0 and p["repeats"] > 0 and len(times) % p["repeats"] == 0
            and math.isclose(p["median_batch_ms"], median(times))
            and math.isclose(p["ms_per_utterance"], sum(times)/p["repeats"]/len(targets)), "invalid timing")
    values = [100*r["dev"]["weighted_f1"] for r in hist]
    selected = hist[run["selected"]-1]["dev"]
    last5 = mean(values[-5:])
    return dict(seed=seed, dataset=ds, mode=mode, origin="R18" if reused else "new",
                selected_epoch=run["selected"], correct=selected["correct"],
                **{k+"_pct": 100*selected[k] for k in RATES},
                e8_pct=values[7] if len(hist) >= 8 else None, last_five_pct=last5, last_pct=values[-1],
                drop_to_last_five_pp=max(values)-last5, drop_to_last_pp=max(values)-values[-1],
                train_seconds=math.fsum(x["seconds"] for x in hist),
                peak_reserved_bytes=max(x["reserved_bytes"] for x in hist),
                train_parameters=info["sizes"][mode], deployed_parameters=p["parameters"],
                median_batch_ms=p["median_batch_ms"], ms_per_utterance=p["ms_per_utterance"])


def _stats(rows, fields):
    result = {"n_seeds": len(rows)}
    for field in fields:
        values = [r[field] for r in rows]
        available = None not in values
        result[field+"_mean"] = mean(values) if available else None
        result[field+"_sd"] = stdev(values) if available and len(values) > 1 else None
    return result


def _analyze(rec, load):
    records, gaps = [], []
    for seed in rec["seed_list"]:
        # Keep only summaries once the current seed's logits and step records have been checked.
        data = load(seed)
        require(set(data) == set(DATASETS), "incomplete dataset coverage")
        for ds in DATASETS:
            require(set(data[ds]) == set(MODES), "incomplete mode coverage")
            rows = {m: _run(rec, seed, ds, m, data[ds][m], data[ds]["shared"]["history"]) for m in MODES}
            records.extend(rows.values())
            for left, right in PAIRS:
                pair = dict(dataset=ds, seed=seed, left=left, right=right)
                for k in ("weighted_f1_pct", "accuracy_pct", "macro_f1_pct", "e8_pct", "last_five_pct",
                          "last_pct", "drop_to_last_five_pp", "drop_to_last_pp"):
                    x, y = rows[left][k], rows[right][k]
                    pair[k.replace("_pct", "_pp")] = None if x is None else x-y
                gaps.append(pair)
        del data
    summary, paired = [], []
    for ds in DATASETS:
        for mode in MODES:
            part = [r for r in records if r["dataset"] == ds and r["mode"] == mode]
            fields = [k for k in part[0] if k not in ("seed", "dataset", "mode", "origin")]
            summary.append(dict(dataset=ds, mode=mode, **_stats(part, fields)))
        for left, right in PAIRS:
            part = [r for r in gaps if (r["dataset"], r["left"], r["right"]) == (ds, left, right)]
            diffs = [r["weighted_f1_pp"] for r in part]
            paired.append(dict(dataset=ds, left=left, right=right, wins=sum(v > 0 for v in diffs),
                               ties=diffs.count(0), losses=sum(v < 0 for v in diffs),
                               **_stats(part, [k for k in part[0] if k.endswith("_pp")])))
    return dict(per_seed=records, paired_per_seed=gaps, summary=summary, paired=paired)


def _csv(rows, seed=None):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(r for r in rows if seed is None or r["seed"] == seed)
    return out.getvalue().encode("utf-8-sig")


def _tables(analysis):
    return {"analysis.json": encode(analysis), "readme.txt": README.encode(),
            "seed2026.csv": _csv(analysis["per_seed"], 2026),
            **{name+".csv": _csv(rows) for name, rows in analysis.items()}}


def _name(seed):
    return f"runs/{seed}.json"


def write(path, rec, runs, checks, alerts):
    seeds = _receipt(rec)
    require(set(runs) == {str(s) for s in seeds}, "incomplete seed records")
    tables = _tables(_analyze(rec, lambda s: runs[str(s)]))
    path = Path(path).absolute()
    inside(path, path.parent)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with zipfile.ZipFile(temp, "w") as archive:
            manifest = {}

            def put(name, raw):
                manifest[name] = sha256(raw).hexdigest()
                archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

            for seed in seeds:
                put(_name(seed), encode(runs[str(seed)]))
            for name, item in (("receipt", rec), ("checks", checks), ("alerts", alerts)):
                put(name+".json", encode(item))
            for name, raw in sorted(tables.items()):
                put(name, raw)
            put("manifest.json", encode(manifest))
        digest = sha256_file(temp)
        verify(temp, digest)
        if path.exists():
            require(sha256_file(path) == digest, "refusing to overwrite different evidence")
        else:
            temp.replace(path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def verify(path, sha):
    require(sha256_file(path) == sha, "ZIP digest mismatch")
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))

        def read(name):
            raw = archive.read(name)
            require(sha256(raw).hexdigest() == manifest[name], "manifest mismatch: "+name)
            return raw

        rec = json.loads(read("receipt.json"))
        seeds = _receipt(rec)
        for name in ("alerts.json", "checks.json"):
            json.loads(read(name))
        tables = _tables(_analyze(rec, lambda s: json.loads(read(_name(s)))))
        expected = {"receipt.json", "checks.json", "alerts.json", *tables, *map(_name, seeds)}
        names = archive.namelist()
        require(set(manifest) == expected and set(names) == expected | {"manifest.json"}
                and len(names) == len(expected)+1, "unexpected or duplicate ZIP entries")
        for name, raw in tables.items():
            require(raw == read(name), "recomputed summary mismatch: "+name)
    n = len(MODES)*len(seeds)
    reused = 0 if rec["synthetic"] else len(BASE_MODES)
    steps = sum(rec[d]["steps"]*rec[d]["epochs"] for d in DATASETS)
    return dict(archive=str(path), sha256=sha, datasets=list(DATASETS), seeds=seeds,
                completed=n*len(DATASETS), new_runs=(n-reused)*len(DATASETS), reused=reused*len(DATASETS),
                updates=n*steps, new_updates=(n-reused)*steps, synthetic=rec["synthetic"], test_policy="HOLD")
