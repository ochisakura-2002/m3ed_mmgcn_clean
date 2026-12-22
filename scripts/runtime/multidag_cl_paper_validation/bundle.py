"""One evidence-only ZIP for the complete validation batch."""
import csv
from hashlib import sha256
from io import StringIO
import json
import zipfile

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import require, inside
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from .analysis import analyze
from .engine import validate
from .spec import ARMS, DATASETS, MODES, PLAN

FILES = {"receipt.json", "runs.json", "diagnostics.json", "analysis.json", "summary.csv",
         "preflight.json", "alerts.json", "readme.txt"}


def references(archive, rec, ds):
    keys = [x[:4] for x in rec[ds]["dev_keys"]]
    refs = {}
    for name, expected in rec["parent_manifest"][ds]["best"].items():
        if ds == "iemocap":
            data = [[x["dialogue_id"], x["position"], x["speaker"], x["true_label"], x["logits"]]
                    for x in archive["dev_predictions"] if x["endpoint"] == "Best" and x["arm"] == name]
        else:
            data = archive["runs"]["meld"][name]["endpoints"]["selected"]["predictions"]
        require([x[:4] for x in data] == keys, f"R16 {ds}/{name} population mismatch")
        refs["R16_" + name] = [x[4] for x in data]
    return refs


def check_pairing(rec, ds, runs):
    require(set(runs) == set(MODES), "incomplete validation matrix")
    primary = runs["shared"]["history"]
    for mode in MODES:
        validate(runs[mode], rec, ds, mode)
        for row, ref in zip(runs[mode]["history"], primary):
            for x, y in zip(row["steps"], ref["steps"]):
                fields = ["batch", "targets"]
                if mode in ARMS:
                    fields.extend(["rng_in", "rng_out"])
                require(all(x[k] == y[k] for k in fields), f"unmatched {mode} batching or dropout")


def summarize(rec, runs, diag):
    result = {}
    for ds in DATASETS:
        check_pairing(rec, ds, runs[ds])
        models = {mode: x["best"] for mode, x in runs[ds].items()}
        probes = diag[ds]
        require(set(probes["interventions"]) ==
                {"alpha_zero", "alpha_one", "frozen_shared", *("zero_" + m for m in PLAN["zero_inputs"])},
                "missing inference intervention")
        models.update({k: v["scores"] for k, v in probes["interventions"].items()})
        archived = probes["r16_selected"]
        if not rec["synthetic"]:
            require(archived["R16_shared"] == models["frozen_shared"], "replayed logits changed")
            require(set(archived) == {"R16_"+k for k in rec["parent_manifest"][ds]["best"]},
                    "missing R16 control")
        models.update(archived)
        report = analyze(ds, rec[ds]["dev_keys"], models, tiny=rec["synthetic"])
        report["shared_retraining_identical"] = models["shared"] == models["frozen_shared"]
        report["stability"] = {}
        for mode, run in runs[ds].items():
            hist = run["history"]
            values = [r["dev"]["weighted_f1"] for r in hist]
            report["stability"][mode] = {
                "selected_epoch": run["selected"], "last": values[-1],
                "last_five": sum(values[-5:]) / min(5, len(values)), "peak_drop": max(values)-values[-1],
                "e8": values[7] if len(hist) >= 8 else None, "train_seconds": sum(r["seconds"] for r in hist),
                "peak_reserved_bytes": max(r["reserved_bytes"] for r in hist)}
        result[ds] = report
    return result


def summary_csv(result, rec):
    stream = StringIO()
    w = csv.writer(stream)
    w.writerow(["dataset", "mode", "origin", "epoch", "correct", "accuracy_pct", "weighted_f1_pct",
                "macro_f1_pct", "frozen_minus_arm_wf1_pp", "low95_pp", "high95_pp", "p_holm"])
    for ds, table in result.items():
        for name, stats in table["metrics"].items():
            origin, epoch = "fixed_weight_probe", rec["plan"]["frozen"][ds]
            if name in MODES:
                origin, epoch = "new_fit", table["stability"][name]["selected_epoch"]
            elif name.startswith("R16_"):
                origin, epoch = "historical", rec["parent_manifest"][ds]["best"][name[4:]]["epoch"]
            elif name == "frozen_shared":
                origin = "sealed_reference"
            comparison = table["comparisons"].get(name)
            diff = [] if not comparison else [
                comparison["weighted_f1"] * 100, *[x * 100 for x in comparison["weighted_f1_ci95"]],
                comparison.get("p_holm", "")]
            w.writerow([ds, name, origin, epoch if not rec["synthetic"] or origin == "new_fit" else "",
                        stats["correct"], *[stats[k]*100 for k in ("accuracy", "weighted_f1", "macro_f1")], *diff])
    return stream.getvalue().encode("utf-8-sig")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write(path, rec, runs, diag, checks, alerts):
    result = summarize(rec, runs, diag)
    content = {"receipt.json": encode(rec), "runs.json": encode(runs), "diagnostics.json": encode(diag),
               "analysis.json": encode(result), "summary.csv": summary_csv(result, rec),
               "preflight.json": encode(checks), "alerts.json": encode(alerts),
               "readme.txt": b"Train/Dev only; test held out. Seed 2026. No weights or raw features.\n"
               b"Dev order: receipt[dataset].dev_keys = [dialogue, position, speaker, label, transition, visual_present].\n"
               b"Scores are logits in this order. JSON rates are fractions. CSV uses percent and percentage points.\n"
               b"Frozen minus each arm. One dialogue is a cluster. Holm family: no_change and adjacent within dataset.\n"
               b"R16_shared and frozen_shared are the same checkpoint. R18 shared is a deterministic replay attempt.\n"}
    content["manifest.json"] = encode({k: sha256(v).hexdigest() for k, v in content.items()})
    temp = inside(path.with_suffix(".part"), path.parent)
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for k in sorted(content):
            item = zipfile.ZipInfo(k)
            z.writestr(item, content[k], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    sha = sha256_file(temp)
    verify(temp, sha)
    if path.exists():
        require(sha256_file(path) == sha, "refusing to replace different completed evidence")
        temp.unlink()
    else:
        temp.replace(path)
    return sha


def verify(path, expected):
    require(sha256_file(path) == expected, "return ZIP has changed")
    with zipfile.ZipFile(path) as z:
        require(set(z.namelist()) == FILES | {"manifest.json"} and len(z.namelist()) == len(FILES)+1,
                "unexpected return files")
        items = {name: z.read(name) for name in FILES}
        require(json.loads(z.read("manifest.json")) == {k: sha256(v).hexdigest() for k, v in items.items()},
                "invalid evidence manifest")
    rec = json.loads(items["receipt.json"])
    validate_hold(rec["hold"])
    require(rec["plan"] == PLAN and mr.digest({k: v for k, v in rec.items() if k != "binding_sha256"})
            == rec["binding_sha256"], "receipt binding changed")
    runs, diag = [json.loads(items[k+".json"]) for k in ("runs", "diagnostics")]
    result = summarize(rec, runs, diag)
    require(encode(result) == items["analysis.json"] and summary_csv(result, rec) == items["summary.csv"],
            "recomputed scores disagree with archive")
    return dict(archive=str(path), sha256=expected, datasets=list(DATASETS), completed=len(MODES)*2,
                synthetic=rec["synthetic"], test_policy="HOLD",
                updates=sum(rec[d]["steps"]*rec[d]["epochs"] for d in DATASETS)*len(MODES))
