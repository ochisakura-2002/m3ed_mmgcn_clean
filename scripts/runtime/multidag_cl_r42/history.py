"""R42 MELD S (no_prototype). Reuse the R19 Dev records without any live weights."""
from hashlib import sha256
from io import BytesIO
import json
from statistics import mean
from zipfile import ZipFile

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_paper_validation import training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_seed_study import bundle, models
from scripts.runtime.multidag_cl_seed_study.spec import PLAN, SEEDS
from scripts.runtime.multidag_cl_supplement import inputs, replay

MODE = "no_prototype"
R19_HEAD = "081c9d540efb2b2c0fa301ebd8bd0e3862c2e6c6"
PROJECTION = "984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159"
# R42 table 05: epoch, correct, W-F1, accuracy, macro F1, last-five and final W-F1.
# R37: UAR, checkpoint SHA-256 and full original result SHA-256. Rates in percent.
REFS = {
    42: (19, 649, 56.003934999467496, 58.52119026149684, 36.64415453004601,
         55.52977318838412, 55.59364876433721, 37.003699881238525,
         "34279a0cac3fd4d392248df72dca9794d4478fbae536f3f844876e59b4e6b286",
         "1768c5b31fc30081c23ab766d2358659c93fa1fafa9e11c62d70a2686487861a"),
    100: (16, 644, 55.17195879312234, 58.07033363390442, 35.76037821246765,
          54.636675130377576, 54.598948986015905, 36.17317836561216,
          "c8012b64e1ffe872202d04e106e15ac7e8097c384d51d5f6badfa590613fdbea",
          "118ed9d8fc2872b2f7d744bff32421ba8ace4a348d75994cf2f2516151acaa24"),
    2024: (18, 643, 55.62738884924858, 57.980162308385935, 36.18765881092108,
           54.96111019836556, 55.0083366669928, 36.75158071309703,
           "16d0937a74a70d537e0840399c22d3b9c1cd8d5a85dbd31ddb9c024097aac0ad",
           "99a262e8130d69a8b1cbb38304f6904041b21abeb2084f16aa890bafca63ceaf"),
    2026: (17, 639, 55.053096242931886, 57.619477006311996, 35.89863060706938,
           54.70758057201588, 54.98607879848014, 36.30661621882243,
           "3c6bef071f893e8da64e0773fbd9e0ceb2be3d76e4a4fd60e9a59049dbb4f5a9",
           "b4e5be7f8ad9fcced71f8e9330b0cac43d1b89fa6cc6e9bf33c34b8946b6a28c"),
    3407: (20, 638, 55.36405783822927, 57.529305680793506, 36.003327116617314,
           55.03142915805421, 55.36405783822927, 36.819835891236494,
           "d28c05c28623e8fbfbfc16c7b4f9ebe37a7724609c484f1a193c5525e0fb86ef",
           "f9d846e408e9080f3a24d43b5a45042e3533098a14b37a3905c7611d4eb50910"),
}


def _one(record, seed, runs):
    """R19 validation checks every epoch's predictions, sampler/RNG pairing and both endpoints."""
    item = runs[MODE]
    summary = bundle._run(record, seed, "meld", MODE, item, runs["shared"]["history"])
    ref = REFS[seed]
    dev = item["history"][item["selected"]-1]["dev"]
    fields = ("weighted_f1_pct", "accuracy_pct", "macro_f1_pct", "last_five_pct", "last_pct")
    rates = [summary[k] for k in fields] + [100 * mean(dev["recall"])]
    require((item["selected"], dev["correct"]) == ref[:2]
            and all(abs(x-y) < 1e-9 for x, y in zip(rates, ref[2:8])), "MELD S differs from R42 table 05 or R37")
    require(item["best_sha256"] == ref[8] and mr.digest(item) == ref[9], "MELD S R37 identity mismatch")
    reused = seed == PLAN["reuse"]["seed"]
    version = PLAN["reuse"]["commit"] if reused else record["head"]
    config = dict(version=version, binding=item["identity"]["binding"], dataset="meld", mode=MODE, seed=seed)
    # Keep step and RNG records intact for paired controls. The checkpoint status is historical.
    return dict(item, train_params=summary["train_parameters"], deployed_params=summary["deployed_parameters"],
                origin="R18" if reused else "R19", version=version, config_sha256=mr.digest(config),
                result_sha256=ref[9], predictions_status="verified_result", checkpoint_status="archived_R37_ok")


def _read(rec, path):
    require(path.is_file() and 0 < path.stat().st_size <= 64 << 20, "missing or oversized R19 archive")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == inputs.ARCHIVE_SHA256, "R19 archive SHA-256 mismatch")
    with ZipFile(BytesIO(raw)) as z:
        record = json.loads(z.read("receipt.json"))
        require(not record["synthetic"] and record["head"] == R19_HEAD
                and bundle._receipt(record) == list(SEEDS), "wrong R19 receipt")
        spec = rec["supplement_inputs"]
        parent = dict(head=R19_HEAD, binding=record["binding_sha256"], archive_sha256=inputs.ARCHIVE_SHA256)
        original, current = record["meld"], rec["meld"]
        fields = ("dev_keys", "counts", "population", "labels", "zero_rows", "sha256", "epochs", "batch_size", "steps")
        require(spec["parent"] == parent and spec["meld"]["source_sha256"] == original["sha256"]
                and all(original[k] == current[k] for k in fields)
                and original["sizes"][MODE] == current["sizes"][MODE]
                and all(original["initial"][str(s)][MODE] == current["initial"][str(s)][MODE] for s in SEEDS),
                "MELD S inputs, initialization or budget changed")
        return {("meld", MODE, s): _one(record, s, json.loads(z.read(f"runs/{s}.json"))["meld"]) for s in SEEDS}


def _synthetic(rec, splits, device, seed):
    """Two identical endpoints on tiny fixtures. No optimizer or historical archive."""
    model = models.build(MODE, True, seed).eval()
    deploy = model.deployment().to(device).eval()
    dev, scores = validation.evaluate(deploy, "meld", splits, rec, device)
    fit, _ = validation.evaluate(deploy, "meld", splits, rec, device, split="train")
    rows = [dict(epoch=e, dev=dev, fit=fit, lr=PLAN["lr" if e <= 8 else "lr_after_epoch8"],
                 updates=0, steps=[], predicted=[x.index(max(x)) for x in scores])
            for e in range(1, rec["meld"]["epochs"]+1)]
    return dict(history=rows, selected=max(rows, key=mr.selection)["epoch"], best=scores, last=scores,
                best_sha256=mr.initial_hash(model), train_params=sum(p.numel() for p in model.parameters()),
                deployed_params=sum(p.numel() for p in deploy.parameters()), predictions_status="synthetic",
                checkpoint_status="synthetic", origin="synthetic", version="synthetic",
                config_sha256=mr.digest(["meld", MODE, seed]), result_sha256=mr.digest(scores))


def load(rec, data, device):
    """Return MELD-only S histories. The independent IEMOCAP split may differ from R19."""
    validate_hold(rec["hold"])
    require(set(data) == {"iemocap", "meld"} and all(set(v) == {"train", "dev"} for v in data.values()),
            "R42 historical comparison requires Train/Dev only")
    seeds, tiny = rec["seed_list"], rec["synthetic"]
    spec = rec["supplement_inputs"]
    require(type(tiny) is bool and spec["stage"] == "meld" and rec["plan"] == PLAN
            and seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and s in SEEDS for s in seeds)
            and (tiny or seeds == list(SEEDS)), "invalid MELD S protocol or seed panel")
    require(spec["meld"]["status"] == ("SYNTHETIC" if tiny else "PROJECTION")
            and (tiny or spec["meld"]["manifest_sha256"] == PROJECTION), "wrong MELD S projection")
    splits, info = data["meld"], rec["meld"]
    require(all(mr.population(v) == info["population"][k] for k, v in splits.items())
            and validation.population("meld", splits, rec) == info["dev_keys"], "MELD Train/Dev population changed")
    if tiny:
        return {("meld", MODE, s): _synthetic(rec, splits, device, s) for s in seeds}
    return _read(rec, inside(replay.ARCHIVE, replay.ROOT))
