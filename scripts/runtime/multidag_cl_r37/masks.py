"""Fixed R29 interventions on the held no-prototype Dev checkpoint. No refitting."""
from collections import defaultdict
from hashlib import sha256
from statistics import mean, stdev

from scripts.runtime.multidag_cl_paper_validation import training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_seed_study import models
from scripts.runtime.multidag_cl_supplement import probes, replay, timing

# Digest of sorted unique [policy, channels, pct, repeat, original_mask_string]
# across all 2,640 records of p1_runs.csv in the authenticated R29 return.
R29_MASKS = "4a378fa306c28693f82eea8278e0c62f84e05d0f61da195fbacad617b0a41277"
RATES = ("weighted_f1", "accuracy", "macro_f1", "uar")


def _rows(raw, meta, tiny):
    panel = sorted([r["policy"], r["channels"], r["pct"], r["repeat"], r["mask"]] for r in raw)
    require(len(panel) == len({tuple(x[:4]) for x in panel}) == 88 and raw[0]["policy"] == "full",
            "incomplete mask panel")
    require(tiny or (mr.digest(panel) == R29_MASKS and all(r["native"] == "7"*980 for r in raw)),
            "mask order or availability differs from R29")
    rows = []
    for r in raw:
        mask = r["mask"]
        kind, channel = r["policy"], r["channels"]
        masked = len(mask) - mask.count("0")
        label = f"{kind}/{channel or 'none'}/{r['pct']}/{r['repeat']}"
        rows.append(dict(meta, policy="intact" if kind == "full" else kind, channels=channel or "none",
                         added_missing_pct=r["pct"], masked_turns=masked, mask_id=label,
                         ordering_index=r["repeat"] or "", mask_sha256=sha256(mask.encode()).hexdigest(),
                         **{k+"_pct": 100*r[k] for k in RATES},
                         drop_pp=100*(raw[0]["weighted_f1"]-r["weighted_f1"]),
                         **{k+"_drop_pp": 100*(raw[0][k]-r[k]) for k in RATES[1:]},
                         panel_sha256=mr.digest(panel), logits_sha256=r["logits_sha256"]))
    return rows


def run_probe(rec, data, device, seed, fit, state, do_timing):
    ds = "iemocap"
    mode = "no_prototype"
    tiny = rec["synthetic"]
    require(tiny is (state is None), "formal probe requires authenticated weights")
    # The two modes differ only in the training objective. Reuse R29's shared
    # deployment for its explicit availability path and recurrence instrumentation.
    # Every Dev logit must equal the selected no_prototype endpoint before masking.
    model = models.build("shared", False, seed)
    if not tiny:
        model.load_state_dict(state, strict=True)
    deploy = model.eval().deployment().to(device).eval()
    ref = dict(logits_sha256=mr.digest(fit["best"]), dev=fit["history"][fit["selected"]-1]["dev"])
    scores = replay.validated(deploy, ds, data[ds], rec, device, ref)
    batches = list(validation.batches(ds, data[ds], rec, device, "dev"))
    raw = probes.replay(deploy, ds, "shared", seed, batches, scores)
    meta = dict(dataset=ds, split="Dev", mode=mode, seed=seed, epoch=fit["selected"])
    result = dict(seed=seed, rows=_rows(raw, meta, tiny), proof=[], timing=[], reason="")
    if do_timing:
        try:
            stats = timing.measure(deploy, ds, [x for _, x, _ in batches],
                                   **(dict(warmup=1, repeats=1) if tiny else {}))
            result["proof"] = [dict(meta, **row) for row in stats["proof"]]
            for row in stats["timing"]:
                extra = row["peak_increment_bytes"]
                result["timing"].append(dict(
                    meta, device=row["device"], dtype=row["precision"], batch_size=1,
                    length_bin=row["length_band"], dialogues=row["dialogues"],
                    warmups=row["warmup_per_dialogue"], measurements=row["repeats_per_dialogue"],
                    median_ms=row["median_ms"], p95_ms=row["p95_ms"],
                    peak_extra_MiB=None if extra is None else extra/(1 << 20),
                    scope=row["timing_scope"], device_name=row["device_name"], samples=row["samples"],
                    feature_source=row["feature_source"], p95_method=row["p95_method"]))
        except (ValueError, RuntimeError) as exc:
            if tiny:
                raise
            result["reason"] = f"timing only: {type(exc).__name__} {str(exc)[:160]}"
    return result


def probe_tables(probes_by_seed):
    """Average nested masks within each seed, then summarize independent training seeds."""
    runs, proof, times, means, summary = [], [], [], [], []
    fields = [k+"_pct" for k in RATES] + ["drop_pp"] + [k+"_drop_pp" for k in RATES[1:]]
    keys = ("dataset", "split", "mode", "policy", "channels", "added_missing_pct")
    panels = defaultdict(list)
    fingerprints = {}
    seeds = set()
    for result in probes_by_seed:
        seed = result["seed"]
        require(seed not in seeds, "repeated training seed in mask summaries")
        seeds.add(seed)
        proof.extend(result["proof"])
        times.extend(result["timing"])
        rows = result["rows"]
        if not rows:
            require(bool(result["reason"]), "unexplained missing probe")
            continue
        require(len(rows) == len({r["mask_id"] for r in rows}) == 88, "incomplete mask replay")
        groups = defaultdict(list)
        for r in rows:
            require(r["seed"] == seed and fingerprints.setdefault(r["mask_id"], r["mask_sha256"]) == r["mask_sha256"],
                    "mask identity drift")
            groups[tuple(r[k] for k in keys)].append(r)
        require(len(groups) == 28, "incorrect number of mask settings")
        runs.extend(rows)
        for key, group in groups.items():
            n = 5 if key[-1] in probes.LEVELS else 1
            require(len(group) == n, "mask repetitions missing")
            avg = dict(zip(keys, key))
            avg.update(seed=seed, masks_per_seed=n, **{k: mean(r[k] for r in group) for k in fields})
            panels[key].append(avg)
            means.append(avg)
    for key, group in panels.items():
        row = dict(zip(keys, key))
        row.update(seed_count=len(group), masks_per_seed=group[0]["masks_per_seed"])
        for k in fields:
            values = [g[k] for g in group]
            row[k+"_mean"] = mean(values)
            row[k+"_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    return {"mask_runs.csv": runs, "mask_seed_means.csv": means, "mask_summary.csv": summary,
            "timing.csv": times, "recurrence.csv": proof}
