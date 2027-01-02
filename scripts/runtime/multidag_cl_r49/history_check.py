"""Recover historical Dev comparisons exclusively from the two pinned server returns.

If one archive is absent or invalid, retain its pre-registered identities and
leave its historical results blank. Native replay has independent pins.
"""
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from tables import DEV, INPUT, LABELS, SEEDS, STRATA, check, compare, counts, describe, dump, sha, strata, write

HIST = {"IEMOCAP": "1a2375020a5f0afdeb438334181d16d85b5da2a941670ffc0ad84434fe8596cf",
        "MELD": "554a2ded3e0e2f65de38de64d01c22d5b090abca93e78d897753afd1b9b6d1c7"}
V = {"R18": "7780f5f646295110084cde6475a91af99c219112", "R19": "081c9d540efb2b2c0fa301ebd8bd0e3862c2e6c6",
     "R37": "286474e22ee3c2d06fa49f68fbcfffd411a5e42e", "R42": "392c55e1516d1dab88111227b2ab1b2b9bf808fb"}
TASK = "838c24029de9d73a0ad865b1fbf7f7f39182524afb0ea3fa26f0af16748987da"
TASK_CSV = "b12713d430aaff88f82c4c500c0ea99ebbd3a29a41453218be6e10a7d15837da"
R19 = "8e06564ec1f78734eec36d23507966c4b395e9a20af63bcde7ffc027836cbed0"
MODES = {"S": "no_prototype", "M": "np_adjacent_matched"}
BASE = "m3ed_mmgcn_meld_r30/outputs/"
ARCHIVES = {
    "IEMOCAP": BASE + "20261228/merc_review_np/analysis/batches/r37_supplement/r37_supplement.zip",
    "MELD": BASE + "20261231/merc_r42/analysis/batches/r42_supplement/r42_supplement.zip",
}
COLUMNS = ("dataset seed train_rule mode selected_epoch origin original_revision expected_location config_sha256 "
           "best_pt_sha256 digest_source historical_result_id n expected_native_correct expected_native_wf1_pct "
           "population_sha256 historical_prediction_sha256 history_abs_error_pp warnings_in_manifest local_check").split()
COUNTS = "historical_counts.csv"
STRATA_FILE = "historical_strata.csv"


def job_path(ds, rule, seed):
    check(ds in LABELS and rule in MODES and seed in SEEDS, "unknown_checkpoint")
    if rule == "S":
        prefix = ("outputs/20261222/merc_paper_validation/runs" if seed == 2026
                  else f"outputs/20261224/merc_seed_study/runs/s{seed}")
        return ("R18" if seed == 2026 else "R19", f"m3ed_mmgcn_clean/{prefix}/{ds.lower()}/no_prototype/best.pt")
    if ds == "IEMOCAP":
        return "R37", BASE + f"20261228/merc_review_np/runs/train/np_adjacent_matched/s{seed}/best.pt"
    return "R42", BASE + f"20261231/merc_r42/runs/train/M1_{seed}/best.pt"


def _jobs(inventory):
    """Regenerate both stages of the audited task list in its original order."""
    for stage in (1, 2):
        for row in inventory:
            ds, seed, rule = row["dataset"], row["seed"], row["train_rule"]
            inf = rule if stage == 1 else {"M": "S", "S": "M"}[rule]
            mel = ds == "MELD"
            yield dict(job_id=f"{ds.lower()}_{seed}_{rule}_{inf}", stage=stage, dataset=ds, eval_split="Dev",
                       split_version="r29_train_dev_v1" if mel else "Protocol A (original 4830/980)",
                       feature_record="Train/Dev 投影 984d798e1a62" if mel else "",
                       train_mode=row["mode"], train_rule=rule, seed=seed, selected_epoch=row["selected_epoch"],
                       infer_rule=inf, kind="native" if stage == 1 else "swap", n=row["n"],
                       expected_native_correct=row["expected_native_correct"] if stage == 1 else "",
                       expected_native_wf1_pct=row["expected_native_wf1_pct"] if stage == 1 else "",
                       source_table="S46" if mel else "S28",
                       historical_task=f"M{int(rule == 'M')}_{seed}" if mel else "",
                       historical_config_id=row["config_sha256"] if mel else "",
                       historical_weight_digest=row["best_pt_sha256"] if mel else "")


def _indexed(z, name, ds):
    out = defaultdict(list)
    with z.open(name + ".csv") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")):
            if row["dataset"] == ds.lower() and row["mode"] in MODES.values():
                check(row["split"] == "Dev", "expected_dev")
                out[row["mode"], int(row["seed"])].append(row)
    return out


def _records(path, ds):
    check(path.resolve() == path and not path.is_symlink(), "archive_link")
    if not path.exists():
        raise FileNotFoundError("missing_archive")
    check(path.is_file() and 0 < path.stat().st_size <= 64 << 20, "archive_size")
    raw = path.read_bytes()
    check(sha(raw) == HIST[ds], "unexpected_archive")
    # Parse precisely the bytes verified above. No extraction or dynamic file search.
    with ZipFile(io.BytesIO(raw)) as z:
        manifest = json.loads(z.read("manifest.json"))
        lines = z.read("SHA256SUMS.txt").decode("utf-8-sig").splitlines()
        checks = {name: h for h, name in (s.split(maxsplit=1) for s in lines)}
        check(len(lines) == len(checks) == len(z.infolist()) - 2, "zip_members")
        check(manifest == dict(checks, **{"SHA256SUMS.txt": sha(z.read("SHA256SUMS.txt"))})
              and all(sha(z.read(name)) == h for name, h in checks.items()), "archive_manifest")
        return [_indexed(z, n, ds) for n in ("manifest", "selected", "epochs", "predictions")]


def _verify_control(ds, ref, manifest, chosen, epochs):
    key = (ref["mode"], int(ref["seed"]))
    m, = manifest[key]
    v, = chosen[key]
    check(m["version"] == ref["original_revision"] and m["checkpoint_status"] in ("ok", "archived_R37_ok")
          and m["config_sha256"] == ref["config_sha256"] and m["checkpoint_sha256"] == ref["best_pt_sha256"]
          and m["result_sha256"] == ref["historical_result_id"] and v["n"] == ref["n"]
          and m["selected_epoch"] == v["epoch"] == ref["selected_epoch"], "checkpoint_identity")
    if ds == "MELD":
        task = f"M{int(ref['train_rule'] == 'M')}_{ref['seed']}"
        check(m["task"] == v["task"] == task and m["split_version"] == "r29_train_dev_v1"
              and m["loss"] == "no_prototype" and m["train_views"] == "2" and m["inference_strength"] == "0.5"
              and m["text_av_aux"] == "1" and m["selection"] == "max_dev_wf1_min_ce_earliest", "meld_identity")
    ep = epochs[key]
    check(len(ep) == (30 if ds == "IEMOCAP" else 20)
          and [e["epoch"] for e in ep if e["is_selected"] == "1"] == [v["epoch"]], "epochs")
    check(max(ep, key=lambda x: (float(x["weighted_f1_pct"]), -float(x["dev_ce"]),
                                  -int(x["epoch"])))["epoch"] == v["epoch"], "selection")
    return m, v


def table_digest(rows):
    """Hash each dataset in CSV order with all scalar fields rendered as strings."""
    values = [{k: str(v) for k, v in row.items()} for row in rows]
    return sha(json.dumps(values, sort_keys=True, separators=(",", ":")).encode())


def _recover(path, ds, refs, plan):
    md, sc, epochs, preds = _records(path, ds)
    cells, groups, verified = [], [], []
    identity = None
    for i in range(0, len(refs), 2):
        pair = {}
        for j, ref in enumerate(refs[i:i+2]):
            seed, rule = int(ref["seed"]), ref["train_rule"]
            m, selected = _verify_control(ds, ref, md, sc, epochs)
            block = preds[ref["mode"], seed]
            meta = describe(ds, block)
            identity = identity or meta["identity"]
            check(meta["identity"] == identity == ref["population_sha256"], "population")
            for row, choices in zip(block, meta["refs"]):
                source = choices[j]
                check(row["reference_turn"] == ("" if source is None else str(source))
                      and int(row["eligible"]) == int(source is not None) and row["epoch"] == ref["selected_epoch"]
                      and row.get("checkpoint_sha256", ref["best_pt_sha256"]) == ref["best_pt_sha256"], "reference")
            pred = pair[rule] = [int(r["pred_id"]) for r in block]
            row = dict(ref, expected_native_correct=selected["correct"],
                       expected_native_wf1_pct=selected["weighted_f1_pct"])
            result = compare(ds, meta, pred, row)
            native_pin = sha(f"{result['correct']}|{result['wf1_pct']:.8f}".encode())
            check(str(result["correct"]) == selected["correct"] and result["error_pp"] < 1e-9
                  and result["prediction_sha256"] == ref["historical_prediction_sha256"]
                  and native_pin == plan["native_pins"][ds][f"{seed}_{rule}"], "historical_score")
            cells.extend(counts(ds, seed, "historical", rule, rule, meta, pred))
            verified.append(dict(row, history_abs_error_pp=result["error_pp"], warnings_in_manifest=m.get("warnings", ""),
                                 local_check="historical_predictions_matched"))
        groups.extend(strata(ds, seed, "historical", "independent", meta, pair["S"], pair["M"]))
    for name, data in ((COUNTS, cells), (STRATA_FILE, groups)):
        check(table_digest(data) == plan["tables"][ds][name], "table_digest")
    return cells, groups, verified


def prepare(folder, root, plan):
    """Write the five runtime tables. Each missing archive only affects its own historical rows."""
    folder, root = Path(folder).absolute(), Path(root).absolute()
    check(folder.resolve() == folder, "linked_output")
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("jobs.csv", "checkpoints.csv", COUNTS, STRATA_FILE, "origin.json"):
        check(not (folder / name).exists() and not (folder / name).is_symlink(), "output_exists")
    refs = plan["checkpoints"]
    check([(r["dataset"], int(r["seed"]), r["train_rule"]) for r in refs] ==
          [(d, s, a) for d in LABELS for s in SEEDS for a in MODES], "checkpoint_order")
    check(len({r["best_pt_sha256"] for r in refs}) == len(refs), "duplicate_weights")
    for r in refs:
        src, path = job_path(r["dataset"], r["train_rule"], int(r["seed"]))
        check((r["origin"], r["expected_location"], r["original_revision"]) == (src, path, V[src])
              and r["mode"] == MODES[r["train_rule"]] and int(r["n"]) == DEV[r["dataset"]][1], "plan_identity")
    cells, groups, inventory = [], [], []
    status, issues = {}, {}
    for ds in LABELS:
        panel = [r for r in refs if r["dataset"] == ds]
        try:
            c, g, verified = _recover(root / ARCHIVES[ds], ds, panel, plan)
        except (OSError, ValueError, KeyError) as exc:
            status[ds] = "missing_archive" if isinstance(exc, FileNotFoundError) else "invalid_archive"
            issues[ds] = str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier() else type(exc).__name__
            for r in panel:
                inventory.append(dict(r, expected_native_correct="", expected_native_wf1_pct="",
                                      history_abs_error_pp="", warnings_in_manifest="", local_check=status[ds]))
        else:
            status[ds] = "PASS"
            cells.extend(c)
            groups.extend(g)
            inventory.extend(verified)
    write(folder / "jobs.csv", list(_jobs(inventory)))
    write(folder / "checkpoints.csv", inventory, COLUMNS)
    write(folder / COUNTS, cells, INPUT)
    write(folder / STRATA_FILE, groups, STRATA)
    dump(folder / "origin.json", dict(historical_dev=HIST, original_git_revisions=V, task_zip=TASK, task_csv=TASK_CSV,
         seed_study=R19, labels=LABELS, weights="SHA-256 on complete raw best.pt bytes, before loading",
         historical_predictions="SHA-256 of bytes(class_indices) in original masked Dev order",
         n_checked=sum(int(r["n"]) for r in inventory if status[r["dataset"]] == "PASS"),
         archive_status=status, archive_issues=issues))
    return status
