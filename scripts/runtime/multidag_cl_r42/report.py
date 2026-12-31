"""Build a self-contained Dev evidence bundle without input text, private IDs or weights."""
from statistics import mean, stdev
from hashlib import sha256
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r37 import report as legacy
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_supplement import bundle
from . import analysis


def tape(fit):
    return mr.digest([[[s[k] for k in ("batch", "targets", "rng_in", "rng_out")] for s in row["steps"]]
                      for row in fit["history"]])


def tables(rec, fits, population):
    basic = legacy.basic_tables(fits, population)
    indexed = {(r["dataset"], r["mode"], r["seed"], r["epoch"]): r for r in basic["epochs.csv"]}
    jobs = {tuple(v): k for k, v in rec["r42"]["tasks"].items()}
    task_names = {(d, m, s): f"{jobs.get((d, m), 'M0')}_{s}" for d, m, s in fits}
    require(len(task_names) == len(set(task_names.values())) == 6*len(rec["seed_list"]), "missing R42 tasks")
    epochs = []
    for key, fit in sorted(fits.items()):
        d, m, seed = key
        for item in fit["history"]:
            e = item["epoch"]
            row = indexed.get((*key, e))
            if row is None:
                require(d == "iemocap" and e < rec[d]["epochs"] and item["dev"] is None, "missing Dev record")
                row = dict(dataset=d, split="Dev", mode=m, seed=seed, epoch=e, updates=len(item["steps"]),
                           dev_ce=None, is_selected=0, lr=item["lr"], train_ce=item["fit"]["loss"], n=None,
                           correct=None, weighted_f1_pct=None, accuracy_pct=None, macro_f1_pct=None, uar_pct=None)
            row.update(task=task_names[key], train_stat="target_weighted_step_objective" if d == "iemocap"
                       else "train_eval_ce", evaluated=int(item["dev"] is not None))
            epochs.append(row)
    basic["epochs.csv"] = epochs
    for row in basic["manifest.csv"]:
        ds, m, seed = key = row["dataset"], row["mode"], row["seed"]
        fit = fits[key]
        hist = ds == "meld" and m == analysis.S
        cfg = rec["r42"][ds]
        row.update(task=task_names[key], split_version=cfg["split"], notes="historical_S" if hist else "R42_new",
                   train_dialogues=rec[ds]["counts"]["train"][0], train_turns=rec[ds]["counts"]["train"][1],
                   dev_dialogues=rec[ds]["counts"]["dev"][0], dev_turns=rec[ds]["counts"]["dev"][1],
                   selection="fixed_last" if ds == "iemocap" else "max_dev_wf1_min_ce_earliest",
                   epochs=len(fit["history"]), steps=sum(len(e["steps"]) for e in fit["history"]),
                   tape_sha256=tape(fit), initial_sha256=rec[ds]["initial"][str(seed)][m],
                   loss="no_prototype", train_views=2, inference_strength=.5,
                   text_av_aux=1, warnings=len(fit.get("warnings", {})))
        if ds == "iemocap" and m == analysis.S:
            row.update(parent_mode="", single_change="session_exclusion")
    lookup = {(row["dialogue_id"], row["turn"]): row for rows in population.values() for row, _ in rows}
    for row in basic["predictions.csv"]:
        key = row["dataset"], row["mode"], row["seed"]
        ref = row["reference_turn"]
        previous = {} if ref is None else lookup[row["dialogue_id"], ref]
        row.update(task=task_names[key], gap=None if ref is None else row["turn"]-ref,
                   checkpoint_sha256=fits[key]["best_sha256"],
                   **{"reference_visible_"+c: previous.get("visible_"+c) for c in "TAV"})
    for file in ("selected.csv", "classwise.csv", "confusion.csv"):
        for row in basic[file]:
            row["task"] = task_names[row["dataset"], row["mode"], row["seed"]]
    basic.update(analysis.tables(basic["predictions.csv"], epochs, tiny=rec["synthetic"]))
    means = []
    for ds, m in sorted({(d, mode) for d, mode, _ in fits}):
        rows = [r for r in basic["selected.csv"] if (r["dataset"], r["mode"]) == (ds, m)]
        item = dict(dataset=ds, split_version=rec["r42"][ds]["split"], mode=m, seeds=len(rows))
        for k in (*analysis.prior.METRICS, "dev_ce"):
            scores = [r[k] for r in rows]
            item.update({k+"_mean": mean(scores), k+"_sd": stdev(scores)})
        means.append(item)
    basic["summary.csv"] = means
    return basic


def collect(target, rec, checks, state, fits, population):
    output = tables(rec, fits, population)
    stats = dict(synthetic=rec["synthetic"], historical=len(rec["seed_list"]), fits=len(state["train"]),
                 epochs=sum(len(x["history"]) for (d, m, s), x in fits.items() if x["origin"] == "R42"),
                 updates=sum(len(r["steps"]) for x in fits.values() if x["origin"] == "R42" for r in x["history"]),
                 predictions=len(output["predictions.csv"]))
    require(rec["synthetic"] or (stats["predictions"] == 31980 and stats["historical"] == 5 and
            all(stats[k] == rec["r42"][k] for k in ("fits","epochs","updates"))), "R42 totals differ")
    report = dict(schema="r42_dev_np_v1", head=rec["head"], binding=rec["binding_sha256"], counts=stats,
                  hold=rec["hold"], inputs=rec["supplement_inputs"], isolation=rec["isolation"],
                  failures=state["failures"], frozen=rec["frozen"].get("files", {}))
    files = {k: legacy.csv_bytes(k, records) for k, records in output.items()}
    for name, value in (("report", report), ("plan", rec["r42"]), ("sources", rec["sources"]),
                        ("preflight", checks), ("optimizer_reference", rec["plan"])):
        files[name+".json"] = bundle.as_json(value)
    files["readme.txt"] = (
        "Internal development only. R42 trains 10 new IEMOCAP and 15 new MELD runs in formal mode.\n"
        "Historical M0 is imported from R19, including R18 seed 2026. No M0 updates in this run.\n"
        "IEMOCAP uses a smaller downstream Train and one fixed E30 outer score. Earlier Dev cells are empty.\n"
        "The IEMOCAP train_ce column records the target-weighted step objective, see train_stat.\n"
        "MELD uses the full historical Train/Dev projection and Dev-selected weights. Never pool protocols.\n"
        "No claim about upstream speaker independence. Pseudonymous predictions are for internal use only.\n"
        "Paired differences in percentage points. Bootstrap intervals condition on fixed checkpoints.\n"
        "optimizer_reference.json is the original protocol only. plan.json specifies R42 budgets and splits.\n"
    ).encode()
    files["SHA256SUMS.txt"] = "".join(f"{sha256(raw).hexdigest()}  {k}\n"
                                        for k,raw in sorted(files.items())).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    return bundle.seal(target, files)
