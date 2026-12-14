"""BAL-only result validation, predeclared decision gates and portable evidence."""

from collections import defaultdict
from copy import deepcopy
import csv
import io
import itertools
import json
import math
from pathlib import PurePosixPath
import re
import zipfile

import numpy as np

from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import encode, movement, scores
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest, exact
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.runtime.multidag_cl_v2_bal.runtime import ARMS, SCHEMA

V1_WF = .7059162689688828
GO_WF = .7109162689688828
FIELDS = ("accuracy", "weighted_f1", "macro_f1", "uar", "loss")
PREDICTION = ("utterance_id", "dialogue_id", "position", "speaker", "slot", "true_label", "predicted_label", "logits", "probabilities")
COLUMNS = {
    "predictions": ("seed", "mode", "endpoint", *PREDICTION),
    "trajectory": ("seed", "mode", "epoch", "population", "best", "valid_target_count", *FIELDS),
    "endpoints": ("seed", "mode", "endpoint", "epoch", "targets", "correct", *FIELDS, "nll", "brier", "ece10", "confusion"),
    "credit": ("seed", "mode", "epoch", "step", "dialogue", "n", "map_sha256", "original", "bal", "rev", "selected",
               "bal_rev_distance", "original_selected_dot", "scale_ratio", "scale_norm_error", "scale_direction_cosine",
               "native_x_norm", "correction_norm", "relative_correction", "correction_native_cosine"),
}


def inherit_descriptor(previous, source, evidence):
    """Rebind only the source and the two source-dependent fields of each native recipe."""
    descriptor = deepcopy(previous)
    descriptor.update(source=source, inheritance=evidence)
    for entry in descriptor["arms"]:
        job, recipe = entry["job"], entry["recipe"]
        previous_binding = json_identity({"plan": previous["plan"], "source": previous["source"], "job": job})
        exact(entry["binding"], previous_binding)
        exact(recipe["runtime"]["experiment"]["binding"], previous_binding)
        if recipe["git_head"] != previous["source"]["head"]:
            raise ValueError("previous recipe HEAD differs")
        entry["binding"] = json_identity({"plan": previous["plan"], "source": source, "job": job})
        recipe["git_head"] = source["head"]
        recipe["runtime"]["experiment"]["binding"] = entry["binding"]
    return descriptor


def performance(correct, weighted_f1, total=980):
    if total != 980 or type(correct) is not int or not 0 <= correct <= total or not 0 <= weighted_f1 <= 1:
        raise ValueError("invalid formal scoring population")
    if correct >= 700 and weighted_f1 >= GO_WF:
        return "STRONG_GO" if correct >= 705 else "GO"
    if (correct > 695 and weighted_f1 > V1_WF or correct >= 700 and weighted_f1 == V1_WF
            or correct == 695 and weighted_f1 >= GO_WF):
        return "REVIEW"
    return "STOP"


def mechanism(rows, *, early):
    n = 1000 if early else 2000
    paired = [r for r in rows if r["original"]["D"] is not None and r["bal"]["D"] is not None]
    three = [r for r in paired if r["rev"]["D"] is not None]
    avg = lambda records, k: float(np.mean([r[k]["D"] for r in records])) if records else None
    a, b = avg(paired, "original"), avg(paired, "bal")
    b3, rev = avg(three, "bal"), avg(three, "rev")
    return {"expected": n, "observed": len(rows), "paired": len(paired), "three_way": len(three),
            "D0": a, "Db": b, "Db_three": b3, "Dr_three": rev,
            "bal_less_concentrated_than_rev": bool(three and b3 < rev),
            "zero_by_mode": {k: sum(r[k]["D"] is None for r in rows) for k in ("original", "bal", "rev", "selected")},
            "pass": bool(early and len(rows) == n and len(paired) >= 950 and a >= 2 and b <= .75*a)}


def strict_win(a, b):
    return a["correct"] >= b["correct"] + 1 and a["weighted_f1"] > b["weighted_f1"]


def decision(endpoints, early):
    main = endpoints["BAL"]
    grade = performance(main["correct"], main["weighted_f1"], main["targets"])
    wins = {mode: strict_win(main, endpoints[mode]) for mode in ARMS[1:]}
    qualified = grade in ("GO", "STRONG_GO") and all(wins.values()) and early["pass"]
    status = "BEST_ONLINE_ELIGIBLE" if qualified else ("REVIEW_CLOSED" if grade == "REVIEW" else "STOP_CLOSED")
    return {"performance": grade, "control_wins": wins, "mechanism_pass": early["pass"], "scientific": status}


def add_slots(rows):
    slots = defaultdict(dict)
    result = []
    for row in rows:
        speakers = slots[row["dialogue_id"]]
        slot = speakers.setdefault(row["speaker"], len(speakers))
        if slot > 1 or row.get("slot", slot) != slot:
            raise ValueError("Dev speaker slot differs")
        result.append({**row, "slot": slot})
    return result


def summarize(rows, loss=None):
    keys, labels, predicted, _, _, nll = vector(rows)
    simple = [(uid, did, label) for did, uid, _, _, label in keys]
    report, extra, _, _ = _endpoint(rows, simple, nll if loss is None else loss)
    confusion = np.bincount(6*labels + predicted, minlength=36).reshape(6, 6)
    return {**{k: report["metrics"][k] for k in FIELDS}, **extra, "targets": len(rows),
            "correct": int(np.trace(confusion)), "confusion": confusion.tolist()}


def validate_result(result, tape, *, mode, seed, epochs, synthetic):
    validate_hold(result)
    validate_tape(result, tape)
    history = result["history"]
    selected = min(history, key=lambda r: (-r["dev"]["weighted_f1"], r["dev"]["loss"], r["epoch"]))
    if (result["synthetic_only"] is not synthetic or result["experiment"]["mode"] != mode
            or result["experiment"]["seed"] != seed or len(history) != epochs
            or result["best_epoch"] != selected["epoch"] or result["endpoint_epoch"] != epochs
            or (result["parameter_count"], result["deployment_parameter_count"]) != (2326402, 2325238)):
        raise ValueError("BAL result identity or Best selector differs")
    expected_order = None
    for key, original in (("Best", selected), ("E30", history[-1])):
        endpoint = result[key]
        order, *_ = vector(endpoint["predictions"])
        if expected_order is not None and expected_order != order:
            raise ValueError("endpoint Dev keys differ")
        expected_order = order
        summary = summarize(endpoint["predictions"], endpoint["metrics"]["loss"])
        if (endpoint["metrics"] != original["dev"] or any(not math.isclose(endpoint["metrics"][k], summary[k], abs_tol=1e-12)
                                                            for k in FIELDS)):
            raise ValueError("endpoint score differs from the independently checked predictions")


def credit_rows(result, entry, maps):
    job = entry["job"]
    for epoch in result["history"]:
        ep = epoch["epoch"]
        for step, batch in zip(epoch["steps"], entry["tape"]["train"][str(ep)]):
            rows = step["credit"]
            if job["mode"] == "OFF":
                if rows is not None:
                    raise ValueError("OFF unexpectedly contains credit records")
                continue
            ids = batch["dialogue_ids"]
            if not isinstance(rows, list) or len(rows) != len(ids):
                raise ValueError("missing or misaligned credit records")
            for did, row in zip(ids, rows):
                identity = row["n"], row["map_sha256"]
                if (type(row["n"]) is not int or row["n"] < 1 or not re.fullmatch(r"[0-9a-f]{64}", row["map_sha256"])
                        or maps.setdefault(did, identity) != identity
                        or any(set(row[name]) != {"D", "norm", "first_share"}
                               for name in ("original", "bal", "rev", "selected"))):
                    raise ValueError("invalid or inconsistent mechanism record for dialogue")
                yield {"seed": job["seed"], "mode": job["mode"], "epoch": ep, "step": step["step"], "dialogue": did, **row}
            if sum(r["n"] for r in rows) != batch["valid_targets"]:
                raise ValueError("credit targets differ from the native sampler")


def csv_bytes(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if set(row) != set(columns):
            raise ValueError("BAL table row has missing or unexpected fields")
        writer.writerow({k: json.dumps(v, sort_keys=True, allow_nan=False, separators=(",", ":"))
                         if isinstance(v, (dict, list)) else v for k, v in row.items()})
    return stream.getvalue().encode()


def table_columns(raw, columns, *, historical=False):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = tuple(next(reader, ()))
    if set(header) != set(columns) or len(header) != len(columns) or any(len(row) != len(columns) for row in reader):
        raise ValueError("missing, duplicate, unexpected or malformed CSV columns")
    if header != tuple(columns):
        if historical:
            return "P2_LEGACY_COLUMN_ORDER"
        raise ValueError("BAL archive column order differs from registered schema")
    return "PASS"


def paired(base, candidate):
    keys, y, before, *_ = vector(base)
    other, _, after, *_ = vector(candidate)
    if keys != other:
        raise ValueError("paired full Dev keys differ")
    # Reuse the fixed episode bootstrap and registered strata. Leave-one-out shares its population.
    comparison = compare_population(base, candidate, bootstrap=len({k[0] for k in keys}) > 1)
    d = np.asarray([k[0] for k in keys])
    leave_one_out = {}
    for did in dict.fromkeys(d):
        keep = d != did
        if keep.any():
            a, b = (scores(np.bincount(6*y[keep] + p[keep], minlength=36).reshape(6, 6)) for p in (before, after))
            leave_one_out[did] = ((b-a) * 100).tolist()
    return {**comparison, "movement": movement(y, before, after), "leave_one_dialogue_out_pp": leave_one_out}


def history_effect(bal11, bal00, v111, v100):
    def effect(before, after):
        a, b = summarize(before), summarize(after)
        return {"delta_correct": b["correct"] - a["correct"], "delta_wf": b["weighted_f1"] - a["weighted_f1"],
                "00": a, "11": b, "paired": paired(before, after)}
    bal, v1 = effect(bal00, bal11), effect(v100, v111)
    diff = {key: bal[key] - v1[key] for key in ("delta_correct", "delta_wf")}
    return {"BAL": bal, "V1": v1, "pass": bal["delta_correct"] > 0 and bal["delta_wf"] > 0,
            "history_increment_difference": diff,
            "history_gain_claim": all(v > 0 for v in diff.values()),
            "current_difference": {k: bal["00"][k] - v1["00"][k] for k in ("correct", "weighted_f1")}}


def cross_seed(pairs, *, primary):
    if len(pairs) != 5:
        raise ValueError("the fixed five paired seeds are required")
    differences, boot = [], []
    draws_identity = None
    for before, after in pairs:
        keys, labels, a, *_ = vector(before)
        if vector(after)[0] != keys:
            raise ValueError("cross-seed contrast changed the paired population")
        b = vector(after)[2]
        ids = list(dict.fromkeys(k[0] for k in keys))
        if len(ids) != 20 or len(keys) != 980:
            raise ValueError("cross-seed interval requires 20 dialogues and 980 targets")
        if draws_identity is None:
            draws_identity = keys
        elif keys != draws_identity:
            raise ValueError("cross-seed ordered populations differ")
        groups = np.asarray([k[0] for k in keys])
        draws = np.random.Generator(np.random.PCG64(20261212)).choice(20, (10000, 20)).astype("<i8")
        ac, bc = [np.array([np.bincount((6*labels + p)[groups == d], minlength=36).reshape(6, 6)
                            for d in ids]) for p in (a, b)]
        differences.append((scores(bc.sum(0)) - scores(ac.sum(0))) * 100)
        boot.append((scores(bc[draws].sum(1)) - scores(ac[draws].sum(1))) * 100)
    diffs = np.asarray(differences)
    mean, sd = diffs.mean(0), diffs.std(0, ddof=1)
    more = diffs[1:].mean(0)
    signs = np.asarray(list(itertools.product((-1, 1), repeat=5)))
    p = (np.abs(signs @ diffs / 5) >= np.abs(mean) - 1e-12).mean(0)
    both = int((diffs > 0).all(1).sum())
    passed = both >= 4 and ((mean >= .5).all() and (more > 0).all() if primary else (mean > 0).all())
    return {"pairs_pp": diffs.tolist(), "mean_pp": mean.tolist(), "new_four_mean_pp": more.tolist(),
            "worst_pp": diffs.min(0).tolist(), "sd_pp": sd.tolist(), "paired_t_radius_pp": (2.776445*sd/np.sqrt(5)).tolist(),
            "sign_exact_p": p.tolist(), "double_positive": both, "pass": bool(passed),
            "dialogue_index_sha256": digest(draws.tobytes()),
            "conditional_ci_pp": np.quantile(np.mean(boot, axis=0), [.025, .975], axis=0, method="linear").tolist()}


def bundle(files):
    out = io.BytesIO()
    manifest = "".join(f"{digest(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in sorted({**files, "SHA256SUMS": manifest}.items()):
            archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    return out.getvalue()


def verify_inheritance(files, descriptor, state, descriptor_sha):
    evidence = descriptor["inheritance"]
    prefix = "arms/qualification/"
    prior = {}
    for name, sha in evidence["fix01_sha256"].items():
        raw = files[prefix + "fix01-" + name]
        exact(digest(raw), sha)
        prior[name] = decode(raw)
        validate_hold(prior[name])
    previous = prior["descriptor.json"]
    before = prior["state.json"]
    old_source, new_source = previous["source"], descriptor["source"]
    old, new = old_source["files_sha256"], new_source["files_sha256"]
    changes = {p: {"fix01": old[p], "fix02": new[p]} for p in old.keys() & new.keys() if old[p] != new[p]}
    if (old.keys() != new.keys() or old_source["head"] != evidence["fix01_head"]
            or old_source["frozen"] != new_source["frozen"] or changes != evidence["source_changes"]
            or descriptor != inherit_descriptor(previous, new_source, evidence)
            or state["qualify"] != before["qualify"]
            or state["failures"][:len(before["failures"])] != before["failures"]
            or state["gpu_seconds"] < before["gpu_seconds"]
            or any(before[k] != state[k] for k in ("plan_sha", "gpu_limit", "disk_limit", "original_gpu_seconds", "budget_paths"))):
        raise ValueError("archived source, recipe, budget or failure inheritance differs")
    approved = {**prior["run-approval.json"], "receipt": descriptor_sha, "head": new_source["head"],
                "qualification_contract": evidence["contract"]}
    if decode(files[prefix + "run-approval.json"]) != approved:
        raise ValueError("archived run approval differs from the inherited authorization")


def verify_bundle(raw, sha, descriptor_sha):
    exact(digest(raw), sha)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or any(PurePosixPath(n).as_posix() != n or ".." in PurePosixPath(n).parts
                                               or n.startswith("/") or "\\" in n or ":" in n for n in names):
            raise ValueError("invalid archive members")
        files = {name: archive.read(name) for name in names if name != "SHA256SUMS"}
        manifest = "".join(f"{digest(v)}  {n}\n" for n, v in sorted(files.items())).encode()
        if archive.read("SHA256SUMS") != manifest:
            raise ValueError("archive manifest differs")
    exact(digest(files["descriptor.json"]), descriptor_sha)
    descriptor = decode(files["descriptor.json"])
    state = decode(files["state.json"])
    summary = decode(files["analysis.json"])
    for record in (descriptor, descriptor["plan"], summary, state):
        validate_hold(record)
    plan = descriptor["plan"]
    bound_tables = summary.get("table_sha256")
    if (summary["schema"] != SCHEMA or summary["descriptor_sha"] != descriptor_sha
            or summary["scope"] != plan["scope"] or summary["round"] != plan["round"]
            or summary["head"] != descriptor["source"]["head"] or state["plan_sha"] != json_identity(plan)
            or state["descriptor_sha"] != descriptor_sha or state["publication"] != "ARCHIVED"
            or state["analysis"] != "COMPLETE"):
        raise ValueError("archive state, descriptor or analysis identity differs")
    if "inheritance" in descriptor:
        verify_inheritance(files, descriptor, state, descriptor_sha)
    if bound_tables is not None:
        exact(digest(files["analysis.json"]), state["analysis_sha"])
        if set(bound_tables) != set(COLUMNS):
            raise ValueError("archive table inventory differs from analysis")
        for table, table_sha in bound_tables.items():
            exact(digest(files[f"tables/{table}.csv"]), table_sha)
    elif "inheritance" in descriptor:
        raise ValueError("inherited screen archive needs bound tables")
    qualification = descriptor["qualification"]
    if plan["scope"] == "FORMAL_TRAIN_DEV" and state["qualify"] == "PASS":
        exact(digest(files["arms/qualification/target_qualification.json"]), qualification["receipt_sha"])
        if qualification["training"] != "PASS" or qualification["synthetic_deployment"] not in ("PASS", "HOLD"):
            raise ValueError("archive qualification contract differs")
        legacy_sha = qualification.get("legacy_sha256", qualification.get("reuse", {}).get("legacy_sha256"))
        if legacy_sha:
            exact(qualification["receipt_sha"], legacy_sha["target_qualification.json"])
            for name in ("state.json", "descriptor.json"):
                exact(digest(files[f"arms/qualification/legacy_{name}"]), legacy_sha[name])
        if qualification.get("reuse"):
            proof = files["arms/qualification/reuse-proof.json"]
            exact(digest(proof), qualification["reuse"]["proof_sha"])
            if decode(proof) != qualification["reuse"]["proof"]:
                raise ValueError("archive reuse proof differs")
    online = None
    if "best-online.json" in files:
        exact(digest(files["best-online.json"]), state["best_sha"])
        online = decode(files["best-online.json"])
        if bound_tables is not None:
            expected_results = {j["id"]: state["arms"][j["id"]]["result_sha"] for j in plan["jobs"] if j["mode"] == "BAL"}
            if (state.get("best_status") != "COMPLETE" or state["deployment"] != online["deployment"]
                    or online["descriptor_sha"] != descriptor_sha or online["analysis_sha"] != state["analysis_sha"]
                    or online["arm_results_sha"] != expected_results):
                raise ValueError("archive Best-online receipt binding differs")
        if plan["scope"] == "FORMAL_TRAIN_DEV":
            validate_hold(online)
            if (online["scope"] != "FORMAL_BEST_DEV_ONLY" or (bound_tables is None and (
                    online["deployment"] != summary["decision"]["deployment"]
                    or online["scientific"] != summary["decision"]["scientific"]))):
                raise ValueError("archive Best-online decision differs")
    elif state.get("best_sha") or state.get("best_status") == "COMPLETE":
        raise ValueError("archive is missing the committed Best-online receipt")
    for table, columns in COLUMNS.items():
        table_columns(files[f"tables/{table}.csv"], columns)
    def records(table):
        return csv.DictReader(io.StringIO(files[f"tables/{table}.csv"].decode("utf-8"), newline=""))

    predictions, trajectory = defaultdict(list), defaultdict(list)
    for row in records("predictions"):
        key = tuple(row[k] for k in ("seed", "mode", "endpoint"))
        predictions[key].append({k: int(row[k]) if k in ("position", "speaker", "slot", "true_label", "predicted_label")
                                 else json.loads(row[k]) if k in ("logits", "probabilities") else row[k] for k in PREDICTION})
    for row in records("trajectory"):
        if row["population"] == "dev":
            trajectory[row["seed"], row["mode"]].append(row)
    completed = {(str(j["seed"]), j["mode"]): j for j in plan["jobs"] if state["arms"][j["id"]]["training"] == "COMPLETE"}
    if set(trajectory) != set(completed) or set(summary["incomplete_arms"]) != {
            j["id"] for j in plan["jobs"] if (str(j["seed"]), j["mode"]) not in completed}:
        raise ValueError("archive trajectory differs from the completed arm grid")
    if bound_tables is not None:
        maps, credit = {}, []
        for entry in descriptor["arms"]:
            job = entry["job"]
            if (str(job["seed"]), job["mode"]) not in completed:
                continue
            arm = state["arms"][job["id"]]
            prefix = f"arms/{job['id']}/"
            result_raw = files[prefix + "result.json"]
            exact(digest(result_raw), arm["result_sha"])
            exact(digest(files[prefix + job["id"] + ".journal.json"]), arm["journal_sha"])
            if decode(files[prefix + "run_identity.json"]) != entry["recipe"]:
                raise ValueError("archived native run identity differs from the descriptor")
            result = decode(result_raw)
            validate_tape(result, entry["tape"])
            credit.extend(credit_rows(result, entry, maps))
        if csv_bytes(credit, COLUMNS["credit"]) != files["tables/credit.csv"]:
            raise ValueError("archived mechanism table differs from the committed update records")
        bal_credit = defaultdict(list)
        for record in credit:
            if record["mode"] == "BAL":
                bal_credit[str(record["seed"])].append(record)
        reported = {seed: {"early": mechanism([r for r in rows if r["epoch"] <= 10], early=True),
                           "late": mechanism([r for r in rows if r["epoch"] > 10], early=False)}
                    for seed, rows in bal_credit.items()}
        if summary["mechanism"] != reported:
            raise ValueError("archived mechanism summary differs from the committed update records")
    endpoint_grid = {(seed, mode, endpoint) for seed, mode in completed for endpoint in ("Best", "E30")}
    for row in records("endpoints"):
        seed, mode, endpoint = (row[k] for k in ("seed", "mode", "endpoint"))
        if (seed, mode, endpoint) not in endpoint_grid:
            raise ValueError("archive contains an unexpected or repeated endpoint")
        endpoint_grid.remove((seed, mode, endpoint))
        values = trajectory[seed, mode]
        job = completed[seed, mode]
        if [int(value["epoch"]) for value in values] != list(range(1, job["epochs"] + 1)):
            raise ValueError("archive trajectory has missing or out-of-order epochs")
        selected = min(values, key=lambda v: (-float(v["weighted_f1"]), float(v["loss"]), int(v["epoch"])))
        expected = selected if endpoint == "Best" else values[-1]
        pred = predictions.pop((seed, mode, endpoint))
        metrics = summarize(pred, float(row["loss"]))
        if (row["epoch"] != expected["epoch"] or int(row["correct"]) != metrics["correct"]
                or int(row["targets"]) != metrics["targets"] or json.loads(row["confusion"]) != metrics["confusion"]
                or plan["scope"] == "FORMAL_TRAIN_DEV" and metrics["targets"] != 980
                or any(not math.isclose(float(row[k]), metrics[k], abs_tol=1e-12) for k in (*FIELDS, "nll", "brier", "ece10"))):
            raise ValueError("archived endpoint fails independent selector or confusion recomputation")
    if endpoint_grid or any(mode != "V1" for _, mode, _ in predictions):
        raise ValueError("predictions without a corresponding BAL validation row")
    for name in files:
        if not (name in {"descriptor.json", "analysis.json", "state.json", "best-online.json", "plot_index.json"}
                or name.startswith(("tables/", "arms/")) and name.endswith((".csv", ".json"))):
            raise ValueError("unregistered archive evidence")
    if bound_tables is not None and plan["scope"] == "FORMAL_TRAIN_DEV":
        if online is not None:
            if summary["decision"]["scientific"] != "BEST_ONLINE_ELIGIBLE":
                raise ValueError("archived Best-online receipt lacks a scientific gate")
            summary["decision"].update(scientific=online["scientific"], deployment=online["deployment"])
            summary["online_history"] = {seed: record["history"] for seed, record in online["seeds"].items()}
        elif state.get("best_status") == "FAILED":
            if (not state.get("best_attempted") or state["deployment"] != "HOLD"
                    or not any(f["stage"] == "best-online" for f in state["failures"])):
                raise ValueError("archive Best-online failure evidence differs")
            summary["decision"].update(deployment="HOLD", best_status="FAILED")
        elif summary["decision"]["scientific"] == "BEST_ONLINE_ELIGIBLE":
            raise ValueError("archive is missing the separately authorized Best-online outcome")
    return summary
