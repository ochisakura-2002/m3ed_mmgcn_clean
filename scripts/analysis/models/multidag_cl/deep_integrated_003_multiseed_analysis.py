"""Seed-level inference on fixed Dev, with separate dialogue bootstrap intervals."""

from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite, sqrt
from pathlib import Path, PurePosixPath
import shutil
from statistics import mean, stdev
import tarfile

from scipy.stats import t

from scripts.analysis.models.multidag_cl.deep_integrated_003_analysis import (
    CLASSIFICATION, _add_comparisons, _campaign_epochs,
)
from scripts.analysis.models.multidag_cl.e1_analysis import _collect_endpoint, _endpoint, _population_digest
from scripts.analysis.models.multidag_cl.export_fusion_topology_bundle import MANIFEST_NAME, pack_verified
from scripts.analysis.models.multidag_cl.pairwise_fastkill_metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.pil_screen_analysis import write_table
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import (
    METRICS, csv_rows, entries, prediction, require,
)
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import ARMS, ENDPOINT, REUSE, SEEDS, STEPS, TASK, UPDATES, job_key
from scripts.runtime.multidag_cl_pil_screen import dialogue_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic

SCHEMA = "deep_integrated_003_paired_analysis_v1"
N0, P = ARMS
EPOCH_TABLES = ("trajectory", "fit_dev_gap", "epoch_resources", "diagnostic_samples", "mechanism",
                "diagnostic_losses", "gradient_routing", "optimizer_steps", "training_objective", "tail_metrics")
POINTS = ("Best", "E30", "Tail")
FIGURES = {**{metric: ("trajectory", metric) for metric in (*CLASSIFICATION, "loss")},
           "objective": ("training_objective", "objective"), "q_rms": ("mechanism", "rms"),
           "best_by_seed": ("overall_metrics", "weighted_f1"),
           "paired_by_seed": ("paired_seed_deltas", "delta_pp")}


def seed_summary(rows, mode):
    keyed = {(int(r["seed"]), r["arm"], r["endpoint"]): r for r in rows}
    require(len(keyed) == len(rows) and all((s, a, e) in keyed for s in SEEDS for a in ARMS for e in POINTS),
            "seed grid is incomplete or duplicated")
    require(all(s in SEEDS and a in (*ARMS, "F0") and e in POINTS for s, a, e in keyed),
            "unexpected seed, arm or endpoint")
    summaries, deltas, paired = [], [], []
    for endpoint in POINTS:
        for metric in CLASSIFICATION:
            for arm in (*ARMS, "F0"):
                values = [100 * float(keyed[s, arm, endpoint][metric]) for s in SEEDS
                          if (s, arm, endpoint) in keyed]
                require(all(isfinite(v) and 0 <= v <= 100 for v in values), "invalid seed metric")
                if values:
                    summaries.append({"arm": arm, "endpoint": endpoint, "metric": metric, "unit": "percent",
                                      "n_seeds": len(values), "mean": mean(values),
                                      "sample_sd": stdev(values) if len(values) > 1 else None})
            for arm, ref in ((P, N0), (P, "F0"), (N0, "F0")):
                available = [s for s in SEEDS if (s, ref, endpoint) in keyed]
                values = []
                for seed in available:
                    right = float(keyed[seed, ref, endpoint][metric])
                    left = float(keyed[seed, arm, endpoint][metric])
                    delta = 100 * (left - right)
                    values.append(delta)
                    deltas.append({"seed": seed, "arm": arm, "control": ref, "endpoint": endpoint,
                                   "metric": metric, "delta_pp": delta, "arm_score": left, "control_score": right})
                if values:
                    n, center = len(values), mean(values)
                    sd = stdev(values) if n > 1 else None
                    half = float(t.ppf(.975, n - 1)) * sd / sqrt(n) if sd is not None else None
                    pvalue = sum(abs(mean([x * sign for x, sign in zip(values, signs)])) >= abs(center)
                                 for signs in product((-1, 1), repeat=n)) / (2 ** n)
                    paired.append({"arm": arm, "control": ref, "endpoint": endpoint, "metric": metric,
                                   "n_seeds": n, "seeds": " ".join(map(str, available)), "mean_pp": center,
                                   "sample_sd_pp": sd, "df": n - 1 if n > 1 else None,
                                   "lower_95_pp": center - half if half is not None else None,
                                   "upper_95_pp": center + half if half is not None else None,
                                   "wins": sum(x > 0 for x in values), "ties": values.count(0),
                                   "losses": sum(x < 0 for x in values), "two_sided_sign_flip_p": pvalue,
                                   "scope": "fixed_Dev_seed_variability"})
    best = {(r["control"], r["metric"]): r for r in paired if r["arm"] == P and r["endpoint"] == "Best"}
    n0 = best[N0, "weighted_f1"]
    f0 = best.get(("F0", "weighted_f1"))
    f0_pass = None if not f0 or f0["n_seeds"] != len(SEEDS) else (
        f0["mean_pp"] >= .50 and f0["wins"] >= 4 and best["F0", "accuracy"]["mean_pp"] >= 0)
    p_n0_pass = n0["mean_pp"] >= .25
    gate = {"p_minus_n0_pass": p_n0_pass, "p_minus_f0_pass": f0_pass,
            "f0_certified_seeds": 0 if f0 is None else f0["n_seeds"],
            "decision": ("SYNTHETIC" if mode == "synthetic" else "CONFIRMED" if p_n0_pass and f0_pass
                         else "REVIEW_INCOMPLETE_F0" if f0_pass is None else "THRESHOLDS_NOT_BOTH_MET")}
    if mode == "synthetic":
        gate.update(p_minus_n0_pass=None, p_minus_f0_pass=None)
    return summaries, deltas, paired, gate


def scoped(rows, **scope):
    return [{**row, **scope} for row in rows]


def verify_rows(actual, recomputed, message):
    require(len(actual) == len(recomputed) and all(
        all(row.get(key) == ("" if value is None else str(value)) for key, value in expected.items())
        for row, expected in zip(actual, recomputed)), message)


def verify_pair_records(state, identities, tapes, updates):
    formal = state["mode"] == "formal"
    require(set(identities) == set(state["jobs"]) == {job_key(s, a) for s in SEEDS for a in ARMS}
            and set(tapes) == {str(s) for s in SEEDS}, "archived run or tape keys differ")
    for seed in SEEDS:
        left, right = (identities[job_key(seed, arm)] for arm in ARMS)
        require(left["initialization"] == right["initialization"] and left["batch_pairing"] == right["batch_pairing"],
                "archived same-seed pairing differs")
        initial, pairing, tape = left["initialization"], left["batch_pairing"], tapes[str(seed)]
        require(initial["seeds"]["shared"] == seed and len(pairing["train"]) == state["epochs"]
                and pairing["dev"]["batch_sha256"] == [b["sha256"] for b in tape["dev"]["1"]]
                and all(pairing["train"][e]["batch_sha256"] == [b["sha256"] for b in tape["train"][e]]
                        for e in pairing["train"]), "archived seeds or sampler do not bind to run identities")
        for arm in ARMS:
            key = job_key(seed, arm)
            run, job = identities[key], state["jobs"][key]
            validate_hold(run["experiment"])
            reused = formal and seed == REUSE
            require(run["experiment"]["arm"] == arm and job["status"] == ("CERTIFIED_REUSE" if reused else "COMPLETE")
                    and (reused or run["experiment"]["seed"] == seed), "archived run state differs")
            rows = [r for r in updates if r["arm"] == arm and int(r["seed"]) == seed]
            expected_steps = state["epochs"] * STEPS if formal else sum(len(b) for b in tape["train"].values())
            require([int(r["step"]) for r in rows] == list(range(1, expected_steps + 1))
                    and rows[0]["rng_before_sha256"] == json_identity(initial["first_update_rng"])
                    and (reused or job["updates"] == expected_steps), "archived update budget or first RNG differs")


def plot(tables, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    for name, (table, metric) in FIGURES.items():
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        groups = defaultdict(list)
        for row in tables[table]:
            if (table == "trajectory" and row["population"] != "Dev"
                    or table == "mechanism" and row["quantity"] != "q"
                    or table == "overall_metrics" and row["endpoint"] != "Best"
                    or table == "paired_seed_deltas" and (row["endpoint"] != "Best"
                                                         or row["metric"] != "weighted_f1")):
                continue
            by_seed = table in ("overall_metrics", "paired_seed_deltas")
            key = f"{row['arm']} - {row['control']}" if "control" in row else row["arm"]
            if not by_seed:
                key += f" s{row['seed']}"
            x = int(row["seed"] if by_seed else row["epoch"])
            scale = 100 if metric in CLASSIFICATION else 1
            groups[key].append((x, scale * float(row[metric])))
        colors = {P: "#b34929", N0: "#146980", "F0": "#59616b"}
        by_seed = table in ("overall_metrics", "paired_seed_deltas")
        for label, points in sorted(groups.items()):
            axis_x, axis_y = zip(*sorted(points))
            ax.plot(axis_x, axis_y, marker="o" if by_seed else None, label=label,
                    color=colors.get(label.split()[0]) if not by_seed else None, alpha=.78)
        if by_seed:
            ax.set_xticks(SEEDS)
        if name == "paired_by_seed":
            ax.axhline(0, color="#59616b", linewidth=.75)
        ax.set(xlabel="Seed" if by_seed else "Epoch",
               ylabel="W-F1 difference (pp)" if name == "paired_by_seed" else
               metric.replace("_", " ") + (" (%)" if metric in CLASSIFICATION else ""))
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.grid(axis="y", alpha=.2)
        for extension in ("svg", "png"):
            fig.savefig(directory / f"{name}.{extension}", dpi=160)
        plt.close(fig)


def export(directory, archive, *, results, expected, dev, state, tapes, historical=None, f0=None, receipt=None):
    directory.mkdir(parents=True, exist_ok=False)
    tables = defaultdict(list)
    run_identity, draw_hashes = {}, {}
    turns = [turn for item in dev for turn in dialogue_history(item)]
    f0 = f0 or {}
    if historical is not None:
        tables["b0_descriptive"].extend(scoped(historical["b0_descriptive"], seed=100, evidence="descriptive_only"))
    for seed in SEEDS:
        per_seed = defaultdict(list)
        observations = {}
        for arm in ARMS:
            archived = seed == 100 and historical is not None
            if archived:
                data = historical["tables"]
                for name in (*EPOCH_TABLES, "resource_identity", "checkpoint_identity"):
                    per_seed[name].extend(r for r in data[name] if r["arm"] == arm)
                run_identity[job_key(seed, arm)] = historical["ids"][arm]
            else:
                result = results[seed, arm]
                validate_hold(result)
                require(result["experiment"]["seed"] == seed and result["experiment"]["arm"] == arm,
                        "completed result has a different seed/arm")
                _campaign_epochs(per_seed, arm, result, state["epochs"])
                run_identity[job_key(seed, arm)] = {key: result[key] for key in (
                    "experiment", "initialization", "batch_pairing", "checkpoints", "curriculum_membership_sha256")}
                per_seed["resource_identity"].append({"arm": arm, "parameters": result["parameter_count"],
                    "deployment_parameters": result["deployment_parameter_count"], "optimizer_updates": result["optimizer_steps"]})
                per_seed["checkpoint_identity"].extend({"arm": arm, "checkpoint": name, "sha256": digest,
                    "path": result["checkpoint_paths"][name]} for name, digest in result["checkpoints"].items())
            for endpoint in ("Best", "E30"):
                if archived:
                    scores, = [r for r in data["overall_metrics"] if r["arm"] == arm and r["endpoint"] == endpoint]
                    rows = [prediction(r) for r in data["predictions"] if r["arm"] == arm and r["endpoint"] == endpoint]
                    epoch = int(scores["epoch"])
                    report = {"predictions": rows, "metrics": {**{k: float(scores[k]) for k in METRICS},
                                                               "valid_target_count": int(scores["valid_target_count"])}}
                else:
                    epoch = result["best_epoch"] if endpoint == "Best" else state["epochs"]
                    report = result[endpoint]
                observations[arm, endpoint] = _collect_endpoint(per_seed, arm, endpoint, report,
                                                                 report["metrics"], expected, turns, epoch)
        left, right = (run_identity[job_key(seed, arm)] for arm in ARMS)
        require(left["initialization"] == right["initialization"] and left["batch_pairing"] == right["batch_pairing"],
                f"seed {seed} training pair differs")
        ref = f0.get(seed, {"status": "SYNTHETIC", "reason": "no historical control in fixtures"})
        if "Best" in ref:
            ref_best = ref["Best"]
            tables["f0_reference_metrics"].append({"seed": seed, "status": ref["status"], "endpoint": "Best",
                                                    "epoch": ref_best["epoch"], **ref_best["metrics"]})
            tables["f0_reference_trajectory"].extend(scoped(ref["trajectory"], seed=seed, status=ref["status"]))
            # Store even descriptive F0 predictions separately from the comparison population.
            reference_tables = defaultdict(list)
            observed = _collect_endpoint(reference_tables, "F0/D0", "Best", ref_best, ref_best["metrics"],
                                         expected, turns, ref_best["epoch"])
            tables["f0_reference_predictions"].extend(scoped(observed, seed=seed, status=ref["status"]))
            if ref["status"] == "CERTIFIED":
                observations["F0/D0", "Best"] = observed
                for name, rows in reference_tables.items():
                    per_seed[name].extend(rows)
                trajectory = ref["trajectory"]
                tables["seed_endpoints"].extend([
                    {"seed": seed, "arm": "F0", "endpoint": "Best", "evidence": "strict_Best", **ref_best["metrics"]},
                    {"seed": seed, "arm": "F0", "endpoint": "E30", "evidence": "historical_trajectory",
                     **{m: trajectory[-1][m] for m in METRICS}},
                    {"seed": seed, "arm": "F0", "endpoint": "Tail", "evidence": "historical_trajectory",
                     **{m: mean(row[m] for row in trajectory[-10:]) for m in METRICS}},
                ])
        draw_hashes[str(seed)] = _add_comparisons(per_seed, observations, expected)
        tables["history_status"].append({"seed": seed, "arm": "F0", "status": ref["status"], "reason": ref["reason"]})
        for arm in ARMS:
            samples = [r for r in per_seed["diagnostic_samples"] if r["arm"] == arm]
            require(len({json_identity(json.loads(r["utterance_ids_json"])) for r in samples}) == 1,
                    "diagnostic sampling changed by epoch")
            for endpoint in ("Best", "E30"):
                score, = [r for r in per_seed["overall_metrics"] if (r["arm"], r["endpoint"]) == (arm, endpoint)]
                tables["seed_endpoints"].append({"seed": seed, **score})
                for row, other in zip(observations[arm, endpoint], observations[N0, endpoint]):
                    if arm == P:
                        a, b, y = row["predicted_label_id"], other["predicted_label_id"], row["true_label_id"]
                        tables["utterance_pair"].append({"seed": seed, "arm": P, "control": N0, "endpoint": endpoint,
                            "utterance_id": row["utterance_id"], "dialogue_id": row["dialogue_id"], "true_label_id": y,
                            "shift_group": row["shift_group"], "control_prediction": b, "candidate_prediction": a,
                            "transition": "repair" if a == y != b else "damage" if b == y != a else
                            "both_correct" if a == b == y else "both_wrong"})
            tail, = [r for r in per_seed["tail_metrics"] if r["arm"] == arm and r["population"] == "dev"]
            tables["seed_endpoints"].append({"seed": seed, **tail, "endpoint": "Tail"})
            by_quantity = defaultdict(dict)
            for row in per_seed["mechanism"]:
                if row["arm"] == arm:
                    by_quantity[row["quantity"]][int(row["epoch"])] = row
            for name, points in by_quantity.items():
                first, last = points[0], points[state["epochs"]]
                tables["scale_growth"].append({"seed": seed, "arm": arm, "quantity": name,
                    **{f"{metric}_{key}": value for metric in ("rms", "mean_l2")
                       for key, value in (("E0", float(first[metric])), ("end", float(last[metric])),
                                          ("delta", float(last[metric]) - float(first[metric])))}})
            tables["history_status"].append({"seed": seed, "arm": arm,
                "status": "CERTIFIED_ARCHIVE" if seed == 100 and historical is not None else "NEW_COMPLETED"})
        for name, rows in per_seed.items():
            for row in rows:
                tables[name].append({**{k: "F0" if k in ("arm", "control") and v == "F0/D0" else v
                                       for k, v in row.items()}, "seed": seed})
    require(len(set(draw_hashes.values())) == 1, "Dev dialogue resamples differ across seeds")
    summaries, deltas, paired, gate = seed_summary(tables["seed_endpoints"], state["mode"])
    tables.update(seed_summary=summaries, paired_seed_deltas=deltas, paired_seed_summary=paired)
    growth = {(r["seed"], r["arm"]): r["rms_delta"] for r in tables["scale_growth"] if r["quantity"] == "q"}
    tables["paired_q_growth"] = [{"seed": s, "P_q_rms_growth": growth[s, P], "N0_q_rms_growth": growth[s, N0],
                                  "delta": growth[s, P] - growth[s, N0]} for s in SEEDS]
    plot(tables, directory / "figures")
    table_dir = directory / "tables"
    table_dir.mkdir()
    for name, rows in sorted(tables.items()):
        if rows:
            write_table(table_dir / f"{name}.csv", rows)
    write_json_atomic(directory / "analysis_protocol.json", {**HOLD, "schema": SCHEMA,
        "task": TASK, "seeds": list(SEEDS), "arms": list(ARMS), "mode": state["mode"], "epochs": state["epochs"],
        "population_sha256": _population_digest(expected), "dev_targets_per_seed": len(expected),
        "dev_dialogues": len({row[1] for row in expected}), "seed_sd_ddof": 1,
        "dialogue_bootstrap_seed": BOOTSTRAP_SEED, "dialogue_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "dialogue_bootstrap_draws_sha256": draw_hashes, "formal_new_updates": UPDATES if state["mode"] == "formal" else 0,
        "dialogue_bootstrap_scope": "fixed seed; shared draws across comparisons; dialogue clusters",
        "diagnostic_scope": "fixed diagnostic dialogue only", "actor_generalization": "not evaluated"})
    write_json_atomic(directory / "decision.json", gate)
    write_json_atomic(directory / "run_identity.json", run_identity)
    write_json_atomic(directory / "sampler_tapes.json", tapes)
    if f0:
        write_json_atomic(directory / "f0_identity.json", {str(seed): {
            k: v for k, v in record.items() if k not in ("Best", "trajectory")} for seed, record in f0.items()})
    write_json_atomic(directory / "batch_state.json", state)
    if receipt is not None:
        shutil.copyfile(receipt, directory / "preflight.json")
    write_json_atomic(directory / "figure_sources.json", {name: f"tables/{table}.csv"
                      for name, (table, _) in FIGURES.items()})
    (directory / "FIGURE_INDEX.md").write_text(
        "# DESIGN_003 五种子图表\n\n"
        "固定 Dev 上的配对种子区间见 paired_seed_summary。对话聚类区间见 paired_bootstrap，"
        "每个固定种子内复用同一对话重采样。机制数据来自固定诊断对话。\n", encoding="utf-8")
    shutil.copyfile(__file__, directory / Path(__file__).name)
    inventory = {p.relative_to(directory).as_posix(): sha256_file(p) for p in directory.rglob("*") if p.is_file()}
    (directory / "SHA256SUMS.txt").write_bytes(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(inventory.items())).encode())
    inventory["SHA256SUMS.txt"] = sha256_file(directory / "SHA256SUMS.txt")
    write_json_atomic(directory / MANIFEST_NAME, {**HOLD, "schema": SCHEMA, "status": "PASS", "files": inventory})
    return pack_verified(directory, archive, inventory)


def verify(archive, *, redraw=None):
    archive = Path(archive)
    with tarfile.open(archive, "r:gz") as package:
        files = package.getmembers()
        names = {m.name for m in files}
        require(len(names) == len(files) and all(
            m.isfile() and "\\" not in m.name and ":" not in m.name and not PurePosixPath(m.name).is_absolute()
            and ".." not in PurePosixPath(m.name).parts for m in files), "unsafe multiseed archive")

        def raw(name):
            return package.extractfile(name).read()

        def read(name):
            return json.loads(raw(name + ".json"))

        def table(name):
            return csv_rows(raw(f"tables/{name}.csv"))

        manifest, protocol, state = read("analysis_bundle_manifest"), read("analysis_protocol"), read("batch_state")
        for record in (manifest, protocol, state):
            validate_hold(record)
        inventory = manifest["files"]
        expected_sums = "".join(f"{d}  {n}\n" for n, d in sorted(inventory.items()) if n != "SHA256SUMS.txt").encode()
        require(names == {*inventory, MANIFEST_NAME} and raw("SHA256SUMS.txt") == expected_sums
                and all(sha256(raw(name)).hexdigest() == digest for name, digest in inventory.items()),
                "archive member SHA or inventory differs")
        require(manifest["schema"] == protocol["schema"] == SCHEMA and manifest["status"] == "PASS"
                and protocol["task"] == state["task"] == TASK and protocol["seeds"] == list(SEEDS)
                and protocol["arms"] == list(ARMS) and protocol["mode"] == state["mode"]
                and protocol["epochs"] == state["epochs"] and state["identity_sha256"] == json_identity(state["identity"])
                and protocol["formal_new_updates"] == (UPDATES if state["mode"] == "formal" else 0),
                "archive protocol or identity differs")
        tapes = read("sampler_tapes")
        verify_pair_records(state, read("run_identity"), tapes, table("optimizer_steps"))
        if state["mode"] == "formal":
            preflight = read("preflight")
            validate_hold(preflight)
            require(sha256(raw("preflight.json")).hexdigest() == state["preflight_sha256"]
                    and preflight["status"] == "PASS" and preflight["optimizer_updates"] == 0
                    and preflight["identity_sha256"] == state["identity_sha256"]
                    and preflight["tape_sha256"] == json_identity(tapes),
                    "archive formal preflight or tape binding differs")
        predictions = defaultdict(list)
        for row in table("predictions"):
            predictions[int(row["seed"]), row["arm"], row["endpoint"]].append(prediction(row))
        metrics_rows = table("overall_metrics")
        scores = {(int(r["seed"]), r["arm"], r["endpoint"]): r for r in metrics_rows}
        require(len(scores) == len(metrics_rows) and set(predictions) == set(scores), "duplicate or missing endpoints")
        trajectory = table("trajectory")
        require(len(trajectory) == len(SEEDS) * len(ARMS) * state["epochs"] * 2,
                "archive trajectory grid has wrong denominator")
        seed_endpoints = table("seed_endpoints")
        endpoint_index = {(int(r["seed"]), r["arm"], r["endpoint"]): r for r in seed_endpoints}
        for seed in SEEDS:
            for arm in ARMS:
                def grid_for(pop):
                    return [r for r in trajectory if int(r["seed"]) == seed and r["arm"] == arm and r["population"] == pop]

                grid = grid_for("Dev")
                require(all([int(r["epoch"]) for r in rows] == list(range(1, state["epochs"] + 1))
                            for rows in (grid, grid_for("Fit"))), "archived Fit/Dev trajectory epochs differ")
                best = min(grid, key=lambda r: (-float(r["weighted_f1"]), float(r["loss"]), int(r["epoch"])))
                for endpoint, row in (("Best", best), ("E30", grid[-1])):
                    score = scores[seed, arm, endpoint]
                    summary = endpoint_index[seed, arm, endpoint]
                    require(all(row[k] == score[k] == summary[k] for k in ("epoch", *METRICS)),
                            "archive Best or E30 differs")
                tail = endpoint_index[seed, arm, "Tail"]
                require(all(isclose(float(tail[m]), mean(float(r[m]) for r in grid[-10:]), abs_tol=1e-12)
                            for m in METRICS), "archive late-epoch mean differs")
        for key, rows in predictions.items():
            expected = entries(rows)
            require(len(rows) == len({r[0] for r in expected}) == protocol["dev_targets_per_seed"]
                    and _population_digest(expected) == protocol["population_sha256"], "archive prediction keys differ")
            official = scores[key]
            report, extra, _, _ = _endpoint(rows, expected, float(official["loss"]))
            require(all(float(official[k]) == v for k, v in {**report["metrics"], **extra}.items()),
                    "archive endpoint metrics fail recomputation")
        summaries, deltas, paired, gate = seed_summary(seed_endpoints, state["mode"])
        for name, recomputed in (("seed_summary", summaries), ("paired_seed_deltas", deltas), ("paired_seed_summary", paired)):
            verify_rows(table(name), recomputed, f"archive {name} fails recomputation")
        require(gate == read("decision"), "archive decision fails recomputation")
        require(read("figure_sources") == {name: f"tables/{spec[0]}.csv" for name, spec in FIGURES.items()}
                and all(raw(f"figures/{name}.{ext}") for name in FIGURES for ext in ("png", "svg")),
                "archive is missing figures or their source bindings")
        if redraw is not None:
            plot({name: table(name) for name, _ in FIGURES.values()}, Path(redraw))
    return {"status": "PASS", "mode": state["mode"], "batch_id": state["batch_id"],
            "identity_sha256": state["identity_sha256"], "archive_sha256": sha256_file(archive),
            "archive_bytes": archive.stat().st_size, "decision": gate}
