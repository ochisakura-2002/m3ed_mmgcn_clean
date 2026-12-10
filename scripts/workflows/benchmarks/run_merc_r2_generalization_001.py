"""Prepare and run the independent frozen V1 Protocol B lifecycle."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from scripts.analysis.models.multidag_cl.protocol_b_analysis import (
    SCORE_COLUMNS, csv_write, report, summary, validate_view,
)
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as V1_CONFIG
from scripts.runtime.multidag_cl_group_isolated.budget import assignments
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_protocol_b.diagnostics import qualify
from scripts.runtime.multidag_cl_protocol_b.protocol import (
    CLASS_ORDER, CONFIG, COUNTS, GRID, GROUP, HOLD_RECORD, PAIRS, RULE, SCHEMA, SESSIONS, SMOKE_GRID,
    START_HEAD, TASK, VIEWS, pair_name, real_population, recipe, role_manifests, seal, select_budget,
    synthetic_population, unseal,
)
from scripts.runtime.multidag_cl_protocol_b.training import checkpoint_model, fit, initialize, predict, tape
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_r01_r.reference import load_reference
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION, PROJECTION_HASHES
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from utils.output_paths import resolve_output_paths

ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC_ROOT = ROOT / "tmp/r2_generalization_001/runs"
FROZEN_INPUTS = (V1_CONFIG, ROOT / CONFIG_DIR / "fold_identities.json")
TASK_PATHS = (CONFIG.as_posix(), "scripts/runtime/multidag_cl_protocol_b/",
              "scripts/analysis/models/multidag_cl/protocol_b_analysis.py",
              "scripts/workflows/benchmarks/run_merc_r2_generalization_001.py")
STEPS = ("run-inner", "lock-budget", "run-outer-fit", "evaluate-and-diagnose")
EXPORTED = {
    "protocol_manifest.json", "source_identity.json", "data_identity.json", "population.csv",
    "fold_roles.csv", "role_manifests.json", "sampler_manifest.json", "budget_lock.json", "run_state.json",
    "split_preflight.json", "gpu_preflight.json", "test_access_counters.json", "inner_trajectory.csv",
    "inner_checkpoint_metrics.csv", "inner_budget_selection.csv", "outer_fit_trajectory.csv",
    "outer_checkpoint_manifest.json", "outer_fold_metrics.csv", "oof_predictions.csv", "oof_metrics.json",
    "class_metrics.csv", "confusion_matrices.csv", "intervention_predictions.csv", "intervention_metrics.csv",
    "intervention_repair_damage.csv", "class_pair_discrimination.csv", "margin_statistics.csv",
    "shift_stable_analysis.csv", "session_heterogeneity.csv", "bootstrap_summary.csv",
    "emotion_transitions.csv", "history_support.csv", "prediction_migrations.csv", "resource_summary.json", "figure_index.json",
    *(f"{where}_{what}.{ext}" for where, what in (
        ("inner", "accuracy"), ("inner", "weighted_f1"), ("inner", "hard_nll"), ("fit", "objective"))
      for ext in ("png", "svg")),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_identity(args):
    head = git("rev-parse", "HEAD")
    files = source_hashes(ROOT, (ROOT / CONFIG, ROOT / "scripts/dev/check_workstream.py", *FROZEN_INPUTS))
    if args.formal:
        if head != args.approved_head or not sys.platform.startswith("linux"):
            raise ValueError("formal work requires Ubuntu and the approved full Git HEAD")
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/dev/check_workstream.py"), "multidag"],
                       cwd=ROOT, check=True, stdout=sys.stderr)
        tracked = set(git("ls-files", "--", *files).splitlines())
        frozen = [name for name in files if not name.startswith(TASK_PATHS)]
        if (set(files) != tracked or git("diff", "--name-only", "HEAD", "--", *files)
                or git("diff", "--name-only", START_HEAD, "HEAD", "--", *frozen)):
            raise ValueError("new sources must be synchronized and frozen dependencies must match the approved base")
    return {"git_head": head, "approved_base": START_HEAD, "files_sha256": files,
            "python": sys.version.split()[0], "torch": str(torch.__version__), "threads": torch.get_num_threads(),
            "device": "cuda:0" if args.formal else "cpu"}


def plan(config):
    return {"task": TASK, "protocol": SCHEMA, "recipe": config, "outer_population": COUNTS,
            "inner": [{"outer": o, "validation": v, "fit": p} for o, v, p in assignments()],
            "shared_pairs": PAIRS, "inner_updates": len(PAIRS) * GRID[-1], "max_outer_updates": len(SESSIONS) * GRID[-1],
            "formal_update_cap": 1500, "formal_training": "SEPARATE_AUTHORIZATION_REQUIRED", **HOLD_RECORD}


def checked(path):
    value = read_json(path)
    unseal(value)
    return value


def publish(path, payload):
    record = seal(payload)
    if path.exists():
        if checked(path) != record:
            raise ValueError(f"immutable receipt conflict: {path.name}")
    else:
        write_json_atomic(path, record)
    return record


class Batch:
    def __init__(self, args, config):
        self.args, self.config = args, config
        self.grid = GRID if args.formal else SMOKE_GRID
        self.device = torch.device("cuda:0" if args.formal else "cpu")
        self.paths = resolve_output_paths(output_base=ROOT / "outputs" if args.formal else SYNTHETIC_ROOT,
                                         experiment_date=args.experiment_date,
                                         experiment_group=GROUP if args.formal else GROUP + "_synthetic",
                                         batch_id=args.batch_id)
        self.manifest = self.paths.manifest_root
        self.run = self.paths.runs_root / args.batch_id
        self.analysis = self.paths.analysis_root
        self.archive = self.analysis.parent / (args.batch_id + ".zip")
        self.state_file = self.manifest / "run_state.json"

    def state(self):
        return checked(self.state_file) if self.state_file.is_file() else None

    def status(self):
        state = self.state()
        if state is None:
            return {"task": TASK, "phase": "NOT_STARTED", "test_policy": "HOLD"}
        progress = {}
        for kind in ("inner", "outer"):
            for path in sorted((self.run / kind).glob("*/progress.json")):
                progress[f"{kind}/{path.parent.name}"] = read_json(path)
        return {"run_state": state, "trajectory_progress": progress}

    def event(self, phase, **details):
        state = self.state()
        if state:
            unseal(state)
            state.pop("sha256")
        else:
            state = {"task": TASK, "mode": "formal" if self.args.formal else "synthetic", "events": [],
                     "batch_id": self.args.batch_id, "experiment_date": self.args.experiment_date, **HOLD_RECORD}
        state["phase"] = phase
        state["events"].append({"phase": phase, **details})
        write_json_atomic(self.state_file, seal(state))

    def prepare(self):
        self.source = source_identity(self.args)
        self.data = (real_population(ROOT, self.args.projection_dir) if self.args.formal else synthetic_population())
        if self.args.formal and self.data.certificate["provenance_sha256"] != PROJECTION_HASHES["train_dev_provenance.json"]:
            raise ValueError("Train/Dev provenance hash differs from frozen V1 provenance")
        self.roles = role_manifests(self.data)
        self.identity = {"task": TASK, "schema": SCHEMA, "source": self.source, "config": self.config,
                         "config_sha256": sha256_file(ROOT / CONFIG), "mode": "formal" if self.args.formal else "synthetic",
                         "roles_sha256": json_identity(self.roles), "population_sha256": json_identity(self.data.rows),
                         "data": self.data.certificate, "grid": list(self.grid), "batch_id": self.args.batch_id,
                         "experiment_date": self.args.experiment_date, **HOLD_RECORD}
        self.inner_tapes = {pair_name(p): tape(self.data, p, self.grid[-1]) for p in PAIRS}
        self.outer_tapes = {s: tape(self.data, tuple(f for f in SESSIONS if f != s), self.grid[-1]) for s in SESSIONS}
        self.split_payload = {"identity": self.identity, "roles": self.roles, "inner_tapes": self.inner_tapes,
                              "outer_max_tapes": self.outer_tapes, "optimizer_updates": 0,
                              "real_inferences": 0, "protocol_a_dev_used": False}

    def split_preflight(self):
        if (not self.state() and (self.run.exists() or self.analysis.exists() or self.archive.exists())):
            raise ValueError("batch ID already owns a run, analysis or archive path")
        self.prepare()
        receipt = publish(self.manifest / "split_preflight.json", self.split_payload)
        if not self.state():
            self.event("split_preflight_passed", sha=receipt["sha256"])
        return {"split_preflight_sha256": receipt["sha256"], "synthetic": self.data.synthetic,
                "turns": len(self.data.rows), "roles": len(self.roles)}

    def check_split(self):
        split = checked(self.manifest / "split_preflight.json")
        self.prepare()
        if unseal(split) != self.split_payload:
            raise ValueError("current role, source, population or sampler differs from split preflight")
        return split

    def history_environment(self):
        history, reference = load_reference(self.args.paired_archive, self.args.original_archive)
        if reference is None:
            raise FileNotFoundError(f"V1 archive certification {history['status']}")
        return history, reference, formal_environment(reference.original)

    def gpu_preflight(self, split):
        if not self.args.formal:
            raise ValueError("gpu-preflight requires the formal, certified Ubuntu environment")
        destination = self.manifest / "gpu_preflight.json"
        if destination.exists():
            record = checked(destination)
            if record["split_sha256"] != split["sha256"]:
                raise ValueError("GPU receipt belongs to a different split")
            return record
        history, reference, environment = self.history_environment()
        model, init = initialize(self.device)
        if any(json_identity(v) != json_identity(reference.paired["p"]["initialization"][k])
               for k, v in init.items() if k != "parameters"):
            raise ValueError("fresh V1 initialization or first-update RNG differs from history")
        max_len = max(map(len, self.data.by_dialogue.values()))
        free_disk = shutil.disk_usage(self.manifest).free
        if free_disk < (2 << 30):
            raise ValueError("GPU preflight requires 2 GiB free output disk space")
        free, total = torch.cuda.mem_get_info(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        started = perf_counter()
        batch = synthetic_batch([max_len] * 16)
        inputs, labels = checked_input(batch, self.device), batch["labels"].to(self.device)
        out = model(**inputs)
        ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
        losses, _ = objectives(out, labels, ce)
        losses["objective"].backward()
        torch.cuda.synchronize(self.device)
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("synthetic V100 backward produced missing or nonfinite gradients")
        model.zero_grad(set_to_none=True)
        del out, losses, ce, inputs, labels, batch
        probe = qualify(model.eval(), checked_input(synthetic_batch([1, 7, max_len]), self.device))
        peak = torch.cuda.max_memory_allocated(self.device)
        reserved = torch.cuda.max_memory_reserved(self.device)
        optimizer_bytes = init["parameters"][0] * 8
        if max(peak + optimizer_bytes, reserved) + (1 << 30) > free:
            raise ValueError("synthetic V100 probe leaves insufficient memory for AdamW and headroom")
        record = publish(destination, {"split_sha256": split["sha256"], "history": history,
                                       "environment": environment, "init": init, "probe": probe,
                                       "resources": {"seconds": perf_counter() - started, "peak_allocated": peak,
                                                     "peak_reserved": reserved, "cuda_free": free, "cuda_total": total,
                                                     "disk_free": free_disk, "tested_dialogues": 16,
                                                     "tested_max_length": max_len, "adamw_bytes": optimizer_bytes},
                                       "real_inferences": 0, "optimizer_updates": 0, **HOLD_RECORD})
        self.event("gpu_preflight_passed", sha=record["sha256"])
        return record

    def authorize(self, split):
        if not self.args.formal:
            return
        receipt = checked(self.manifest / "gpu_preflight.json")
        if self.args.preflight_sha != receipt["sha256"] or split["sha256"] != receipt["split_sha256"]:
            raise ValueError("formal actions require approval bound to this exact GPU receipt")
        history, _, env = self.history_environment()
        if json_identity(env) != json_identity(receipt["environment"]) or json_identity(history) != json_identity(receipt["history"]):
            raise ValueError("approved GPU environment or history changed")

    def inner_jobs(self, *, train=False, stop_after=None):
        results = {}
        for name, schedule in self.inner_tapes.items():
            directory = self.run / "inner" / name
            if not train and not (directory / "complete.json").is_file():
                raise ValueError("all inner trajectories must finish before budget lock")
            result = fit(directory, self.data, schedule, self.grid,
                         {"run_sha256": json_identity(self.identity), "kind": "inner", "pair": name},
                         self.device, stop_after=stop_after)
            if result is None:
                self.event("inner_interrupted", pair=name, committed_updates=stop_after)
                return None
            results[name] = result
        return results

    def score_inner(self, jobs):
        rows, pooled = [], {}
        for outer in SESSIONS:
            members = [(v, pair_name(p)) for o, v, p in assignments() if o == outer]
            path = self.manifest / f"inner_{outer}.json"
            identity = {"outer": outer, "jobs": {name: jobs[name]["sha256"] for _, name in members},
                        "run_sha256": json_identity(self.identity)}
            if path.exists():
                record = checked(path)
                if record["identity"] != identity:
                    raise ValueError("inner scores belong to a different checkpoint or role")
            else:
                views = [{"outer": outer, "validation": val, "pair": name, "metrics": {},
                          "role_sha256": self.roles[f"{outer}/{val}/INNER_VALIDATION"]["role_sha256"],
                          "fit_role_sha256": self.roles[f"{outer}/{val}/INNER_FIT"]["role_sha256"],
                          "checkpoints": jobs[name]["checkpoints"]} for val, name in members]
                pooled_scores = {}
                for step in self.grid:
                    merged = []
                    for view in views:
                        val, name = view["validation"], view["pair"]
                        model = checkpoint_model(self.run / "inner" / name, jobs[name], step, self.device)
                        predictions = predict(model, self.data, (val,), self.device)["FULL"]
                        validate_view(predictions, self.data.turns((val,)))
                        view["metrics"][str(step)] = summary(predictions)
                        merged.extend(predictions)
                    pooled_scores[str(step)] = summary(merged)
                record = publish(path, {"identity": identity, "views": views, "pooled": pooled_scores})
            rows.extend(record["views"])
            pooled[outer] = record["pooled"]
        return rows, pooled

    def budget(self, split, jobs):
        views, pooled = self.score_inner(jobs)
        result = publish(self.manifest / "budget_lock.json", {
            "split_sha256": split["sha256"], "run_identity": self.identity, "grid": list(self.grid),
            "selection_rule": list(RULE), "roles": self.roles, "inner_trajectories": {
                name: {k: r[k] for k in ("identity", "checkpoints", "sha256")} for name, r in jobs.items()},
            "views": views, "pooled_inner": pooled, "selected": select_budget(views, self.grid), **HOLD_RECORD})
        self.event("budget_locked", sha=result["sha256"],
                   selected={k: v["updates"] for k, v in result["selected"].items()})
        return result

    def locked_budget(self, split, jobs):
        lock = checked(self.manifest / "budget_lock.json")
        if (lock["split_sha256"] != split["sha256"] or lock["run_identity"] != self.identity
                or lock["grid"] != list(self.grid) or lock["selection_rule"] != list(RULE)
                or lock["roles"] != self.roles
                or {k: v["sha256"] for k, v in lock["inner_trajectories"].items()}
                != {k: v["sha256"] for k, v in jobs.items()}
                or lock["selected"] != select_budget(lock["views"], self.grid)):
            raise ValueError("budget lock is inconsistent with the approved inner evidence")
        for outer in SESSIONS:
            record = checked(self.manifest / f"inner_{outer}.json")
            if (record["views"] != [v for v in lock["views"] if v["outer"] == outer]
                    or lock["pooled_inner"][outer] != record["pooled"]):
                raise ValueError("budget lock no longer matches immutable inner scores")
        return lock

    def outer_jobs(self, lock, *, train=False):
        results = {}
        for session in SESSIONS:
            step = lock["selected"][session]["updates"]
            max_tape = self.outer_tapes[session]
            schedule = {**max_tape, "order": max_tape["order"][:step]}
            directory = self.run / "outer" / session
            if not train and not (directory / "complete.json").is_file():
                raise ValueError("all four outer refits must finish before any outer predictions")
            results[session] = fit(directory, self.data, schedule, (step,),
                                   {"budget_sha256": lock["sha256"], "kind": "outer", "session": session}, self.device)
        if len(PAIRS) * self.grid[-1] + sum(r["identity"]["updates"] for r in results.values()) > 1500:
            raise ValueError("aggregate optimizer budget exceeded")
        return results

    def outer_predictions(self, jobs, lock):
        views = {name: {} for name in VIEWS}
        for session, job in jobs.items():
            step = lock["selected"][session]["updates"]
            role = self.roles[f"{session}/OUTER_EVALUATION"]
            context = {"role_sha256": role["role_sha256"], "budget_sha256": lock["sha256"],
                       "checkpoint_sha256": job["checkpoints"][str(step)], "step": step}
            file = self.manifest / f"eval_{session}.json"
            if file.exists():
                result = checked(file)
                if result["context"] != context:
                    raise ValueError("outer predictions do not bind to the locked checkpoint")
            else:
                model = checkpoint_model(self.run / "outer" / session, job, step, self.device)
                raw = predict(model, self.data, (session,), self.device, diagnose=True)
                result = publish(file, {"context": context, "views": raw})
            if set(result["views"]) != set(VIEWS):
                raise ValueError("outer result is missing a predeclared view")
            expected = self.data.turns((session,))
            for view, rows in result["views"].items():
                validate_view(rows, expected)
                for row in rows:
                    uid = row["utterance_id"]
                    if uid in views[view]:
                        raise ValueError("duplicate OOF utterance")
                    views[view][uid] = {**row, **context, "outer_fold": session}
        return {key: [index[row["utterance_id"]] for row in self.data.rows] for key, index in views.items()}

    def execute(self):
        action = self.args.action
        if action == "split-preflight":
            return self.split_preflight()
        if action == "collect":
            return collect(self)
        split = self.check_split()
        if action == "gpu-preflight":
            return self.gpu_preflight(split)
        self.authorize(split)
        if self.args.formal and action in ("run-inner", "run-outer-fit", "resume") and not self.args.authorize_training:
            raise ValueError("explicit formal training authorization flag required")
        if self.args.formal and action in ("run-inner", "lock-budget", "evaluate-and-diagnose", "resume") and not self.args.authorize_evaluation:
            raise ValueError("explicit formal validation/evaluation authorization flag required")
        jobs = self.inner_jobs(train=action in ("run-inner", "resume"), stop_after=self.args.stop_after)
        if jobs is None:
            return self.status()
        if action == "run-inner":
            self.score_inner(jobs)
            self.event("inner_complete")
            return self.status()
        if action in ("lock-budget", "resume") and not (self.manifest / "budget_lock.json").exists():
            lock = self.budget(split, jobs)
        else:
            lock = self.locked_budget(split, jobs)
        if action == "lock-budget":
            return lock["selected"]
        outer = self.outer_jobs(lock, train=action in ("run-outer-fit", "resume"))
        if action == "run-outer-fit":
            self.event("outer_fit_complete")
            return self.status()
        views = self.outer_predictions(outer, lock)
        return evaluate_and_publish(self, views, jobs, outer, lock, split)


def plot_curves(destination, locked, fits, *, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    index = {}
    for field, label in (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("hard_nll", "Hard-label NLL")):
        fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
        for s in SESSIONS:
            views = [v for v in locked["views"] if v["outer"] == s]
            ax.plot(locked["grid"], [np.mean([v["metrics"][str(u)]["metrics"][field] for v in views])
                                     for u in locked["grid"]], marker="o", label=f"Outer {s}")
        ax.set(xlabel="Successful optimizer updates", ylabel=label)
        ax.legend()
        index[f"inner_{field}"] = "Equal-weight mean across inner validation Sessions for each outer fold"
        save_figure(destination, fig, f"inner_{field}", synthetic)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for s, record in fits.items():
        ax.plot([r["step"] for r in record["trajectory"]], [r["objective"] for r in record["trajectory"]],
                label=s, marker="." if synthetic else None)
    ax.set(xlabel="Successful optimizer updates", ylabel="L0 batch objective")
    ax.legend()
    index["fit_objective"] = "Outer fit L0 on the update batch"
    save_figure(destination, fig, "fit_objective", synthetic)
    plt.close(fig)
    write_json_atomic(destination / "figure_index.json", {"synthetic": synthetic, "descriptions": index})


def save_figure(path, fig, name, synthetic):
    if synthetic:
        fig.suptitle("Synthetic execution check")
    for extension in ("png", "svg"):
        fig.savefig(path / f"{name}.{extension}", dpi=150)


def export_setup(staging, batch, jobs, fits, lock, split):
    settings = {
        "protocol_manifest": batch.identity, "source_identity": batch.source, "data_identity": batch.data.certificate,
        "role_manifests": batch.roles, "budget_lock": lock, "split_preflight": split,
        "sampler_manifest": {"inner": batch.inner_tapes, "outer": {
            s: {**batch.outer_tapes[s], "order": batch.outer_tapes[s]["order"][:rec["identity"]["updates"]]}
            for s, rec in fits.items()}},
        "run_state": seal({**unseal(batch.state()), "phase": "analysis_complete"}),
        "outer_checkpoint_manifest": {name: {k: r[k] for k in ("identity", "checkpoints", "sha256")}
                                      for name, r in fits.items()},
        "test_access_counters": HOLD_RECORD,
        "gpu_preflight": checked(batch.manifest / "gpu_preflight.json") if batch.args.formal
        else {"status": "NOT_APPLICABLE_SYNTHETIC_CPU", **HOLD_RECORD},
        "resource_summary": {"training_seconds": sum(r["training_seconds"] for r in (*jobs.values(), *fits.values())),
                             "committed_updates": sum(r["identity"]["updates"] for r in (*jobs.values(), *fits.values())),
                             "jobs": {kind: {name: {k: rec[k] for k in ("training_seconds", "exposure")}
                                             for name, rec in records.items()}
                                      for kind, records in (("inner", jobs), ("outer", fits))}},
    }
    for name, info in settings.items():
        write_json_atomic(staging / (name + ".json"), info)
    csv_write(staging / "population.csv", batch.data.rows)
    csv_write(staging / "fold_roles.csv", [{"role": name, "dialogue_id": did, "role_sha256": record["role_sha256"]}
                                          for name, record in batch.roles.items() for did in record["dialogue_ids"]])
    for name, records in (("inner_trajectory", jobs), ("outer_fit_trajectory", fits)):
        csv_write(staging / (name + ".csv"), [{"trajectory": coord, **row} for coord, record in records.items()
                                              for row in record["trajectory"]])
    csv_write(staging / "inner_checkpoint_metrics.csv",
              [{"outer_fold": view["outer"], "validation_session": view["validation"], "pair": view["pair"],
                "updates": int(step), **info["metrics"]} for view in lock["views"] for step, info in view["metrics"].items()]
              + [{"outer_fold": s, "validation_session": "pooled", "updates": int(u), **val["metrics"]}
                 for s, records in lock["pooled_inner"].items() for u, val in records.items()])
    csv_write(staging / "inner_budget_selection.csv",
              [{"outer_fold": s, "updates": int(u), "selected": int(u) == record["updates"], **score}
               for s, record in lock["selected"].items() for u, score in record["session_mean_by_update"].items()])


def checksums(directory):
    found = {p.name for p in directory.iterdir() if p.is_file()}
    if found != EXPORTED:
        raise ValueError(f"export file set differs: {sorted(found ^ EXPORTED)}")
    (directory / "SHA256SUMS.txt").write_bytes(
        "".join(f"{sha256_file(directory / name)}  {name}\n" for name in sorted(found)).encode("ascii"))


def evaluate_and_publish(batch, views, jobs, fits, lock, split):
    batch.event("publishing_analysis", occurrences={key: len(rows) for key, rows in views.items()})
    if not batch.analysis.exists():
        staging = batch.analysis.with_name(f".{batch.args.batch_id}.{uuid4().hex[:8]}.analysis")
        staging.mkdir(parents=True)
        report(staging, views, batch.config)
        export_setup(staging, batch, jobs, fits, lock, split)
        plot_curves(staging, lock, fits, synthetic=batch.data.synthetic)
        checksums(staging)
        verify_files({name: (staging / name).read_bytes() for name in EXPORTED | {"SHA256SUMS.txt"}})
        staging.rename(batch.analysis)
    info = verify_files({name: (batch.analysis / name).read_bytes() for name in EXPORTED | {"SHA256SUMS.txt"}})
    if info["budget_sha256"] != lock["sha256"] or info["identity_sha256"] != json_identity(batch.identity):
        raise ValueError("existing analysis belongs to a different run or budget")
    batch.event("analysis_complete", **info)
    return info


def verify_files(files):
    if set(files) != EXPORTED | {"SHA256SUMS.txt"}:
        raise ValueError("archive is incomplete or contains unapproved entries")
    expected = "".join(f"{sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(EXPORTED))
    if files["SHA256SUMS.txt"].decode("ascii") != expected:
        raise ValueError("checksum verification failed")
    protocol = json.loads(files["protocol_manifest.json"])
    lock = json.loads(files["budget_lock.json"])
    pop = list(csv.DictReader(StringIO(files["population.csv"].decode("utf-8"))))
    role_manifests = json.loads(files["role_manifests.json"])
    grid = tuple(protocol["grid"])
    if (lock["run_identity"] != protocol or lock["roles"] != role_manifests
            or json_identity(role_manifests) != protocol["roles_sha256"]
            or lock["grid"] != list(grid) or grid != (GRID if protocol["mode"] == "formal" else SMOKE_GRID)
            or lock["selection_rule"] != list(RULE) or lock["selected"] != select_budget(lock["views"], grid)):
        raise ValueError("archive budget, role or selection identity mismatch")
    for name in ("budget_lock.json", "run_state.json", "split_preflight.json"):
        unseal(json.loads(files[name]))
    if (json.loads(files["test_access_counters.json"]) != HOLD_RECORD
            or json.loads(files["run_state.json"])["phase"] != "analysis_complete"):
        raise ValueError("archive Test HOLD or completion identity mismatch")
    counts = {s: sum(r["session"] == s for r in pop) for s in SESSIONS}
    ids = [row["utterance_id"] for row in pop]
    if (not ids or len(set(ids)) != len(ids) or any(not n for n in counts.values())
            or sum(counts.values()) != len(ids)
            or protocol["mode"] == "formal" and counts != {s: values[1] for s, values in COUNTS.items()}):
        raise ValueError("archive lacks exact four-fold OOF coverage")
    integers = ("position", "speaker_slot", "gold", "history_length", "same_history", "other_history", "previous_gold")
    parsed_pop = [{k: (int(r[k]) if r[k] else None) if k in integers else r[k] for k in r} for r in pop]
    if json_identity(parsed_pop) != protocol["population_sha256"]:
        raise ValueError("archive population CSV differs from certified ordered identity")
    fits = json.loads(files["outer_checkpoint_manifest.json"])
    for s in SESSIONS:
        identity = fits[s]["identity"]
        if identity["context"] != {"budget_sha256": lock["sha256"], "kind": "outer", "session": s}:
            raise ValueError("archived outer train job does not match the complete budget lock")
    oof = list(csv.DictReader(StringIO(files["oof_predictions.csv"].decode("utf-8"))))
    interventions = list(csv.DictReader(StringIO(files["intervention_predictions.csv"].decode("utf-8"))))
    if (len(interventions) != len(ids) * len(VIEWS) or not oof or
            [r for r in interventions if r["view"] == "FULL"] != oof):
        raise ValueError("FULL OOF differs from the diagnosed population")
    for view in VIEWS:
        rows = [r for r in interventions if r["view"] == view]
        if [{k: r[k] for k in e} for r, e in zip(rows, pop)] != pop or len(rows) != len(pop):
            raise ValueError("intervention output has an incomplete or unaligned OOF population")
        for row in rows:
            session = row["session"]
            step = str(lock["selected"][session]["updates"])
            logits = [float(row[k]) for k in SCORE_COLUMNS]
            if (row["outer_fold"] != session or row["step"] != step or row["budget_sha256"] != lock["sha256"]
                    or row["role_sha256"] != role_manifests[f"{session}/OUTER_EVALUATION"]["role_sha256"]
                    or row["checkpoint_sha256"] != fits[session]["checkpoints"][step] or not np.isfinite(logits).all()
                    or int(row["predicted"]) != int(np.argmax(logits))):
                raise ValueError("prediction has invalid fold, budget, checkpoint or logits")
    decoded = [{"gold": int(r["gold"]), "logits": [float(r[k]) for k in SCORE_COLUMNS], "session": r["session"]} for r in oof]
    recorded = json.loads(files["oof_metrics.json"])
    for s in (*SESSIONS, "pooled"):
        fresh = summary([r for r in decoded if s == "pooled" or r["session"] == s])["metrics"]
        if fresh != recorded[s]:
            raise ValueError("archived FULL metrics cannot be reproduced from logits")
    return {"oof_turns": len(ids), "intervention_turns": len(interventions), "budget_sha256": lock["sha256"],
            "identity_sha256": json_identity(protocol), "synthetic": protocol["mode"] == "synthetic"}


def verify(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != EXPORTED | {"SHA256SUMS.txt"}:
            raise ValueError("archive has invalid or duplicate members")
        result = verify_files({name: archive.read(name) for name in names})
    return {**result, "archive_sha256": sha256_file(path), "archive": path.as_posix()}


def collect(batch):
    state = batch.state()
    if not state or state["phase"] not in ("analysis_complete", "collected"):
        raise ValueError("collection requires an already published complete OOF analysis")
    directory = batch.analysis
    if not batch.archive.exists():
        staged = batch.archive.with_name(f".{batch.args.batch_id}.{uuid4().hex[:8]}.zip")
        with ZipFile(staged, "x", compression=ZIP_DEFLATED) as archive:
            for name in sorted(EXPORTED | {"SHA256SUMS.txt"}):
                archive.write(directory / name, name)
        verify(staged)
        staged.rename(batch.archive)
    info = verify(batch.archive)
    completed = next(e for e in reversed(state["events"]) if e["phase"] == "analysis_complete")
    if any(info[k] != completed[k] for k in completed if k != "phase"):
        raise ValueError("archive differs from the state of the published analysis")
    batch.event("collected", **info)
    return info


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    commands.add_parser("verify").add_argument("archive", type=Path)
    for action in ("split-preflight", "gpu-preflight", *STEPS, "resume", "status", "collect"):
        sub = commands.add_parser(action)
        mode = sub.add_mutually_exclusive_group(required=True)
        mode.add_argument("--synthetic", action="store_true")
        mode.add_argument("--formal", action="store_true")
        sub.add_argument("--experiment-date", required=True)
        sub.add_argument("--batch-id", required=True)
        sub.add_argument("--approved-head")
        sub.add_argument("--preflight-sha")
        sub.add_argument("--authorize-training", action="store_true")
        sub.add_argument("--authorize-evaluation", action="store_true")
        sub.add_argument("--projection-dir", type=Path, default=PROJECTION)
        sub.add_argument("--paired-archive", type=Path, default=HISTORY_PAIRED)
        sub.add_argument("--original-archive", type=Path, default=HISTORY_ORIGINAL)
        if action == "run-inner":
            sub.add_argument("--stop-after", type=int, help="synthetic interruption after this committed update")
        sub.set_defaults(stop_after=None)
    args = parser.parse_args(argv)
    if args.action not in ("plan", "verify", "status", "collect") and args.formal and (
            args.approved_head is None or len(args.approved_head) != 40
            or any(c not in "0123456789abcdef" for c in args.approved_head)):
        parser.error("formal preflight and runtime require --approved-head <full Git SHA>")
    if getattr(args, "stop_after", None) is not None and args.formal:
        parser.error("--stop-after is synthetic only")
    return args


def main(argv=None):
    args = parse(argv)
    config = recipe(ROOT)
    if args.action == "plan":
        result = plan(config)
    elif args.action == "verify":
        result = verify(args.archive)
    else:
        if args.synthetic:
            torch.set_num_threads(1)
        batch = Batch(args, config)
        if args.action == "status":
            result = batch.status()
        else:
            if args.action == "split-preflight":
                batch.manifest.mkdir(parents=True, exist_ok=True)
            with batch_lock(batch.manifest / "batch.lock"):
                try:
                    result = batch.execute()
                except Exception as error:
                    batch.event("failed", action=args.action, error_type=type(error).__name__, error=str(error))
                    raise
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
