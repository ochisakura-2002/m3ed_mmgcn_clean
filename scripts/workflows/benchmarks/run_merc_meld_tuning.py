"""Run the fixed two-stage MELD sweep on one GPU. Each seed and arm runs at most once."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
from statistics import mean

import torch
import torch.distributed.nn  # noqa: F401  Keep generated module inventory stable.

from scripts.runtime.multidag_cl_meld_tuning import evidence, r31, r33, report, training
from scripts.runtime.multidag_cl_paper_validation import freeze
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, durable_json, git_head, inside, require
from scripts.runtime.multidag_cl_role_history.evidence import check_bound_sources
from scripts.runtime.multidag_cl_seed_study.training import initial_stream
from scripts.runtime.multidag_cl_supplement import bundle, inputs, replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths


def _panel(args):
    panels = [k for k in ("r31", "r32", "r33", "r34") if getattr(args, k, False)]
    require(len(panels) <= 1, "choose one MELD panel")
    return panels[0] if panels else "r30"


def _options(panel):
    return dict(local=panel == "r31", refine=panel == "r32", expand=panel == "r33", generalize=panel == "r34")


def paths_for(args):
    panel = _panel(args)
    if args.synthetic_dir is None:
        evidence.guard(args.candidate_head)
        base = inside(ROOT / "outputs", ROOT)
    else:
        base = inside(args.synthetic_dir, ROOT / "tmp")
        prefix = panel + "_synthetic_"
        require(base.parent == ROOT / "tmp" and base.name.startswith(prefix)
                and not args.candidate_head and not args.projection_sha, "bad synthetic directory")
    date, group, batch = {
        "r30": ("20261227", "merc_meld_tuning_24", "r30_meld_24"),
        "r31": ("20261228", "merc_meld_local", "r31_meld"),
        "r32": ("20261228", "merc_meld_refine", "r32_meld"),
        "r33": ("20261229", "merc_meld_r33", "r33_meld"),
        "r34": ("20261229", "merc_meld_r34", "r34_meld"),
    }[panel]
    paths = resolve_output_paths(output_base=base, experiment_date=date,
                                 experiment_group=group, batch_id=batch)
    for path in (paths.runs_root, paths.manifest_root, paths.analysis_root):
        inside(path, base)
    return paths


def audit_without_meld(root):
    """Accept IEMOCAP Dev and both interfaces even if MELD features are unavailable."""
    frozen = evidence.stage()
    rec, data, opts = inputs.prepare(False, root, replay.ARCHIVE, dataset="iemocap")
    spec = freeze.manifest()
    ref = spec["iemocap"]
    require(rec["frozen"] == frozen and opts["data"]["sha256"] == ref["sha256"]
            and opts["data"]["row_order_identity_sha256"] == ref["row_order_identity_sha256"]
            and mr.digest(opts["tape"]) == ref["tape_sha256"], "IEMOCAP freeze or source mismatch")
    trial = freeze.IemoTrial(data["iemocap"], "shared", data=opts["data"], head=spec["head"],
                             synthetic=False, binding=spec["binding_sha256"], tape=opts["tape"])
    require(trial.experiment == ref["identity"] and
            {k:v["sha256"] for k,v in trial.pairing["population"].items()} == ref["population"],
            "R16 IEMOCAP identity changed")
    trial.model.load_state_dict(freeze.load_model(freeze.DEST, "iemocap").state_dict(), strict=True)
    out = trial.endpoint_report()
    verified = freeze._check_replay(spec, "iemocap", out["metrics"], out["predictions"])
    freeze.load_model(freeze.DEST, "meld")
    check_bound_sources(rec)
    return dict(r16_files=frozen["files"], iemocap=verified, meld="strict state only, Dev pending",
                head=git_head(), updates=0, hold=rec["hold"])


def screen_order(plan):
    arms = ["baseline"] + sorted(set(plan["arms"]) - {"baseline"})
    return [(m,s) for m in arms for s in plan["screen_seeds"]]


def choose(plan, results):
    require(set(screen_order(plan)) <= results.keys(), "incomplete screening panel")

    def rank(mode):
        runs = [results[mode,s] for s in plan["screen_seeds"]]
        best = [run["history"][run["selected"]-1]["dev"] for run in runs]
        return -mean(x["weighted_f1"] for x in best), mean(x["loss"] for x in best), mode

    ranking = sorted(set(plan["arms"]) - {"baseline"}, key=rank)
    if plan.get("promotion") == "ranked_with_single_factor_parents":
        return r33.promote(plan, ranking)
    return ranking[:plan["top_k"]]


def brief(state, rec):
    plan = r31.plan_of(rec)
    return dict(phase=state["phase"], synthetic=rec["synthetic"], test="HOLD", head=rec["head"],
                pending=state["pending"], completed=len(state["completed"]), finalists=state["finalists"],
                fits=plan["fits"], updates_planned=plan["updates"], sha256=state.get("sha256"))


def initialize(paths, files, args, tiny, device):
    root = paths.experiment_root
    require(not paths.runs_root.exists(), "unregistered runs already present")
    panel = _panel(args)
    rec, data, opts = evidence.prepare(tiny, root, args.projection_sha, **_options(panel))
    free = shutil.disk_usage(root).free
    # Allow two extra FP32 EMA copies in alternating slots for the R34 panel.
    budget = (52 if panel == "r34" else 44) * rec["meld"]["sizes"]["shared"] * r31.plan_of(rec)["fits"] + (2 << 30)
    require(tiny or free >= budget, f"need {budget} free bytes")
    env = {k:v for k,v in rec["environment"].items() if k in (
        "python", "torch", "torch_cuda", "packages", "gpu", "gpu_driver", "cudnn", "torch_threads",
        "torch_deterministic_algorithms", "cuda_matmul_allow_tf32", "cudnn_allow_tf32")}
    checks = dict(free=free, budget=budget, parameters=rec["meld"]["sizes"]["shared"],
                  probe=evidence.probe(rec, data["meld"], device), environment=env)
    if panel != "r30":
        checks["train_class_counts"] = rec["meld_train_counts"]
    if not tiny:
        checks["frozen_files"] = rec["frozen"]["files"]
        if panel != "r30":
            spec = freeze.manifest()
            require({k: mr.population(rows) for k, rows in data["meld"].items()} == spec["meld"]["population"],
                    "MELD Train/Dev identity changed")
            model = freeze.load_model(freeze.DEST, "meld", device)
            metrics, rows = mr.evaluate(model, data["meld"]["dev"], spec["meld"]["batch_size"], device)
            checks["replay"] = dict(meld=freeze._check_replay(spec, "meld", metrics, rows))
            checks["r30_lr_low" if panel == "r31" else "r31_w30"] = r31.plan_of(rec)["control_reference"]
        else:
            checks["replay"] = freeze.verify_replay(freeze.DEST, data["iemocap"], opts, data["meld"], device=device)
            refs = replay.references()[1]
            checks["r19"] = {str(s): dict(epoch=refs["meld","shared",s]["epoch"],
                                          logits_sha256=refs["meld","shared",s]["logits_sha256"])
                              for s in rec["seed_list"]}
    if panel in ("r33", "r34"):
        # The previous tree is read-only. Missing W30 checkpoints can be regenerated
        # in this panel. A hash mismatch must stop before the first update.
        prior = "20261229/merc_meld_r33/runs" if panel == "r34" else "20261228/merc_meld_refine/runs"
        previous = root.parent.parent / prior if not tiny else root / "synthetic_previous"
        checks["w30_dev"] = r33.control_replay(rec, data["meld"], device, previous, training.build)
        print(panel.upper() + "_W30_PREFLIGHT", json.dumps(checks["w30_dev"]), flush=True)
    check_bound_sources(rec)
    statefile, record, proof = files
    durable_json(record, rec)
    durable_json(proof, checks)
    state = dict(phase="READY", head=rec["head"], pending=None, completed=[], finalists=[],
                 hashes={p.name:sha256_file(p) for p in (record,proof)})
    durable_json(statefile, state)
    return dict(brief(state, rec), updates=0, replay=checks.get("replay"), inputs=rec["supplement_inputs"])


def paired_check(mode, seed, result, baseline, checks, tiny):
    if mode == "baseline":
        if not tiny and ("r30_lr_low" in checks or "r31_w30" in checks):
            key, title = ("r31_w30", "R31 W30") if "r31_w30" in checks else ("r30_lr_low", "R30 lr_low")
            ref = checks[key][str(seed)]
            require(result["selected"] == ref["epoch"] and result["best_sha256"] == ref["weight_sha256"],
                    f"{title} replay mismatch s{seed}. Stop before comparing candidates.")
        elif not tiny:
            ref = checks["r19"][str(seed)]
            require(result["selected"] == ref["epoch"] and mr.digest(result["best"]) == ref["logits_sha256"],
                    f"R19 shared replay mismatch s{seed}. Stop before comparing candidates.")
        return

    def tape(fit):
        return [(s["batch"],s["targets"],s["rng_in"],s["rng_out"])
                for row in fit["history"] for s in row["steps"]]
    require(baseline["identity"]["initial"] == result["identity"]["initial"]
            and tape(result) == tape(baseline), f"unpaired initialization, batches or RNG: {mode}/s{seed}")


def batch(paths, statefile, rec, checks, state, device, inputs_for_training=None, pause=False):
    plan, tiny, results = r31.plan_of(rec), rec["synthetic"], {}
    expanded = "r33" in rec or "r34" in rec
    if ("r32" in rec or expanded) and not tiny:
        require(checks.get("r31_w30") == plan["control_reference"], "missing R31 W30 controls")
    if "r31" in rec and not tiny:
        require(checks.get("r30_lr_low") == plan["control_reference"], "missing R30 lr_low controls")
    running = inputs_for_training is not None
    require(not pause or (running and tiny), "synthetic pause only")
    if running:
        data, opts = inputs_for_training
        streams = {s:initial_stream(data, opts, s) for s in rec["seed_list"]}
    jobs = screen_order(plan)
    phases = ("control", "screen", "confirm") if expanded else ("screen", "confirm")
    for phase in phases:
        if phase == "control":
            jobs = [("baseline", s) for s in rec["seed_list"]]
        if phase == "screen" and expanded:
            summary = r33.audit_controls(rec, checks, results)
            if running and "control_diagnostics" not in state:
                state["control_diagnostics"] = summary
                durable_json(statefile, state)
            require(state.get("control_diagnostics") == summary, "W30 diagnostics changed")
            print("R34_W30_VERIFIED" if "r34" in rec else "R33_W30_VERIFIED", json.dumps(summary), flush=True)
            jobs = [(m, s) for m, s in screen_order(plan) if m != "baseline"]
        if phase == "confirm":
            finalists = choose(plan, results)
            if not state["finalists"] and running:
                state.update(finalists=finalists)
                durable_json(statefile, state)
            require(finalists == state["finalists"], "selection changed")
            modes = finalists if expanded else ["baseline", *finalists]
            jobs = [(m,s) for m in modes for s in plan["confirm_seeds"]]
        for mode, seed in jobs:
            i, name = len(results), f"{mode}/s{seed}"
            folder = inside(paths.runs_root / name, paths.runs_root)
            fp = inside(folder / "result.json", folder)
            new = i == len(state["completed"])
            if new:
                require(running and state["pending"] in (None, name), "incomplete run or invalid next job")
                state.update(phase="RUNNING", pending=name)
                durable_json(statefile, state)
                print(f"[{phase} {i+1}/{plan['fits']}] {name}",flush=True)
                training.fit(folder, mode, seed, data["meld"], rec, device, streams[seed])
            else:
                require(state["completed"][i] == [name,sha256_file(fp)], "result order or content changed")
            result = training.read_result(folder, rec, mode, seed)
            paired_check(mode, seed, result, results.get(("baseline",seed)), checks, tiny)
            results[mode,seed] = result
            if new:
                state["completed"].append([name,sha256_file(fp)])
                state["pending"] = None
                durable_json(statefile, state)
                if pause:
                    return brief(state, rec)
    require(len(state["completed"]) == len(results) == plan["fits"] and state["pending"] is None
            and sum(len(h["steps"]) for v in results.values() for h in v["history"]) == plan["updates"],
            "incomplete or additional jobs")
    check_bound_sources(rec)
    if running:
        state["phase"] = "COMPLETE"
        durable_json(statefile, state)
        return brief(state, rec)
    return results


def workflow(args):
    action, tiny = args.action, args.synthetic_dir is not None
    panel = _panel(args)
    require(panel == "r30" or action != "check-frozen", "use preflight for MELD verification")
    require(not args.stop_after_one or (tiny and action == "run"), "synthetic pause only")
    require(not args.projection_sha or action == "preflight", "set projection only at preflight")
    torch.set_num_threads(1 if tiny else 24)
    paths = paths_for(args)
    device = torch.device("cpu" if tiny else "cuda:0")
    if not tiny and action not in ("collect","status"):
        torch.cuda.set_per_process_memory_fraction(.8, 0)
    man = paths.manifest_root
    if action in ("check-frozen","preflight"):
        man.mkdir(parents=True, exist_ok=True)
    files = [inside(man/(name+".json"), man) for name in ("state", "receipt", "preflight")]
    statefile, record, proof = files
    target = inside(paths.analysis_root / f"{panel}_meld.zip", paths.experiment_root)
    with nullcontext() if action == "status" else batch_lock(inside(man / f"{panel}.lock", man)):
        if action == "check-frozen":
            require(not tiny, "originals required")
            return audit_without_meld(paths.experiment_root)
        if action == "preflight" and not statefile.exists():
            return initialize(paths, files, args, tiny, device)
        require(statefile.is_file(), "run preflight first")
        state = json.loads(statefile.read_bytes())
        require(state["head"] == git_head() and state["hashes"] ==
                {p.name:sha256_file(p) for p in (record,proof)}, "changed head or receipt")
        rec, checks = (json.loads(p.read_bytes()) for p in (record,proof))
        require(rec["synthetic"] is tiny and rec["head"] == state["head"]
                and panel in rec and r31.plan_of(rec) == evidence.recipe(tiny, **_options(panel))
                and rec["binding_sha256"] == mr.digest({k:v for k,v in rec.items() if k!="binding_sha256"}),
                "changed binding or plan")
        if action == "status":
            return brief(state,rec)
        if state["phase"] == "ARCHIVED":
            return bundle.verify(target,state["sha256"])
        check_bound_sources(rec)
        if action == "collect":
            require(state["phase"] == "COMPLETE", "resume incomplete batch before collecting")
            results = batch(paths, statefile, rec, checks, state, device)
            target.parent.mkdir(parents=True, exist_ok=True)
            info = report.collect(target, rec, checks, state, results)
            state.update(phase="ARCHIVED",sha256=info["sha256"])
            durable_json(statefile,state)
            return info
        if state["phase"] == "COMPLETE":
            return brief(state,rec)
        approved = rec["supplement_inputs"]["meld"].get("manifest_sha256")
        require(action != "preflight" or args.projection_sha == approved, "different projection requested")
        current, data, opts = evidence.prepare(tiny, paths.experiment_root, approved, **_options(panel))
        require(current == rec, "source, environment or projection drift")
        if action == "preflight":
            return dict(brief(state, rec), updates=0, replay=checks.get("replay"))
        return batch(paths,statefile,rec,checks,state,device,(data,opts),args.stop_after_one)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check-frozen","preflight","run","resume","status","collect"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--r34", action="store_true", help="MELD W30 generalization trials")
    group.add_argument("--r33", action="store_true", help="MELD neutral and visibility controls")
    group.add_argument("--r32", action="store_true", help="W30 refinement")
    group.add_argument("--r31", action="store_true", help="isolated lr_low and four MELD variants")
    parser.add_argument("--candidate-head")
    parser.add_argument("--projection-sha")
    parser.add_argument("--synthetic-dir",type=Path)
    parser.add_argument("--stop-after-one",action="store_true")
    print(json.dumps(workflow(parser.parse_args()), indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
