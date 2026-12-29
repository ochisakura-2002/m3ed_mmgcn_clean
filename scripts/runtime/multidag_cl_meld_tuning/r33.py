"""Prespecified MELD W30 interventions and paired single-factor comparisons."""
from statistics import mean

import torch
import yaml

from scripts.runtime.multidag_cl_paper_validation import training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, inside, require
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import r31, r32, r33_diagnostics

CONFIG = "configs/multidag_cl/meld_tuning/r33.yaml"
ENTRY = "scripts/workflows/benchmarks/meld_r33.sh"
PLAN_SHA = "9b2d1450771973747b4bafbf95d81d9646dfcdf062224be6cc71f7d8829f1ef4"


def spec():
    obj = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(mr.digest(obj) == PLAN_SHA and obj["control"] == "R31_W30", "R33 plan drift")
    return obj


def arms_for(w30, tiny):
    cfg = spec()
    base = dict(w30, **cfg["defaults"])
    singles = {**cfg["neutral"], **cfg["visibility"]}
    arms = {"baseline": base}
    arms.update({k: dict(base, **delta) for k, delta in singles.items()})
    for n in cfg["cross_neutral"]:
        for v in cfg["cross_visibility"]:
            arms[n + "_" + v] = dict(base, **singles[n], **singles[v])
    require(len(arms) == len({mr.digest(hp) for hp in arms.values()}) == 29, "duplicate R33 setting")
    if tiny:
        return {m: arms[m] for m in ("baseline", "N10", "B20", "M50", "F125", "B20_M50")}
    return arms


def recipe(parent, tiny):
    w30 = r31.recipe(parent, False)["arms"]["W30"]
    plan = dict(parent, **spec())
    plan.update(arms=arms_for(w30, False), control_reference=r32.spec()["control_reference"])
    a, b = plan["screen_seeds"], plan["confirm_seeds"]
    require(set(plan["control_reference"]) == {str(s) for s in a+b}
            and len(a)*len(plan["arms"]) + len(b)*(1+plan["top_k"]) == plan["fits"]
            and plan["fits"]*plan["epochs"]*plan["updates_per_epoch"] == plan["updates"],
            "R33 reference or budget mismatch")
    if tiny:
        plan.update(arms=arms_for(w30, True), screen_seeds=[42], confirm_seeds=[],
                    fits=6, updates=24, epochs=2, top_k=3,
                    updates_per_epoch=2, batch_size=3, synthetic=True, control_reference={})
    return plan


def promote(plan, ranking):
    """Greedy bundles preserve each combination's two single-factor controls."""
    require(len(ranking) == len(set(ranking)) and set(ranking) == set(plan["arms"]) - {"baseline"},
            "incomplete R33 candidate rank")
    chosen = []
    for arm in ranking:
        needed = [arm]
        if "_" in arm:
            needed.extend(arm.split("_"))
        additions = [m for m in needed if m not in chosen]
        if len(chosen) + len(additions) <= plan["top_k"]:
            chosen.extend(additions)
    require(len(chosen) == plan["top_k"], "incomplete R33 panel")
    return [m for m in ranking if m in chosen]


def control_replay(rec, data, device, root, build):
    """Optional prior W30 replay on Dev, strictly before training. Never initializes a fit."""
    plan, info = r31.plan_of(rec), rec["meld"]
    groups = r33_diagnostics.strata(data["dev"], info)
    prior, missing = {}, []
    for seed in rec["seed_list"]:
        path = inside(root / "baseline" / f"s{seed}" / "best.pt", root)
        if not path.exists():
            missing.append(seed)
            continue
        ref = plan["control_reference"][str(seed)]
        require(path.is_file() and sha256_file(path) == ref["weight_sha256"],
                f"Prior W30 checkpoint changed s{seed}")
        model = build(rec, "baseline", seed)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        deploy = model.eval().deployment().to(device).eval()
        _, scores = validation.evaluate(deploy, "meld", data, rec, device)
        prior["baseline", seed] = dict(best=scores, selected=ref["epoch"])
        del deploy, model
    # No individual scores or grouping codes leave the server.
    if prior:
        r33_diagnostics.tables(groups, info, prior)
    return dict(replayed={str(s): mr.digest(r["best"]) for (_, s), r in prior.items()},
                unavailable=missing, updates=0)


def audit_controls(rec, checks, results):
    """All five W30 fits must pass before the first intervention."""
    seeds = rec["seed_list"]
    require(set(results) == {("baseline", s) for s in seeds}, "incomplete W30 diagnostic panel")
    ref = checks["w30_dev"]
    require(set(ref["replayed"]).isdisjoint(map(str, ref["unavailable"]))
            and sorted([int(s) for s in ref["replayed"]] + ref["unavailable"]) == seeds,
            "incomplete W30 replay record")
    for s, digest in ref["replayed"].items():
        require(mr.digest(results["baseline", int(s)]["best"]) == digest, "W30 Dev replay changed")
    tables = r33_diagnostics.tables(None, rec["meld"], results)
    scores = [r["history"][r["selected"]-1]["dev"] for r in results.values()]
    summary = dict(seeds=seeds, weighted_f1_pct=100*mean(d["weighted_f1"] for d in scores),
                   neutral_to_other=mean(sum(d["confusion"][0][1:]) for d in scores),
                   other_to_neutral=mean(sum(row[0] for row in d["confusion"][1:]) for d in scores),
                   tables_sha256=mr.digest(tables))
    return summary


def contrasts(plan, panels, rows, metrics):
    """Same-seed 2x2 contrasts on each panel, using unrounded selected scores."""
    out = []
    for panel, (modes, seeds) in panels.items():
        for mode in modes:
            if "_" not in mode:
                continue
            n, v = mode.split("_")
            require(n in modes and v in modes and n in plan["neutral"] and v in plan["visibility"],
                    "combination missing its single controls")
            for key in metrics:
                terms = []
                for seed in seeds:
                    both, neutral, visual, base = (rows[m, seed][key] for m in (mode, n, v, "baseline"))
                    terms.append((both-base, both-visual, both-neutral, both-visual-neutral+base))
                delta, add_n, add_v, interaction = (100*mean(col) for col in zip(*terms))
                out.append(dict(panel=panel, mode=mode, neutral=n, visibility=v, metric=key,
                                seeds=seeds, joint_minus_w30_pp=delta, joint_minus_visual_pp=add_n,
                                joint_minus_neutral_pp=add_v, interaction_pp=interaction))
    return out
