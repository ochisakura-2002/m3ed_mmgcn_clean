"""R34: generalization trials on the W30 MELD control."""
from statistics import mean

import yaml

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from . import r31, r32

CONFIG = "configs/multidag_cl/meld_tuning/r34.yaml"
ENTRY = "scripts/workflows/benchmarks/meld_r34.sh"
PLAN_SHA = "19b53c996aaa48a59f588545fd8d71a6f3215d562ef9c0cb579568fb3a8c82f3"


def spec():
    cfg = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(mr.digest(cfg) == PLAN_SHA and cfg["control"] == "R31_W30", "R34 plan drift")
    return cfg


def arms_for(w30, tiny):
    cfg = spec()
    base = dict(w30, **cfg["defaults"])
    singles = cfg["singles"]
    require(all(len(d) == 1 and "_" not in name and d.keys() <= base.keys()
                for name, d in singles.items()), "invalid R34 single")
    arms = {"baseline": base, **{k: dict(base, **delta) for k, delta in singles.items()}}
    for key in cfg["combinations"]:
        a, b = key.split("_")
        require(a in singles and b in singles and singles[a].keys().isdisjoint(singles[b]),
                "invalid or overlapping R34 pair")
        arms[key] = dict(base, **singles[a], **singles[b])
    require(len(arms) == len({mr.digest(h) for h in arms.values()}) == 49, "duplicate R34 setting")
    if tiny:
        names = ("baseline", "L03", "E98", "C03", "D45", "Skip", "Skip_E98", "C03_D45")
        return {m: arms[m] for m in names}
    return arms


def recipe(parent, tiny):
    w30 = r31.recipe(parent, False)["arms"]["W30"]
    plan = dict(parent, **spec())
    plan.update(arms=arms_for(w30, False), control_reference=r32.spec()["control_reference"])
    a, b = plan["screen_seeds"], plan["confirm_seeds"]
    require(len(set(a+b)) == len(a+b) == 5 and set(plan["control_reference"]) == {str(s) for s in a+b}
            and len(a)*len(plan["arms"]) + len(b)*(1+plan["top_k"]) == plan["fits"]
            and plan["fits"]*plan["epochs"]*plan["updates_per_epoch"] == plan["updates"],
            "R34 reference or budget mismatch")
    if tiny:
        plan.update(arms=arms_for(w30, True), screen_seeds=[42], confirm_seeds=[],
                    fits=8, updates=32, epochs=2, top_k=3,
                    updates_per_epoch=2, batch_size=3, synthetic=True, control_reference={})
    return plan


def contrasts(plan, panels, rows, metrics):
    """Report paired full-Dev differences, using both single interventions in each 2x2."""
    out = []
    for panel, (modes, seeds) in panels.items():
        for mode in modes:
            if mode not in plan["combinations"]:
                continue
            a, b = mode.split("_")
            require(a in modes and b in modes, "R34 missing single-factor comparison")
            for key in metrics:
                terms = []
                for seed in seeds:
                    joint, x, y, base = (rows[m, seed][key] for m in (mode, a, b, "baseline"))
                    terms.append((joint-base, joint-x, joint-y, joint-x-y+base))
                diff, dx, dy, interaction = (100*mean(col) for col in zip(*terms))
                out.append(dict(panel=panel, mode=mode, single_a=a, single_b=b, metric=key,
                                seeds=seeds, joint_minus_w30_pp=diff, joint_minus_a_pp=dx,
                                joint_minus_b_pp=dy, interaction_pp=interaction))
    return out


def audit_rows(plan, results):
    """Identify evaluation weights and compare EMA runs to the matched live trajectory."""
    rows = []
    for (mode, seed), run in sorted(results.items()):
        hp = plan["arms"][mode]
        decay = hp["ema"]
        reference, match = "", ""
        if decay:
            # An EMA combination always has the corresponding non-EMA arm.
            plain = dict(hp, ema=0.)
            reference, = [name for name, setting in plan["arms"].items() if setting == plain]
            other = results[reference, seed]
            match = [r["steps"] for r in run["history"]] == [r["steps"] for r in other["history"]]
        rows.append(dict(mode=mode, seed=seed, selected_epoch=run["selected"], **hp,
                         evaluation="ema" if decay else "live", matched_live=reference,
                         same_training_steps=match,
                         ema_updates=sum(len(r["steps"]) for r in run["history"]) if decay else 0))
    return rows
