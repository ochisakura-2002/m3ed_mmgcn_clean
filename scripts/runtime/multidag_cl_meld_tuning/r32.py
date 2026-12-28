"""R32 MELD-only refinement of the verified R31 W30 control."""
import yaml

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from . import r31, variants

CONFIG = "configs/multidag_cl/meld_tuning/r32.yaml"
ENTRY = "scripts/workflows/benchmarks/meld_r32_r37.sh"
PLAN_SHA = "e0c6ab652ab3061da87271fbfa7776bd718d8b99658000623e5e8371512f2ffb"


def spec():
    obj = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(mr.digest(obj) == PLAN_SHA and obj["control"] == "R31_W30", "R32 plan drift")
    return obj


def arms_for(w30, tiny):
    base = dict(w30, delay=0, late_beta=w30["beta"])
    settings = {name: {**base, **overrides} for name, overrides in spec()["arms"].items()}
    if tiny:
        return {m: settings[m] for m in ("baseline", "W30_M50", "W30_after3", "W325", "W30_lr45")}
    return settings


def recipe(parent, tiny):
    previous = r31.recipe(parent, False)
    plan = {**parent, **spec()}
    plan["arms"] = arms_for(previous["arms"]["W30"], tiny)
    if tiny:
        plan.update(screen_seeds=[42], confirm_seeds=[], fits=5, updates=20, epochs=2,
                    updates_per_epoch=2, batch_size=3, synthetic=True, control_reference={})
    screen, fresh = plan["screen_seeds"], plan["confirm_seeds"]
    require((tiny or set(plan["control_reference"]) == {str(s) for s in screen + fresh})
            and len(screen)*len(plan["arms"]) + len(fresh)*(1+plan["top_k"]) == plan["fits"]
            and plan["fits"]*plan["epochs"]*plan["updates_per_epoch"] == plan["updates"],
            "R32 reference or budget mismatch")
    return plan


def exponent(hp, epoch):
    if epoch <= hp["delay"]:
        return 0.
    return hp["beta"] if epoch <= hp["decay_after"] else hp["late_beta"]


def objective(rec, hp, model, args, labels, index):
    epoch = 1 + index // rec["meld"]["steps"]
    beta = exponent(hp, epoch)
    counts = rec["meld_train_counts"]
    if hp["mix"] == 0 and beta in (0., .15, .30):
        return variants.objective(model, args, labels, index, beta, counts)
    # The full arm, including mix, is checked against the pinned recipe in training._job.
    require(beta in (.20, .25, .275, .30, .325, .35, .40), "unregistered R32 beta")
    return variants.weighted_main(model, args, labels, index, beta, counts)
