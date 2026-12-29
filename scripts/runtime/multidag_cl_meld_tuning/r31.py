"""R31 is a separate panel of single-variable MELD experiments against R30 lr_low."""
import torch
import yaml

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require

CONFIG = "configs/multidag_cl/meld_tuning/r31.yaml"
ENTRY = "scripts/workflows/benchmarks/meld_r31.sh"
PLAN_SHA = "cb66f2e35cc4b69d82a79b44731bd6a9d7b14130a93020a7d43a80b27a111a8e"


def plan_of(rec):
    keys = [k for k in ("r30", "r31", "r32", "r33", "r34") if k in rec]
    require(len(keys) == 1, "expected exactly one MELD plan")
    return rec[keys[0]]


def _spec():
    spec = yaml.safe_load((ROOT / CONFIG).read_bytes())
    require(mr.digest(spec) == PLAN_SHA and spec["control"] == "lr_low", "R31 plan drift")
    return spec


def arms_for(base, spec=None):
    if spec is None:
        spec = _spec()
    return {name: {**base, **switches} for name, switches in spec["arms"].items()}


def recipe(parent, tiny):
    spec = _spec()
    base = parent["arms"][spec["control"]]
    plan = {**parent, **spec}
    plan["arms"] = arms_for(base, spec)
    screen, fresh = plan["screen_seeds"], plan["confirm_seeds"]
    require(set(spec["control_reference"]) == {str(s) for s in screen + fresh}
            and len(screen)*len(plan["arms"]) + len(fresh)*(1+plan["top_k"]) == plan["fits"]
            and plan["fits"]*plan["epochs"]*plan["updates_per_epoch"] == plan["updates"],
            "R31 control or budget mismatch")
    if tiny:
        plan.update(screen_seeds=[42], confirm_seeds=[], fits=5, updates=20, epochs=2,
                    updates_per_epoch=2, batch_size=3, synthetic=True, control_reference={})
    return plan


def train_counts(train, info, tiny):
    # Projection rows contain exactly the unpadded utterances of a single dialogue.
    labels = torch.cat([row["labels"] for row in train])
    require(labels.ndim == 1 and labels.numel() == info["counts"]["train"][1]
            and bool(((labels >= 0) & (labels < 7)).all()), "invalid MELD Train labels")
    counts = torch.bincount(labels, minlength=7).tolist()
    require(tiny or all(counts), "missing class in the MELD Train projection")
    return counts
