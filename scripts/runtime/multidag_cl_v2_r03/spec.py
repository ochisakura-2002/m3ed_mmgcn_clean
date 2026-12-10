"""Versioned V2-R03 recipe. The enable switch is the only scientific control."""

from pathlib import Path

import yaml

from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

TASK = "R2-IMPLEMENTATION-003"
ARM = "V2-R03"
GROUP = "merc_v2_r03"
SCHEMA = "multidag_cl_v2_r03"
CONFIG = ROOT / "configs/multidag_cl/v2_r03/seed100.yaml"
SYNTHETIC_ROOT = ROOT / "tmp/r2_implementation_003/runs"
EPOCHS, STEPS = TRAINING["epochs"], TRAINING["steps_per_epoch"]
UPDATES = EPOCHS * STEPS
REFERENCE_WEIGHT = SAME_WEIGHT = TAU = 0.10


def load_recipe(path=CONFIG):
    recipe = yaml.safe_load(Path(path).read_bytes())
    if not isinstance(recipe, dict) or type(recipe.get("enabled")) is not bool:
        raise ValueError("V2-R03 requires an explicit boolean enabled switch")
    expected = {"schema": f"{SCHEMA}_recipe_v1", "task": TASK, "arm": ARM, "enabled": recipe["enabled"],
                "protocol": PROTOCOL, "protocol_b": "DIAGNOSTIC_AND_MECHANISM_ONLY", "test": "HOLD",
                "training": {**TRAINING, "dropout": 0.4, "total_updates": UPDATES},
                "history_margin": {"reference_weight": REFERENCE_WEIGHT, "same_history_weight": SAME_WEIGHT, "tau": TAU},
                "output": {"root": "outputs", "experiment_date": None, "experiment_group": GROUP}}
    if json_identity(recipe) != json_identity(expected):
        raise ValueError("configuration differs from the frozen V2-R03 recipe")
    return recipe
