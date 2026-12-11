"""Locked R05 Protocol A configuration."""

from pathlib import Path

import yaml

from models.experimental.v2_r05.model import CURRENT_WEIGHT, RATE
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

TASK, ARM, GROUP, SCHEMA = "R2-IMPLEMENTATION-005", "V2-R05", "merc_v2_r05", "multidag_cl_v2_r05"
BASE = "e0e39ed24b8687aa20568ac52da11b61f8864fca"
CONFIG = ROOT / "configs/experimental/v2_r05/seed100.yaml"
SYNTHETIC_ROOT = ROOT / "tmp/r2_implementation_005/runs"
EPOCHS, STEPS = TRAINING["epochs"], TRAINING["steps_per_epoch"]
UPDATES = EPOCHS * STEPS


def load_recipe(path=CONFIG):
    recipe = yaml.safe_load(Path(path).read_bytes())
    if not isinstance(recipe, dict) or type(recipe.get("enabled")) is not bool:
        raise ValueError("R05 requires an explicit boolean enabled switch")
    expected = {"schema": f"{SCHEMA}_recipe_v1", "task": TASK, "arm": ARM, "enabled": recipe["enabled"],
                "protocol": PROTOCOL, "protocol_b": "DIAGNOSTIC_AND_MECHANISM_ONLY", "test": "HOLD",
                "training": {**TRAINING, "dropout": .4, "total_updates": UPDATES},
                "transport": {"rate": RATE, "current_ce_weight": CURRENT_WEIGHT, "initialization_seed": 100000505},
                "output": {"root": "outputs", "experiment_date": None, "experiment_group": GROUP}}
    if json_identity(recipe) != json_identity(expected):
        raise ValueError("configuration differs from the frozen R05 recipe")
    return recipe
