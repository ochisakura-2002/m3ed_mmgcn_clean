"""Identity of the sole frozen Protocol A R04 candidate."""

from pathlib import Path

import yaml

from models.experimental.v2_r04.model import PRIVATE_SEED, RANK
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

TASK, ARM, GROUP, SCHEMA = "R2-IMPLEMENTATION-004", "V2-R04", "merc_v2_r04", "multidag_cl_v2_r04"
CONFIG = ROOT / "configs/multidag_cl/v2_r04/seed100.yaml"
SYNTHETIC_ROOT = ROOT / "tmp/r2_implementation_004/runs"
EPOCHS, STEPS = TRAINING["epochs"], TRAINING["steps_per_epoch"]
UPDATES = EPOCHS * STEPS


def load_recipe(path=CONFIG):
    recipe = yaml.safe_load(Path(path).read_bytes())
    if not isinstance(recipe, dict) or type(recipe.get("enabled")) is not bool:
        raise ValueError("R04 requires an explicit boolean enabled switch")
    expected = {"schema": f"{SCHEMA}_recipe_v1", "task": TASK, "arm": ARM, "enabled": recipe["enabled"],
                "protocol": PROTOCOL, "protocol_b": "DIAGNOSTIC_AND_MECHANISM_ONLY", "test": "HOLD",
                "training": {**TRAINING, "dropout": 0.4, "total_updates": UPDATES},
                "source_condition": {"rank": RANK, "initialization_seed": PRIVATE_SEED},
                "output": {"root": "outputs", "experiment_date": None, "experiment_group": GROUP}}
    if json_identity(recipe) != json_identity(expected):
        raise ValueError("configuration differs from the frozen R04 recipe")
    return recipe
