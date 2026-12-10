"""Locked V2-R02-CS recipe and identity of the previous sampler export."""

from pathlib import Path

import yaml

from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_v2_r01_r.spec import ROOT, PROTOCOL
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

TASK = "R2-IMPLEMENTATION-002"
ARM = "V2-R02-CS"
GROUP = "merc_v2_r02_cs"
CONFIG = ROOT / "configs/multidag_cl/v2_r02_cs/seed100.yaml"
EPOCHS, STEPS = TRAINING["epochs"], TRAINING["steps_per_epoch"]
UPDATES = EPOCHS * STEPS
ETA = 0.2
SEEDS = {"pairing": 10000201, "lambda": 10000202, "dropout": 10000203}
R01_ARCHIVE_SHA = "689b1525b702fa44c84c53df27537f5d75c2cff5e5425b3ffd36a17e96003f55"
EXPORTED_TAPE_SHA = "8cd1d1101fcacdca1e612db9245f340d0ec18f14b2211de8c4e47eb5e33ff44a"
R01_ARCHIVE = Path("outputs/20261209/merc_v2_r01_r/analysis/batches/r2_v2_r01_r_seed100_01.tar.gz")


def load_recipe(path=CONFIG):
    recipe = yaml.safe_load(Path(path).read_bytes())
    expected = {"schema": "multidag_cl_v2_r02_cs_recipe_v1", "task": TASK, "arm": ARM,
                "enabled": recipe.get("enabled") if isinstance(recipe, dict) else None,
                "protocol": PROTOCOL, "protocol_b": "DEFERRED", "test": "HOLD",
                "training": {**TRAINING, "dropout": 0.4, "total_updates": UPDATES},
                "cross_session": {"weight": ETA, "seeds": SEEDS},
                "output": {"root": "outputs", "experiment_date": None, "experiment_group": GROUP}}
    if type(expected["enabled"]) is not bool or json_identity(recipe) != json_identity(expected):
        raise ValueError("configuration differs from the registered V2-R02-CS recipe")
    return recipe
