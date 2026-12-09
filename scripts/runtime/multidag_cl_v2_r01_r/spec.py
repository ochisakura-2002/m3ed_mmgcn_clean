"""Locked seed100 recipe and original Train/Dev input identities."""

from pathlib import Path

import yaml

from models.experimental.v2_r01_r.model import ARM
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING as V1_TRAINING
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

TASK = "R2-IMPLEMENTATION-001"
GROUP = "merc_v2_r01_r"
CONFIG = ROOT / "configs/multidag_cl/v2_r01_r/seed100.yaml"
EPOCHS = V1_TRAINING["epochs"]
STEPS = V1_TRAINING["steps_per_epoch"]
UPDATES = EPOCHS * STEPS
HISTORY_PAIRED = Path("outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/"
                      "design003_paired5seed_20261130_01.tar.gz")
HISTORY_ORIGINAL = Path("outputs/20261130/merc_deep_integrated_003/analysis/batches/"
                        "design003_seed100_20261130_01.tar.gz")
PROJECTION = Path("../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1")
PROJECTION_HASHES = {
    "train_dev_tav.pkl": "a9f23d0fb2b59abf156222a93e29896a203cf4948908ec3bbbb99cf37744c466",
    "model_input_manifest.csv": "9a474e94539154ba4ed72a17b6815c07b9e7b5c12605d71a5e63900744366c43",
    "train_dev_provenance.json": "e66dca7bcbceffe15df66f58c31129404144ea80054867efa674a69810f8ac3c",
}
AUXILIARY = {"start_completed_updates": 20, "taper_updates": 21, "unimodal_initial": 0.15,
             "unimodal_reduction": 0.10, "current_initial": 0.15}
TRAINING = {key: value for key, value in V1_TRAINING.items() if key != "auxiliary_weights"}
TRAINING.update(dropout=0.4, total_updates=UPDATES, auxiliary=AUXILIARY)


def load_recipe(path=CONFIG):
    expected = {"schema": "multidag_cl_v2_r01_r_recipe_v1", "task": TASK, "arm": ARM, "enabled": True,
                "protocol": PROTOCOL, "protocol_b": "DEFERRED", "test": "HOLD", "training": TRAINING,
                "output": {"root": "outputs", "experiment_date": None, "experiment_group": GROUP}}
    recipe = yaml.safe_load(Path(path).read_bytes())
    if json_identity(recipe) != json_identity(expected):
        raise ValueError("configuration differs from the locked V2-R01-R recipe")
    return recipe
