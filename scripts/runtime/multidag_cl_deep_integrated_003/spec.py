"""Strict recipe and artifact identities."""

import yaml

from models.multidag_cl.deep_integrated_003.model import ARMS, ADDITIVE, ORIGINAL, PRODUCT, WIDE
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT, STEPS
from scripts.runtime.multidag_cl_group_isolated.protocol import ENDPOINT, SEED
from scripts.workflows.benchmarks.original_dev_stage_b import canonical

TASK = "MERC_DEEP_INTEGRATED_003_IMPLEMENTATION_001"
GROUP = "merc_deep_integrated_003"
CONFIG_PATH = ROOT / "configs/multidag_cl/deep_integrated_003/seed100.yaml"
PARAMETERS = {WIDE: (2357878, 2357878), ADDITIVE: (2326402, 2325238),
              PRODUCT: (2326402, 2325238), ORIGINAL: (9425798, 9424634)}
TRAINING = {
    "seed": SEED, "epochs": ENDPOINT, "steps_per_epoch": STEPS, "batch_size": 16,
    "optimizer": "AdamW", "learning_rate": 5e-4, "betas": [0.9, 0.999],
    "eps": 1e-6, "weight_decay": 0.0, "foreach": False, "gradient_clip": 5.0,
    "curriculum": False, "scheduler": None, "dtype": "float32",
    "auxiliary_weights": {"T": 0.1, "AV": 0.1},
}


def load_recipe(path=CONFIG_PATH):
    expected = {
        "schema": "deep_integrated_003_recipe_v1", "task": TASK, "protocol": PROTOCOL,
        "arms": {arm: {"encoder": "width128" if arm == WIDE else "asymmetric_residual",
                       "interaction": ("none" if arm == WIDE else "additive" if arm == ADDITIVE else "product"),
                       "graph": "original" if arm == ORIGINAL else "track", "auxiliary": arm != WIDE}
                 for arm in ARMS},
        "training": TRAINING, "output": {"root": "outputs", "experiment_group": GROUP}, "test": "HOLD",
    }
    actual = yaml.safe_load(path.read_bytes())
    if canonical(actual) != canonical(expected):
        raise ValueError("configuration differs from the registered DESIGN_003 recipe")
    return actual
