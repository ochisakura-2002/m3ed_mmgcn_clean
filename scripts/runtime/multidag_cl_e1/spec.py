"""Frozen arm identities for the original Train/Dev E1 screen."""

from pathlib import Path

import yaml

from models.multidag_cl.ta_v0 import LABEL_VOCAB
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, STEPS
from scripts.runtime.multidag_cl_group_isolated.protocol import ENDPOINT, PARAMETERS, SEED


TASK = "MERC_E1_INTEGRATED_METHOD_IMPLEMENTATION_001"
SCHEMA = "ct_multidag_e1_arm_v1"
GROUP = "merc_e1_integrated_method_001"
ARMS = ("A0", "A", "B0", "B")
CONTROL = "CTRL"
EXPECTED_PARAMETERS = {
    CONTROL: PARAMETERS,
    "A0": PARAMETERS + 22_272,
    "A": PARAMETERS + 22_272,
    "B0": PARAMETERS + 28_590,
    "B": PARAMETERS + 28_590,
}
LABEL_ORDER = tuple(LABEL_VOCAB)
ADDED_SEED = SEED + 1
TEXT_WEIGHT = 0.10
EXTRA_WEIGHT = 0.15


def arm_config(arm):
    if arm not in EXPECTED_PARAMETERS:
        raise ValueError("unknown E1 arm")
    return {"schema": SCHEMA, "arm": arm, "enabled": arm in ARMS, "seed": SEED,
            "epochs": ENDPOINT, "test": "HOLD"}


def load_arm_config(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(raw, dict) or raw != arm_config(raw.get("arm"))
            or type(raw["enabled"]) is not bool or type(raw["seed"]) is not int
            or type(raw["epochs"]) is not int):
        raise ValueError(f"E1 arm configuration differs from the frozen contract: {path}")
    return raw
