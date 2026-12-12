"""Closed S00 recipe. No environment flag enables a real experiment."""
from pathlib import Path

import yaml
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import recipe
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

ROOT = Path(__file__).resolve().parents[3]
CONFIG = "configs/multidag_cl/v2_ahr/protocol_a.yaml"
HEAD = "15c3b5672f562f16e53b3703322d8a106cb3fc77"
ARMS = ("OFF", "AHR", "SKIP", "LOCAL")
CALENDARS = {"tiny": (20, 3, 3), "calendar": (100, 20, 30)}
STATIC = {
    "schema": "merc_ahr_a_v1", "seed": 100, "protocol": "ORIGINAL_CT_MULTIDAG_DEV",
    "source_config": "configs/multidag_cl/deep_integrated_003/seed100.yaml",
    "paired_config": "configs/multidag_cl/deep_integrated_003_multiseed/paired_v1.yaml",
    "test": "HOLD", "output": {"root": "outputs", "experiment_group": "merc_v2_ahr"},
}


def validate(raw):
    if not isinstance(raw, dict):
        raise ValueError("mapping required")
    arm = raw.get("arm", "OFF")
    full = {"enabled": False, "arm": "OFF", **raw}
    if arm not in ARMS or json_identity(full) != json_identity(
            dict(STATIC, enabled=arm != "OFF", arm=arm)):
        raise ValueError("unregistered configuration or activation")
    return full


def configuration(arm=None):
    recipe()
    data = validate(yaml.safe_load((ROOT / CONFIG).read_bytes()))
    if arm is None:
        return data
    if data["arm"] != "AHR" and arm != "OFF":
        raise ValueError("no activation from disabled config")
    return validate(dict(data, arm=arm, enabled=arm != "OFF"))
