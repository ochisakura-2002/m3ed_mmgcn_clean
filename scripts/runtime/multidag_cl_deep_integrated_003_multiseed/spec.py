"""Registered identities for DESIGN_003 paired confirmation v1."""

import yaml

from models.multidag_cl.deep_integrated_003.model import ADDITIVE, PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.spec import ENDPOINT, ROOT, STEPS, load_recipe
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

TASK = "MERC_DESIGN_003_PAIRED_MULTISEED_CONFIRMATION_001"
GROUP = "merc_deep_integrated_003_paired5seed"
DATE = "20261130"
BATCH_ID = "design003_paired5seed_20261130_01"
ARMS = (ADDITIVE, PRODUCT)
SEEDS = (42, 100, 2024, 2026, 3407)
REUSE = 100
JOBS = tuple((seed, arm) for seed in SEEDS if seed != REUSE for arm in ARMS)
UPDATES = len(JOBS) * ENDPOINT * STEPS
BASE_HEAD = "0e96f1a6de779d64d8fb432c2127af6e79fe2fe2"
CONFIG = ROOT / "configs/multidag_cl/deep_integrated_003_multiseed/paired_v1.yaml"
SEED100_ARCHIVE = (
    "outputs/20261130/merc_deep_integrated_003/analysis/batches/design003_seed100_20261130_01.tar.gz"
)
FUSION_GROUP = "outputs/20261123/fusion_final_paired_5seed_confirmation"


def recipe():
    expected = {
        "schema": "deep_integrated_003_paired_recipe_v1", "task": TASK, "protocol": PROTOCOL,
        "source_config": "configs/multidag_cl/deep_integrated_003/seed100.yaml",
        "arms": list(ARMS), "seeds": list(SEEDS), "reuse_seed": REUSE,
        "output": {"root": "outputs", "experiment_group": GROUP}, "test": "HOLD",
    }
    if json_identity(yaml.safe_load(CONFIG.read_bytes())) != json_identity(expected):
        raise ValueError("paired confirmation YAML differs from the registered v1 experiment")
    return {**expected, "frozen_recipe": load_recipe()}


def job_key(seed, arm):
    return f"s{seed}/{arm}"
