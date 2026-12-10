"""Protocol A registration for the Base-view Cross-Entropy attribution arm."""

from pathlib import Path

import yaml

from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_r03.spec import PROTOCOL, REFERENCE_WEIGHT, ROOT, TRAINING, UPDATES

TASK = 'R2-ATTRIBUTION-003'
ARM = 'V2-R03-BCE'
SCHEMA = 'multidag_cl_v2_r03_bce'
GROUP = 'merc_v2_r03_bce'
CONFIG = ROOT / 'configs/multidag_cl/v2_r03_bce/seed100.yaml'
SYNTHETIC_ROOT = ROOT / 'tmp/r2_attribution_003/runs'
R03_HEAD = '97b438f270d7ef6e7a4274398f3929f7cec0b80d'
R03_BATCH = 'r2_v2_r03_seed100_01'
R03_SHA256 = '534e81ec226250a82267ae0187a36a70583aa6cad5c3e215e27502c627663112'


def load_recipe(path=CONFIG):
    recipe = yaml.safe_load(Path(path).read_bytes())
    if not isinstance(recipe, dict) or type(recipe.get('enabled')) is not bool:
        raise ValueError('V2-R03-BCE requires an explicit boolean enabled switch')
    expected = {'schema': f'{SCHEMA}_recipe_v1', 'task': TASK, 'arm': ARM, 'enabled': recipe['enabled'],
                'protocol': PROTOCOL, 'protocol_b': 'NOT_RUN', 'test': 'HOLD',
                'training': {**TRAINING, 'dropout': 0.4, 'total_updates': UPDATES},
                'base_view_ce': {'reference_weight': REFERENCE_WEIGHT},
                'output': {'root': 'outputs', 'experiment_date': None, 'experiment_group': GROUP}}
    if json_identity(recipe) != json_identity(expected):
        raise ValueError('configuration differs from the locked V2-R03-BCE recipe')
    return recipe
