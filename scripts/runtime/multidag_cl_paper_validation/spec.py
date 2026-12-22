"""Prespecified development comparisons. The R16 selected checkpoints cannot be replaced."""
from . import ablation, baselines

SEED = 2026
CONFIG = "configs/multidag_cl/paper_validation/seed2026.json"
FROZEN = "configs/multidag_cl/paper_validation/frozen_r16.json"
ENTRY = "scripts/workflows/benchmarks/paper_validation.sh"
DATASETS = ("iemocap", "meld")
MODES = ("shared", "adjacent", "no_change", "track_matched",
         "multidag_matched", "dialoguegcn_matched", "uni_gru", "utterance_mlp",
         "no_tracks", "no_balance", "no_context", "no_product", "no_modulation", "half_delta",
         "single_delta", "no_prototype", "no_aux", "hard_ce")
ARMS = set(ablation.MODES) | {"single_delta", "hard_ce"}
PLAN = {
    "schema": "merc_paper_validation_v1", "seed": SEED, "test": "HOLD",
    "selection": ["max_dev_weighted_f1", "min_dev_cross_entropy", "earliest"],
    "optimizer": "AdamW", "lr": 0.0005, "lr_after_epoch8": 0.00005,
    "gradient_clip": 5., "eps": 1e-6, "weight_decay": 0., "dtype": "float32",
    "iemocap": {"epochs": 30, "batch_size": 16, "updates": 210, "classes": 6},
    "meld": {"epochs": 20, "batch_size": 32, "updates": 660, "classes": 7},
    "train": list(MODES), "primary": ["frozen_shared", "no_change"],
    "specificity": ["frozen_shared", "adjacent"], "no_test_selection": True,
    "frozen": {"iemocap": 9, "meld": 16}, "alpha": [0., .5, 1.],
    "zero_inputs": ["A", "V", "T", "AV", "AT", "VT"],
    "monitor": {"dev_f1_drop_points": 3., "epochs": 3},
    "reference": "R16_shared", "clock": "dev batches, excluding data loading"
}
if ARMS | set(baselines.BASELINES) | {"track_matched"} != set(MODES):
    raise ValueError("incorrect experiment registration")
