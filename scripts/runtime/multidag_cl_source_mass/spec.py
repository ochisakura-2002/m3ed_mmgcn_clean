"""Fixed seed, two shared hypotheses and one matched identity ablation."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS

ARMS = ["speaker", "mass", "prior"]
MELD_MODES = ("speaker", "mass", "prior", "balanced")
PLAN = {"schema": "source_mass_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 703,
        "minimum_weighted_f1": 0.7119825506567467, "test": "HOLD",
        "readout": "sqrt_strict_history_mass", "train_prior_scale": 0.5,
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/source_mass/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/source_mass.sh"
PREVIOUS = ("outputs/20261220/merc_parallel_study/analysis/batches/"
            "parallel_study_2026/parallel_study_2026.zip")
PREVIOUS_SHA = "ce58939f51377c47eb7cf14a13b2b27aaea5cf9b6bd75db1f6f7c82bcddf6263"
REFERENCE_SHA = "18d42f4a140157986a5c47073932fb24f39cf5947788f8f2d2ed707382fe6326"
MELD_COUNTS = [4710, 1205, 268, 683, 1743, 271, 1109]
