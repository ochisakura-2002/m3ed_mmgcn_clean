"""Training-only cross-dialogue learning on the frozen square-root readout design."""
from scripts.runtime.multidag_cl_history_readout.spec import IEM_MASS_SHA, MELD_COUNTS, MELD_SHA
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS

ARMS = ["speaker", "mass", "prototype", "contrast", "neutral", "locked", "joint"]
MELD_MODES = tuple(ARMS)
WEIGHT, TEMPERATURE, DROP, NEUTRAL_FACTOR = 0.1, 0.2, 0.2, 1.5
PLAN = {"schema": "representation_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 703,
        "minimum_weighted_f1": 0.7119825506567467, "test": "HOLD",
        "readout": "sqrt_strict_history_mass", "features": "current_fused_before_propagation",
        "training": {"weight": WEIGHT, "temperature": TEMPERATURE, "input_dropout": DROP,
                     "neutral_negative_factor": NEUTRAL_FACTOR, "exclude_same_dialogue": True,
                     "prototype_stop_gradient": True, "mask_scope": "one_per_dialogue_modality_update"},
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/representation/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/representation.sh"
PREVIOUS = "outputs/20261221/merc_history_readout/analysis/batches/history_readout_2026/history_readout_2026.zip"
PREVIOUS_SHA = "407d16907bdaf2ec22ba0bd64632fa562e09b124aa73b9d47c4139762c05c25b"
