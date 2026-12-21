"""Fixed round-nine comparison. No held-out predictions or labels."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS
from scripts.runtime.multidag_cl_source_mass.spec import MELD_COUNTS, REFERENCE_SHA

ARMS = ["speaker", "mass", "equal", "fixed", "agreement"]
MELD_MODES = tuple(ARMS)
PLAN = {"schema": "history_readout_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 703,
        "minimum_weighted_f1": 0.7119825506567467, "test": "HOLD",
        "readout": {"constant": 0.75, "cosine_scale": 0.25, "eps": 1e-8, "detach_cosine": True},
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/history_readout/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/history_readout.sh"
PREVIOUS = "outputs/20261221/merc_source_mass/analysis/batches/source_mass_2026/source_mass_2026.zip"
PREVIOUS_SHA = "5f60bf59a3723d0f559766220ed33de495d977a57496e9b8f79fdc8931861701"
IEM_MASS_SHA = "e6f5b971936c013a4fb3eaec5f29287f77e4d7647dc01af13ea51e08fa308b1e"
MELD_SHA = {"speaker": REFERENCE_SHA, "mass": "e86083385c91efa0c81782064bd3f46c6a5bf0076b5294b09fbcd9819248e0e5"}
