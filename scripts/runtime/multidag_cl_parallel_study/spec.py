"""Parallel development, sequential execution and a single combined return."""
ARMS = ["speaker", "recent", "product_dropout"]
MELD_MODES = ("speaker", "turn")
SEED = 2026
MELD_EPOCHS = 20
BATCH_SIZE = 32
PLAN = {"schema": "parallel_study_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 703,
        "minimum_weighted_f1": 0.7119825506567467, "test": "HOLD",
        "history": "linear_strict_past", "product_dropout": 0.2,
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
MELD_PATH = "third_party/MMGCN_official/MELD_features/MELD_features_raw1.pkl"
MELD_META = {"train": "f0d55e9572dd9dab0ad5a22e440b81f5045e9473312df729106f5dab9dd93cd0",
             "dev": "a496a49e408d0ad18525497b04a64ae1f7299abdf0b372b42b7419d7cb82375e"}
CONFIG = "configs/multidag_cl/parallel_study/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/parallel_study.sh"
PRIOR = "8ee6a5364634a21bdd44b76eed5186786e4fd6df35168823a980c57a7205f591"
