"""Role-conditioned causal decoding with batch-level class overlap supervision."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS
from scripts.runtime.multidag_cl_context_fusion.spec import IEM_PROTOTYPE_SHA, MELD_SHA, MELD_COUNTS

ARMS = ["speaker", "prototype", "overlap", "static", "inertia", "relational", "full"]
MELD_MODES = tuple(ARMS)
DECODERS = tuple(ARMS[3:])
OVERLAP_ARMS = ("overlap", "static", "inertia", "full")
OVERLAP_WEIGHT = 0.5


def extra(mode, meld=False):
    return 10 * (7 if meld else 6) ** 2 if mode in DECODERS else 0


def parameter_counts(mode, meld=False):
    base = (2135985, 2134627) if meld else (2326402, 2325238)
    return tuple(n + extra(mode, meld) for n in base)


PLAN = {"schema": "role_decoder_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 706,
        "minimum_weighted_f1": 0.7157684455486505, "test": "HOLD",
        "history": "sqrt_strict_history_mass",
        "extra_parameters": {m: extra(m) for m in ARMS},
        "prototype": {"temperature": 0.2, "weight": 0.1, "input": "unconditioned"},
        "decoder": {"modes": list(DECODERS), "previous": "nearest_same_and_nearest_different",
                    "features": ["bias", "audio", "visual", "text", "interaction"],
                    "posterior": "detached_pre_correction_without_dropout", "scale": 4.0,
                    "static": "bias_only", "inertia": "same_only"},
        "overlap": {"modes": list(OVERLAP_ARMS), "class_weight": "sqrt_batch_support",
                    "weight": OVERLAP_WEIGHT},
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "extra_parameters": {m: extra(m, True) for m in ARMS},
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/role_decoder/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/role_decoder.sh"
