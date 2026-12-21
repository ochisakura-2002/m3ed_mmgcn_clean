"""Two causal history scales per source role, paired learning rates and a dual readout."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS
from scripts.runtime.multidag_cl_speaker_change.spec import IEM_SHA as OLD_IEM, MELD_SHA as OLD_MELD, MELD_COUNTS

PREVIOUS = "outputs/20261221/merc_speaker_change/analysis/batches/speaker_change_2026/speaker_change_2026.zip"
PREVIOUS_SHA = "366bb7d611017a73c8b91a74b68686ae1b61d389573b7a05c4cceca4f1ccc373"
IEM_SHA = dict(OLD_IEM, change="398e17805a146d803ef4c4be70e61005b86f2251135f46492d98605703e4ffdd")
MELD_SHA = dict(OLD_MELD, change="f1eeeea50c00283cd81a3624ec60449e44663daf4ae59a6a86250a3dcf127427")

ARMS = ["speaker", "prototype", "inertia", "change", "cool", "delta", "steady", "pooled", "bands", "split", "dual", "full"]
MELD_MODES = tuple(ARMS)
DECODERS = OVERLAP_ARMS = ("inertia", "steady")
CHANGES = ("change", "delta")
COMPACT = ("pooled", "bands", "split")
DUAL = ("dual", "full")
COOLED = {"cool": "prototype", "delta": "change", "steady": "inertia", "split": "bands", "full": "dual"}
OVERLAP_WEIGHT = 0.5


def extra(mode, meld=False):
    if mode not in ARMS:
        raise ValueError("unknown graph model")
    k = 7 if meld else 6
    if mode in COMPACT:
        return -4 * 768 * 384
    if mode in DUAL:
        return 666600 + 301 * k
    return (10 * k ** 2 if mode in DECODERS else 0) + (320 * 64 if mode in CHANGES else 0)


def parameter_counts(mode, meld=False):
    base = (2135985, 2134627) if meld else (2326402, 2325238)
    return tuple(n + extra(mode, meld) for n in base)


PLAN = {"schema": "speaker_bands_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 706,
        "minimum_weighted_f1": 0.7157684455486505, "test": "HOLD",
        "history": "sqrt_strict_history_mass",
        "extra_parameters": {m: extra(m) for m in ARMS},
        "prototype": {"temperature": 0.2, "weight": 0.1, "input": "pre_graph_node"},
        "decoder": {"modes": list(DECODERS), "previous": "nearest_same",
                    "features": ["bias", "audio", "visual", "text", "interaction"],
                    "posterior": "detached_pre_correction_without_dropout", "scale": 4.0,
                    "roles": "same_only"},
        "change": {"modes": list(CHANGES), "input": ["dt", "da", "dv", "text_da", "text_dv"],
                   "target": "interaction_block", "projection": [320, 64], "init": "zero", "bound": "tanh"},
        "compact": {"modes": list(COMPACT), "window": 2, "source": ["same", "other"],
                    "views": ["selected", "complement"], "reduction": "mean_or_zero",
                    "control": "pooled_stratified_midpoints", "history": "strict_prefix"},
        "dual": {"modes": list(DUAL), "probability": [0.5, 0.5], "ce": [0.5, 0.25, 0.25],
                 "heads": ["dense", "band"], "dropout": "paired"},
        "cooling": {"paired_controls": COOLED, "after_epoch": 8, "factor": 0.1},
        "stability": {"consecutive": 3, "tail": 5, "fixed_window": [9, 10, 11]},
        "overlap": {"modes": list(OVERLAP_ARMS), "class_weight": "sqrt_batch_support",
                    "weight": OVERLAP_WEIGHT},
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "extra_parameters": {m: extra(m, True) for m in ARMS},
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/speaker_bands/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/speaker_bands.sh"
