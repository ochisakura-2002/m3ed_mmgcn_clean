"""Signed same-speaker change before graph propagation and paired weight averaging."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS
from scripts.runtime.multidag_cl_context_fusion.spec import IEM_PROTOTYPE_SHA, MELD_SHA as OLD_MELD, MELD_COUNTS

PREVIOUS = "outputs/20261221/merc_role_decoder/analysis/batches/role_decoder_2026/role_decoder_2026.zip"
PREVIOUS_SHA = "bdfb0f70a0776c1a603a9afda66b23d940d5665ebf1e76e577aa14d1b583d264"
IEM_SHA = {"prototype": IEM_PROTOTYPE_SHA, "inertia": "bfc240b68e0151549ff1c529805ea111f1ee562b4454ab0bcf3c264b27c017ca"}
MELD_SHA = dict(OLD_MELD, inertia="0faf067157e657b90eb0473a92f3844a80f8bbed24aa8c24fed48483991c3d1b")

ARMS = ["speaker", "prototype", "inertia", "plain", "change", "average", "stable", "joint", "full"]
MELD_MODES = tuple(ARMS)
DECODERS = ("inertia", "plain", "stable", "joint", "full")
CHANGES = ("change", "joint", "full")
AVERAGES = ("average", "stable", "full")
OVERLAP_ARMS = ("inertia", "stable", "joint", "full")
OVERLAP_WEIGHT = 0.5


def extra(mode, meld=False):
    decoder = 10 * (7 if meld else 6) ** 2 if mode in DECODERS else 0
    return decoder + (320 * 64 if mode in CHANGES else 0)


def parameter_counts(mode, meld=False):
    base = (2135985, 2134627) if meld else (2326402, 2325238)
    return tuple(n + extra(mode, meld) for n in base)


PLAN = {"schema": "speaker_change_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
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
        "moving_average": {"modes": list(AVERAGES), "half_life_epochs": 0.5,
                           "initial": "first_update", "inference_only": True},
        "overlap": {"modes": list(OVERLAP_ARMS), "class_weight": "sqrt_batch_support",
                    "weight": OVERLAP_WEIGHT},
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "extra_parameters": {m: extra(m, True) for m in ARMS},
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/speaker_change/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/speaker_change.sh"
