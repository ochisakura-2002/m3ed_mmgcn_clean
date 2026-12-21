"""Source-wise audio/visual weighting and margin regularization on the origin graph."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS
from scripts.runtime.multidag_cl_history_readout.spec import MELD_COUNTS

ARMS = ["speaker", "prototype", "margin", "gate", "utility", "full"]
MELD_MODES = tuple(ARMS)
EXTRA = dict(speaker=0, prototype=0, margin=0, gate=12418, utility=12418, full=12418)
VALUE_ARMS = ("utility", "full")
MARGIN_ARMS = ("margin", "gate", "full")
VALUE_WEIGHT, LOGIT_MARGIN, MARGIN_WEIGHT = 0.1, 6.0, 0.1
PLAN = {"schema": "modality_value_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 706,
        "minimum_weighted_f1": 0.7157684455486505, "test": "HOLD",
        "history": "sqrt_strict_history_mass",
        "extra_parameters": EXTRA, "prototype": {"temperature": 0.2, "weight": 0.1, "input": "unconditioned"},
        "utility": {"modes": list(VALUE_ARMS), "weight": VALUE_WEIGHT, "target": "tanh_logp_all_minus_omit",
                    "scale": 0.5, "predictor": [192, 32, 1], "scoring": "ungated_current_omission"},
        "margin": {"modes": list(MARGIN_ARMS), "gap": LOGIT_MARGIN, "weight": MARGIN_WEIGHT,
                   "reduction": "mean_valid_classes"},
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/modality_value/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/modality_value.sh"
PREVIOUS = "outputs/20261221/merc_representation/analysis/batches/representation_2026/representation_2026.zip"
PREVIOUS_SHA = "36f954d53743d355a2ccaa0fd7f5c7ffde8ba9f31ec216fadeed51959309b206"
IEM_PROTOTYPE_SHA = "dd68bd26bd115d4e7d30ea56a0e54511c5a857476be81926bd924bd49d312f33"
MELD_SHA = {"speaker": "18d42f4a140157986a5c47073932fb24f39cf5947788f8f2d2ed707382fe6326",
            "prototype": "98eff5d0339346aaeb11def7a30a307da4c3fdfb7a98b0e52e61e17457d332e9"}


def parameter_counts(mode, meld=False):
    base = (2135985, 2134627) if meld else (2326402, 2325238)
    return tuple(n + EXTRA[mode] for n in base)
