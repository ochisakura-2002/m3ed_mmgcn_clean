"""Speaker-conditioned cross-modal fusion, local and contextual classification."""
from scripts.runtime.multidag_cl_parallel_study.spec import SEED, BATCH_SIZE, MELD_EPOCHS
from scripts.runtime.multidag_cl_history_readout.spec import MELD_COUNTS

ARMS = ["speaker", "prototype", "local", "single", "full", "stable"]
MELD_MODES = tuple(ARMS)
EXTRA = dict(speaker=0, prototype=0, local=22209, single=12576, full=22209, stable=22209)
LOCAL_WEIGHT, CONSISTENCY = 0.1, 1.0
PLAN = {"schema": "context_fusion_v1", "seed": SEED, "reference": "speaker", "train": ARMS[1:],
        "epochs": 30, "steps_per_epoch": 7, "minimum_correct": 705,
        "minimum_weighted_f1": 0.7157684455486505, "test": "HOLD",
        "history": "strict_role_pair_retrieval_current_readout_only",
        "extra_parameters": EXTRA, "prototype": {"temperature": 0.2, "weight": 0.1, "input": "unconditioned"},
        "local_supervision": LOCAL_WEIGHT, "symmetric_kl": CONSISTENCY,
        "meld": {"modes": list(MELD_MODES), "epochs": MELD_EPOCHS, "batch_size": BATCH_SIZE,
                 "lr": 0.0005, "auxiliary_weight": 0.1, "gradient_clip": 5.0}}
CONFIG = "configs/multidag_cl/context_fusion/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/context_fusion.sh"
PREVIOUS = "outputs/20261221/merc_representation/analysis/batches/representation_2026/representation_2026.zip"
PREVIOUS_SHA = "36f954d53743d355a2ccaa0fd7f5c7ffde8ba9f31ec216fadeed51959309b206"
IEM_PROTOTYPE_SHA = "dd68bd26bd115d4e7d30ea56a0e54511c5a857476be81926bd924bd49d312f33"
MELD_SHA = {"speaker": "18d42f4a140157986a5c47073932fb24f39cf5947788f8f2d2ed707382fe6326",
            "prototype": "98eff5d0339346aaeb11def7a30a307da4c3fdfb7a98b0e52e61e17457d332e9"}


def parameter_counts(mode, meld=False):
    base = (2135985, 2134627) if meld else (2326402, 2325238)
    return tuple(n + EXTRA[mode] for n in base)
