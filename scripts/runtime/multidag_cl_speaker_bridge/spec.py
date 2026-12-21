"""Paired change adapters with a single deployed speaker-origin graph."""
from scripts.runtime.multidag_cl_speaker_bands import spec as prior

SEED, BATCH_SIZE, MELD_EPOCHS = prior.SEED, prior.BATCH_SIZE, prior.MELD_EPOCHS
MELD_COUNTS = prior.MELD_COUNTS
PREVIOUS = "outputs/20261221/merc_speaker_bands/analysis/batches/speaker_bands_2026/speaker_bands_2026.zip"
PREVIOUS_SHA = "6733d012fe04bd82e976cd7e40ee58677c8e44fa4b79a5f348e93010ed07b095"
IEM_SHA = {k: v for k, v in prior.IEM_SHA.items() if k != "change"}
MELD_SHA = {k: v for k, v in prior.MELD_SHA.items() if k != "change"}
IEM_SHA.update(cool="5d34b16416384a8bc559ab016bbf6c7886a504fbbe7b0695d950c4fc6f18e758",
               delta="b6081caa627120f856ec214c9ed7ca9030cc8ec3cb049005bea8dbe7d71a2395")
MELD_SHA.update(cool="e781c634ad9a078b7c4bc2dc00f9a5cd8f3742967380864cc23d8e3584e2b727",
                delta="1134effd67596a0c307819a808ccc9c62e5bf316d4de284b75b3f0f74416cf56")
CONTROLS = ("speaker", "prototype", "inertia", "cool", "delta")
VIEWS = ("side", "shared")
PAIRED = ("merge", "guard", "full")
NEW = VIEWS + ("shield",) + PAIRED
ARMS = list(CONTROLS + NEW)
MELD_MODES = CONTROLS + ("shared", "merge", "full")
SLOW = ("shield", "guard")


def parameter_counts(mode, meld=False):
    if mode in CONTROLS:
        return prior.parameter_counts(mode, meld)
    if mode not in NEW:
        raise ValueError("unknown graph")
    training, deploy = prior.parameter_counts("delta", meld)
    if mode in PAIRED:
        training += prior.parameter_counts("cool", meld)[0]
    return training, deploy


def extra(mode, meld=False):
    return parameter_counts(mode, meld)[0] - parameter_counts("prototype", meld)[0]


PLAN = dict(schema="speaker_bridge_v1", seed=SEED, reference="speaker", train=ARMS[1:],
            epochs=30, steps_per_epoch=7, minimum_correct=706,
            minimum_weighted_f1=prior.PLAN["minimum_weighted_f1"], test="HOLD",
            history=prior.PLAN["history"], prototype=prior.PLAN["prototype"],
            controls=list(CONTROLS), extra_parameters={m: extra(m) for m in ARMS},
            change=dict(prior.PLAN["change"], modes=["delta", *NEW]),
            views=dict(modes=list(VIEWS), shared_loss=[0.5, 0.5], side="detached_except_shift_ce",
                       inference="half_post_tanh", dropout="paired"),
            pairing=dict(modes=list(PAIRED), branches=["delta", "cool"], clip="per_branch",
                         inference="parameter_midpoint_with_zero_padded_change", output_average="audit_only"),
            anchor=dict(mode="full", start=8, coefficient="1/(epoch-7)", before="raw_midpoint"),
            cooling=dict(after_epoch=8, lr=0.00005, slow=list(SLOW), slow_factor=1/7),
            stability=prior.PLAN["stability"],
            meld=dict(prior.PLAN["meld"], modes=list(MELD_MODES),
                      extra_parameters={m: extra(m, True) for m in MELD_MODES}))
CONFIG = "configs/multidag_cl/speaker_bridge/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/speaker_bridge.sh"
