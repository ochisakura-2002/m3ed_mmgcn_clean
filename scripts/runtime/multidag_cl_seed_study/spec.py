"""Balanced five-seed evaluation, with the original 2026 run retained once."""
from scripts.runtime.multidag_cl_paper_validation.spec import MODES as BASE_MODES, PLAN as OLD

SEEDS = (42, 100, 2024, 2026, 3407)
DATASETS = ("iemocap", "meld")
EXTRA = ("adjacent_matched", "multidag_aux", "gru_aux")
MODES = BASE_MODES + EXTRA
CONFIG = "configs/multidag_cl/seed_study/paired.json"
ENTRY = "scripts/workflows/benchmarks/seed_study.sh"
PRIOR = "outputs/20261222/merc_paper_validation"
ZIP = PRIOR + "/analysis/batches/paper_validation_2026/paper_validation_2026.zip"
PRIOR_SHA = "8a022a948b97b48e04bbbd0a7f24ae9959b18be4edca8924a0fa8c7907cbab89"
PARENT = "7780f5f646295110084cde6475a91af99c219112"
PLAN = {**{k: v for k, v in OLD.items() if k not in ("primary", "specificity", "frozen", "alpha",
                                                     "zero_inputs", "reference", "seed")},
        "schema": "merc_seed_study_v1", "seeds": list(SEEDS), "train": list(MODES),
        "reference": "shared", "design_seed": 2026, "additional_seeds": [42, 100, 2024, 3407],
        "primary_controls": ["no_change", "adjacent"],
        "additional_controls": list(EXTRA), "aggregation": "all five paired seeds; equal weights; sample SD",
        "reuse": {"seed": 2026, "source": ZIP, "sha256": PRIOR_SHA, "commit": PARENT, "modes": list(BASE_MODES)},
        "updates_new": 75690, "fits_new": 174, "fits_total": 210,
        "aux_weight": 0.1, "keep_all_outcomes": True}


def jobs(tiny=False, seeds=SEEDS):
    """Start the three additions at the historical seed, then pair all remaining arms."""
    order = ("shared", "no_change", "adjacent", "adjacent_matched", "half_delta", "no_prototype",
             "multidag_matched", "multidag_aux", "uni_gru", "gru_aux")
    order += tuple(m for m in MODES if m not in order)
    return [(seed, d, m) for seed in sorted(seeds, key=lambda x: x != 2026)
            for m in order if tiny or seed != 2026 or m in EXTRA for d in DATASETS]
