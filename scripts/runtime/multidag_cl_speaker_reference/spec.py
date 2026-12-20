"""One new fit, paired against the archive reproduced in rounds four and five."""
ARMS = ["speaker", "reference"]
PLAN = {"schema": "speaker_reference_v1", "seed": 2026, "reference": "speaker",
        "train": ["reference"], "epochs": 30, "steps_per_epoch": 7, "reference_count_offset": 2,
        "minimum_correct": 703, "minimum_weighted_f1": 0.7119825506567467, "test": "HOLD"}
BASELINE_SHA256 = "7d875c8978fbe90d87c1bd084a3f1f5caf4c585b15078a5d0ed554964d11da39"
PRIOR_SHA256 = "aa20b2e475d60a633a1ad4a9a2fbc339112980a1b810338294f1c48436b89be7"
