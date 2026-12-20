"""Single registered candidate. The two additional comparisons are controls only."""
MODES = ("speaker", "turn", "self_only", "original")
PLAN = {"schema": "turn_graph_v1", "seed": 2026, "train": list(MODES), "epochs": 30,
        "steps_per_epoch": 7, "reference": "speaker", "candidate": "turn",
        "minimum_gain_correct": 6, "minimum_gain_weighted_f1": 0.005, "test": "HOLD",
        "graph_seed_original": 202600302}
COUNTS = {"speaker": (2326402, 2325238), "turn": (2326402, 2325238),
          "self_only": (2326402, 2325238), "original": (9425798, 9424634)}
