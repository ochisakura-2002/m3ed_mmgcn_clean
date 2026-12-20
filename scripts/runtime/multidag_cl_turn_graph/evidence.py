"""Bind re-used input certification to a new, fully retrained comparison."""
from hashlib import sha256
from shutil import disk_usage

import torch
import yaml

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, candidate_source_binding, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, prepare as certify_inputs, qualify
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from .model import MODES, probe
from .runtime import GraphTrial
from .spec import PLAN

CONFIG = "configs/multidag_cl/turn_graph/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/turn_graph.sh"


def previous_archive(root):
    """Check only the preceding remote ZIP, if retained. Never reuse its predictions."""
    target = (root / "outputs/20261220/merc_role_history/analysis/batches"
              / "role_history_2026/role_history_2026.zip")
    if not target.is_file() or target.resolve() != target or target.stat().st_size > 64 * 1024**2:
        return {"status": "UNAVAILABLE"}
    value = sha256(target.read_bytes()).hexdigest()
    expected = "9e4c9843ad79d66363d1118c91adce132d8951298ae8681c6f223973e097c36c"
    return {"status": "MATCH" if value == expected else "DIFFERENT", "remote_sha256": value}


def prepare(tiny, head, location, *, qualification):
    require(json_identity(yaml.safe_load((ROOT / CONFIG).read_bytes())) == json_identity(PLAN)
            and list(MODES) == PLAN["train"], "graph experiment registration differs")
    # Reuse only the historical data, weights, schedule and RNG certifications.
    # All predictions, including the baseline, must come from the new runs.
    datasets, options, prior, _ = certify_inputs(tiny, head, location, qualification=False, synthetic_turns=True)
    seed = PLAN["seed"]
    checks, initializations = {}, {}
    if qualification:
        checks = {"model": probe(seed, torch.device("cpu" if tiny else "cuda:0")),
                  "peak_reserved_bytes": {}, "real_forward_calls": 0, "updates": 0,
                  "free_disk_bytes": disk_usage(location).free}
        if not tiny:
            checks["previous_archive"] = previous_archive(ROOT)
        require(tiny or checks["free_disk_bytes"] >= 3 * 1024**3, "insufficient disk for graph checkpoints")
        longest = max(len(item["utterance_ids"]) for ds in datasets.values() for item in ds)
    for mode in MODES:
        trial = GraphTrial(datasets, mode, **options)
        initializations[mode] = trial.initialization
        if qualification:
            checks["peak_reserved_bytes"][mode] = qualify(
                trial, prior["batches"][0], prior["signatures"][0], longest)
            require(rng_digest(trial.device) == prior["signatures"][0][0], "probe changed RNG")
        del trial
    paths = [*prior["historical_source_paths"], CONFIG, LAUNCHER]
    sources, generated = bound_inventory(tiny, paths)
    retained = ("data", "head", "synthetic", "native_recipe", "history_sha256", "counts",
                "environment", "epochs", "hold", "seed", "steps_per_epoch", "tape", "batches", "signatures")
    binding = {k: prior[k] for k in retained}
    binding.update(plan=PLAN, historical_source_paths=paths, sources=sources, generated_modules=generated,
                   git_identity={} if tiny else candidate_source_binding(head, sources),
                   initializations=initializations, arms=list(MODES), new=list(MODES))
    options["binding"] = json_identity(binding)
    return datasets, options, dict(binding, binding_sha256=options["binding"], checks=checks), []
