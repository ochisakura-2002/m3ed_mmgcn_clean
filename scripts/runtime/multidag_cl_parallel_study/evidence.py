"""Certify both independent studies before the first training update."""
from shutil import disk_usage

import torch
import yaml

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, candidate_source_binding, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, prepare as certify_inputs, qualify
from scripts.runtime.multidag_cl_role_history.runtime import Routing
from scripts.runtime.multidag_cl_speaker_reference.spec import BASELINE_SHA256
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from . import meld_runtime
from .iemocap_model import Candidate, DROP_PROBABILITY, MODES, probe
from .spec import ARMS, CONFIG, LAUNCHER, PLAN, PRIOR, SEED


class IemoTrial(Routing):
    modes = tuple(ARMS)
    model_type = Candidate
    protocol = PLAN["schema"]

    def train_step(self, batch):
        self.model.update_index = self.optimizer_steps
        return super().train_step(batch)


def previous_archive(root):
    path = root / ("outputs/20261220/merc_speaker_reference/analysis/batches/"
                   "speaker_reference_2026/speaker_reference_2026.zip")
    try:
        if path.resolve() == path and path.is_file() and path.stat().st_size <= 64 * 1024**2:
            value = sha256_file(path)
            return {"remote_sha256": value, "status": "MATCH" if value == PRIOR else "DIFFERENT"}
    except (OSError, RuntimeError):
        pass
    return {"status": "UNAVAILABLE"}


def prepare(tiny, head, location, *, qualification):
    require(json_identity(yaml.safe_load((ROOT / CONFIG).read_bytes())) == json_identity(PLAN)
            and list(MODES) == ARMS and PLAN["product_dropout"] == DROP_PROBABILITY, "study plan changed")
    data, options, prior, rows = certify_inputs(tiny, head, location, qualification=False, synthetic_turns=True)
    require(tiny or (prior["reference_sha256"] == BASELINE_SHA256 and len(rows) == 1960
                     and (prior["epochs"], prior["steps_per_epoch"]) == (30, 7)),
            "archived baseline differs from the paired reproduction")
    meld, plan = meld_runtime.data_for(ROOT, tiny)
    new = ARMS if tiny else PLAN["train"]
    checks = {}
    if qualification:
        device = torch.device("cpu" if tiny else "cuda:0")
        checks = {"model": probe(SEED, device), "peak_reserved_bytes": {}, "real_forward_calls": 0,
                  "updates": 0, "free_disk_bytes": disk_usage(location).free}
        require(tiny or checks["free_disk_bytes"] > 2 << 30, "insufficient checkpoint space")
        if not tiny:
            checks["previous_archive"] = previous_archive(ROOT)
        if meld is not None:
            checks["meld_probe"] = meld_runtime.qualify(device)
        longest = max(len(item["utterance_ids"]) for ds in data.values() for item in ds)
        for mode in new:
            trial = IemoTrial(data, mode, **options)
            require(trial.initialization == prior["initialization"], "unpaired candidate initialization")
            checks["peak_reserved_bytes"][mode] = qualify(
                trial, prior["batches"][0], prior["signatures"][0], longest)
            require(rng_digest(trial.device) == prior["signatures"][0][0], "qualification changed RNG")
            del trial
    paths = [*prior["historical_source_paths"], CONFIG, LAUNCHER]
    sources, generated = bound_inventory(tiny, paths)
    binding = {k: v for k, v in prior.items() if k not in ("binding_sha256", "checks")}
    binding.update(plan=PLAN, historical_source_paths=paths, sources=sources, generated_modules=generated,
                   git_identity={} if tiny else candidate_source_binding(head, sources), arms=ARMS, new=new,
                   meld=plan)
    options["binding"] = json_identity(binding)
    return data, options, dict(binding, binding_sha256=options["binding"], checks=checks), rows
