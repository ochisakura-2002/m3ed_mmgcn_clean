"""Binding for two paired interventions and one identity-free control."""
from hashlib import sha256
from io import BytesIO
import json
from shutil import disk_usage
from zipfile import ZipFile

import torch
import yaml

from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, candidate_source_binding, inside, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, prepare as certify_inputs, qualify
from scripts.runtime.multidag_cl_speaker_reference.spec import BASELINE_SHA256
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from .model import MODES, MELD_MODES as MODEL_MODES, MeldModel, probe
from .spec import (ARMS, CONFIG, LAUNCHER, MELD_COUNTS, MELD_MODES, PLAN, PREVIOUS, PREVIOUS_SHA,
                   REFERENCE_SHA, SEED)
from .training import IemoTrial, histogram, qualify_meld


def archived_control(root):
    """Reuse exactly the verified round-seven speaker run. Otherwise refit it."""
    path = inside(root / PREVIOUS, root)
    if not path.is_file():
        return None, "REFIT_MISSING"
    if path.stat().st_size > 64 * 1024**2:
        return None, "REFIT_MISMATCH"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PREVIOUS_SHA:
        return None, "REFIT_MISMATCH"
    with ZipFile(BytesIO(raw)) as z:
        baseline = json.loads(z.read("runs.json"))["meld"]["speaker"]
    require(paired.digest(baseline) == REFERENCE_SHA, "unexpected archived MELD reference")
    return baseline, "REUSE_R07"


def meld_inputs(root, tiny):
    data, plan = paired.data_for(root, tiny)
    if data is None:
        return None, plan
    previous, source = (None, "SYNTHETIC") if tiny else archived_control(root)
    initial = paired.initial_hash(MeldModel("speaker", seed=SEED))
    if previous is not None and previous["identity"]["initial"] != initial:
        source = "REFIT_INITIALIZATION"
    modes = MELD_MODES[1:] if source == "REUSE_R07" else MELD_MODES
    return data, dict(plan, control=source, initial=initial, modes=list(modes))


def prepare(tiny, head, location, *, qualification):
    require(json_identity(yaml.safe_load((ROOT / CONFIG).read_bytes())) == json_identity(PLAN)
            and list(MODES) == ARMS and MODEL_MODES == MELD_MODES, "study plan changed")
    data, options, prior, rows = certify_inputs(tiny, head, location, qualification=False, synthetic_turns=True)
    require(tiny or (prior["reference_sha256"] == BASELINE_SHA256 and len(rows) == 1960
                     and (prior["epochs"], prior["steps_per_epoch"]) == (30, 7)),
            "archived IEMOCAP baseline changed")
    meld, plan = meld_inputs(ROOT, tiny)
    counts = {"iemocap": histogram(data["train"], 6)}
    if meld is not None:
        counts["meld"] = histogram(meld["train"], 7)
        require(tiny or counts["meld"] == MELD_COUNTS, "MELD training class counts changed")
    new = ARMS if tiny else PLAN["train"]
    checks = {}
    if qualification:
        device = torch.device("cpu" if tiny else "cuda:0")
        checks = {"model": probe(SEED, device), "peak_reserved_bytes": {}, "real_forward_calls": 0,
                  "updates": 0, "free_disk_bytes": disk_usage(location).free}
        require(tiny or checks["free_disk_bytes"] > 2 << 30, "insufficient checkpoint space")
        if meld is not None:
            checks["meld_probe"] = qualify_meld(device, counts["meld"], plan["modes"])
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
                   meld=plan, train_counts=counts)
    options["binding"] = json_identity(binding)
    return data, options, dict(binding, binding_sha256=options["binding"], checks=checks), rows
