"""Use authenticated round-eight outputs only when the same reference can be paired."""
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
from scripts.runtime.multidag_cl_role_history.runtime import Routing
from scripts.runtime.multidag_cl_source_mass.training import histogram
from scripts.runtime.multidag_cl_speaker_reference.spec import BASELINE_SHA256
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from .model import MODES, MELD_MODES as MODEL_MODES, Candidate, MeldModel, probe
from .spec import (ARMS, BATCH_SIZE, CONFIG, IEM_MASS_SHA, LAUNCHER, MELD_COUNTS, MELD_MODES,
                   MELD_SHA, PLAN, PREVIOUS, PREVIOUS_SHA, SEED)


class IemoTrial(Routing):
    modes = tuple(ARMS)
    model_type = Candidate
    protocol = PLAN["schema"]


def archived_controls(root):
    path = inside(root / PREVIOUS, root)
    if not path.is_file():
        return None, "REFIT_MISSING"
    if path.stat().st_size > 64 * 1024**2:
        return None, "REFIT_MISMATCH"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PREVIOUS_SHA:
        return None, "REFIT_MISMATCH"
    with ZipFile(BytesIO(raw)) as z:
        receipt = json.loads(z.read("receipt.json"))
        mass = [x for x in json.loads(z.read("dev_predictions.json")) if x["arm"] == "mass"]
        all_runs = json.loads(z.read("runs.json"))["meld"]
        meld = {k: all_runs[k] for k in MELD_SHA}
    require(len(mass) == 1960 and paired.digest(mass) == IEM_MASS_SHA
            and all(paired.digest(meld[k]) == v for k, v in MELD_SHA.items()), "reference record mismatch")
    return dict(receipt=receipt, mass=mass, meld=meld), "REUSE_R08"


def meld_inputs(root, tiny, controls, source):
    data, plan = paired.data_for(root, tiny)
    if data is None:
        return None, plan
    initial = paired.initial_hash(MeldModel("speaker", seed=SEED))
    if controls and any(v["identity"]["initial"] != initial for v in controls["meld"].values()):
        source = "REFIT_INITIALIZATION"
    modes = MELD_MODES[2:] if source == "REUSE_R08" else MELD_MODES
    return data, dict(plan, control=source, initial=initial, modes=list(modes))


def qualify_meld(device, modes):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
        for mode in modes:
            model = MeldModel(mode, seed=SEED).to(device).train()
            n = BATCH_SIZE if device.type == "cuda" else 2
            ids = torch.arange(24, device=device).expand(n, -1) % 9
            args = dict(speakers=ids, mask=ids.ge(0), **{key: torch.randn(n, 24, dim, device=device)
                        for key, dim in (("text", 600), ("audio", 300), ("visual", 342))})
            loss = paired.objective(model(**args), ids % 7, args)
            loss.backward()
            require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()), "MELD synthetic backward failed")
            del model, loss
    peak = 0
    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved(device)
        require(peak <= torch.cuda.get_device_properties(device).total_memory * .8, "MELD memory budget exceeded")
    return {"modes": list(modes), "synthetic_only": True, "peak_reserved_bytes": peak}


def prepare(tiny, head, location, *, qualification):
    require(json_identity(yaml.safe_load((ROOT / CONFIG).read_bytes())) == json_identity(PLAN)
            and list(MODES) == ARMS and MODEL_MODES == MELD_MODES, "study plan changed")
    data, options, prior, rows = certify_inputs(tiny, head, location, qualification=False, synthetic_turns=True)
    require(tiny or (prior["reference_sha256"] == BASELINE_SHA256 and len(rows) == 1960
                     and (prior["epochs"], prior["steps_per_epoch"]) == (30, 7)),
            "archived IEMOCAP baseline changed")
    controls, source = (None, "SYNTHETIC") if tiny else archived_controls(ROOT)
    if controls:
        for key in ("reference_sha256", "batches", "signatures", "initialization"):
            require(json_identity(prior[key]) == json_identity(controls["receipt"][key]),
                    "IEMOCAP replay context changed: " + key)
        rows.extend(controls["mass"])
    meld, plan = meld_inputs(ROOT, tiny, controls, source)
    counts = {"iemocap": histogram(data["train"], 6)}
    if meld is not None:
        counts["meld"] = histogram(meld["train"], 7)
        require(tiny or counts["meld"] == MELD_COUNTS, "MELD training class counts changed")
    new = ARMS if tiny else ARMS[2:] if controls else ARMS[1:]
    checks = {}
    if qualification:
        device = torch.device("cpu" if tiny else "cuda:0")
        checks = {"model": probe(SEED, device), "peak_reserved_bytes": {}, "real_forward_calls": 0,
                  "updates": 0, "free_disk_bytes": disk_usage(location).free}
        require(tiny or checks["free_disk_bytes"] > 2 << 30, "insufficient checkpoint space")
        if meld is not None:
            checks["meld_probe"] = qualify_meld(device, plan["modes"])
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
                   meld=plan, train_counts=counts, reference_source=source)
    options["binding"] = json_identity(binding)
    return data, options, dict(binding, binding_sha256=options["binding"], checks=checks), rows
