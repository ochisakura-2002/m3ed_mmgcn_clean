"""Reuse the certified reference and train only one new fusion rule on the server."""
from hashlib import sha256
from shutil import disk_usage

import torch
import yaml

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, candidate_source_binding, require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, prepare as certify_inputs, qualify
from scripts.runtime.multidag_cl_role_history.runtime import Routing
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from .model import MODES, PSEUDOCOUNT, ReferenceModel, probe
from .spec import ARMS, BASELINE_SHA256, PLAN, PRIOR_SHA256

CONFIG = "configs/multidag_cl/speaker_reference/seed2026.yaml"
LAUNCHER = "scripts/workflows/benchmarks/speaker_reference.sh"


class ReferenceTrial(Routing):
    modes = tuple(ARMS)
    model_type = ReferenceModel
    protocol = PLAN["schema"]


def supplementary_checks(root):
    """Only compare the last result ZIP and stat specific in-repo feature names.

    Never open a MELD file, deserialize a pickle, visit a test split or follow a
    link outside this workspace. Missing optional inputs cannot block a run.
    """
    result = {"previous_archive": {"status": "UNAVAILABLE"},
              "meld_in_repo_files": [], "meld_check": "metadata_only"}
    names = ["third_party/MMGCN_official/MELD_features/MELD_features_raw1.pkl"]
    for folder in ("data/MELD", "data/meld", "datasets/MELD", "MELD_features"):
        names.extend(folder + "/" + name for name in (
            "MELD_features_raw1.pkl", "train_data_roberta_mm.json.feature",
            "dev_data_roberta_mm.json.feature", "speaker_vocab.pkl", "label_vocab.pkl"))
    seen = set()
    for name in names:
        path = root / name
        if path in seen:  # Case-only aliases on Windows refer to the same path.
            continue
        seen.add(path)
        try:
            if path.resolve() == path and path.is_file():
                result["meld_in_repo_files"].append({"path": name, "bytes": path.stat().st_size})
        except (OSError, RuntimeError):
            result["meld_check"] = "incomplete"
    path = root / "outputs/20261220/merc_turn_graph/analysis/batches/turn_graph_2026/turn_graph_2026.zip"
    try:
        if path.resolve() == path and path.is_file() and path.stat().st_size <= 64 * 1024**2:
            value = sha256(path.read_bytes()).hexdigest()
            result["previous_archive"] = {"remote_sha256": value,
                                          "status": "MATCH" if value == PRIOR_SHA256 else "DIFFERENT"}
    except (OSError, RuntimeError):
        pass
    return result


def prepare(tiny, head, location, *, qualification):
    require(json_identity(yaml.safe_load((ROOT / CONFIG).read_bytes())) == json_identity(PLAN)
            and list(MODES) == ARMS and PLAN["reference_count_offset"] == PSEUDOCOUNT, "speaker-reference plan differs")
    data, options, prior, rows = certify_inputs(tiny, head, location, qualification=False)
    require(tiny or (prior["reference_sha256"] == BASELINE_SHA256 and len(rows) == 1960
                     and (prior["epochs"], prior["steps_per_epoch"]) == (30, 7)),
            "the archived baseline differs from the fresh round-five reproduction")
    new = ARMS if tiny else PLAN["train"]
    checks = {}
    if qualification:
        checks = {"model": probe(PLAN["seed"], torch.device("cpu" if tiny else "cuda:0")),
                  "peak_reserved_bytes": {}, "real_forward_calls": 0, "updates": 0,
                  "free_disk_bytes": disk_usage(location).free}
        require(tiny or checks["free_disk_bytes"] > 1 << 30, "insufficient checkpoint space")
        if not tiny:
            checks.update(supplementary_checks(ROOT))
        longest = max(len(item["utterance_ids"]) for ds in data.values() for item in ds)
        for mode in new:
            trial = ReferenceTrial(data, mode, **options)
            require(trial.initialization == prior["initialization"], "unpaired candidate initialization")
            checks["peak_reserved_bytes"][mode] = qualify(
                trial, prior["batches"][0], prior["signatures"][0], longest)
            require(rng_digest(trial.device) == prior["signatures"][0][0], "qualification changed RNG")
            del trial
    paths = [*prior["historical_source_paths"], CONFIG, LAUNCHER]
    sources, generated = bound_inventory(tiny, paths)
    binding = {k: v for k, v in prior.items() if k not in ("binding_sha256", "checks")}
    binding.update(plan=PLAN, historical_source_paths=paths, sources=sources, generated_modules=generated,
                   git_identity={} if tiny else candidate_source_binding(head, sources), arms=ARMS, new=new)
    options["binding"] = json_identity(binding)
    return data, options, dict(binding, binding_sha256=options["binding"], checks=checks), rows
