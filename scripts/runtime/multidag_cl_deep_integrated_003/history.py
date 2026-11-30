"""Read the frozen F0/D0 and E1 certificates inside a candidate-specific source boundary."""

import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import tarfile

import yaml

from models.multidag_cl.ta_v0 import LABEL_VOCAB
from scripts.analysis.models.multidag_cl.e1_analysis import verify_bundle as verify_e1_bundle
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import PROJECTION_MANIFEST, validate_hold
from scripts.runtime.multidag_cl_e1.history import certify_weights, source_environment
from scripts.runtime.multidag_cl_e1.runtime import E1Runtime
from scripts.runtime.multidag_cl_e1.spec import arm_config as e1_arm_config
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import ROOT, load_inputs, read_config, read_reference
from scripts.runtime.multidag_cl_group_isolated.evaluation import validate_predictions
from scripts.runtime.multidag_cl_group_isolated.protocol import read_frozen, read_json
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.confirm import SOURCE_SCOPE
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_FRONTEND_SOURCE
from scripts.workflows.benchmarks.original_dev_stage_b import canonical
from scripts.workflows.benchmarks.run_original_dev_alignment import AUDITED_SOURCE, check_runtime
from scripts.workflows.benchmarks.run_pil_screen import (
    D0_BATCH, D0_ROOT, F0_RUN, PROJECTION_SHA, STAGE_A_SHA, STAGE_B_SHA, read_history_archive, select_baseline,
)

E1_SHA256 = "daddf8e099840c3394e4596e3155e4094ec6c48ced5423a0e41ac09b151416ed"
E1_BATCH = "e1_seed100_20261130_01"
SOURCE_POLICY = "deep_integrated_003_f0_source_isolation_v1"
CANDIDATE_F0_SCOPE_FILES = {
    "models/multidag_cl/deep_integrated_003/__init__.py",
    "models/multidag_cl/deep_integrated_003/model.py",
}
F0_SCOPE = (*SOURCE_SCOPE, F0_FRONTEND_SOURCE, "scripts/runtime/multidag_cl_fusion",
            "datasets/iemocap/ta_v0_dataset.py",
            ":(exclude)scripts/runtime/multidag_cl_fusion/original_dev_alignment.py",
            ":(exclude)models/multidag_cl/e1")


class HistoryUnavailable(FileNotFoundError):
    """A required optional-in-E1 asset has no fallback in DESIGN_003."""


def verify_frozen_source(*, root=ROOT, audited=AUDITED_SOURCE):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    def paths(raw):
        return [part.decode("utf-8") for part in raw.split(b"\0") if part]

    fields = paths(git("diff", "--name-status", "--no-renames", "-z", audited, "--", *F0_SCOPE))
    changes = dict(zip(fields[1::2], fields[::2]))
    untracked = set(paths(git("ls-files", "-z", "--others", "--exclude-standard", "--", *F0_SCOPE)))
    rejected = {p for p, status in changes.items() if status != "A" or p not in CANDIDATE_F0_SCOPE_FILES}
    rejected.update(untracked - CANDIDATE_F0_SCOPE_FILES)
    if rejected:
        raise ValueError(f"frozen F0 source differs from G4: {sorted(rejected)}")
    archived = git("ls-tree", "-r", "-z", audited)
    archived_paths = {line.split("\t", 1)[1]: line.split()[2] for line in paths(archived)}
    protected = set(paths(git("ls-files", "-z", "--", *F0_SCOPE))) - CANDIDATE_F0_SCOPE_FILES
    # Git's diff respects attributes and checkout conversion. Verify bytes as
    # well, permitting only CRLF normalization on the approved Windows host.
    inventory = {}
    for name in sorted(protected):
        path = root / name
        raw = path.read_bytes()
        blob = git("cat-file", "blob", archived_paths[name])
        if raw != blob and (os.name != "nt" or raw.replace(b"\r\n", b"\n") != blob):
            raise ValueError(f"frozen F0 source bytes differ from G4: {name}")
        inventory[name] = sha256(raw).hexdigest()
    isolated = {p: sha256_file(root / p) for p in sorted(set(changes) | untracked)}
    return {"schema": SOURCE_POLICY, "audited_ref": audited, "isolated": isolated,
            "protected_files": len(inventory), "protected_inventory_sha256": json_identity(inventory)}


def read_registered_history(projection_dir):
    """Compose the original D0 checks through their real public read interfaces."""
    source = verify_frozen_source()
    frozen, raw = read_frozen(ROOT)
    stage_path = ROOT / D0_ROOT / "manifests/batches" / D0_BATCH / "stage_a.json"
    if sha256_file(stage_path) != STAGE_A_SHA:
        raise ValueError("reviewed D Stage A SHA mismatch")
    stage = read_json(stage_path)
    validate_hold(stage)
    if stage["status"] != "PASS" or not stage["numerical_audit"]["numerical_identity"]:
        raise ValueError("reviewed D Stage A numerical identity did not pass")
    historical, best, logs = read_reference(ROOT / F0_RUN, frozen, raw)
    if read_json(projection_dir / PROJECTION_MANIFEST)["sha256"] != PROJECTION_SHA:
        raise ValueError("registered Train/Dev projection SHA differs")
    datasets, entries, projection, summary = load_inputs(projection_dir, frozen, historical, best)
    if canonical(projection) != canonical(stage["projection"]):
        raise ValueError("Train/Dev projection differs from the reviewed D certificate")
    baseline, disposition = select_baseline(read_config(frozen), stage, historical, best, logs, entries)
    return source, stage, raw, historical, datasets, entries, projection, summary, baseline, disposition


def certify_f0(projection_dir, *, git_head, device="cuda"):
    (source, stage, raw, historical, datasets, entries, projection, summary,
     baseline, disposition) = read_registered_history(projection_dir)
    inherited, compatibility = source_environment(stage)
    control = E1Runtime(raw, datasets, "CTRL", experiment={"historical_check": True},
                        pairing=historical["batch_pairing"], device=device, formal_train_dev=True,
                        data_identity=historical["data_identity"], git_head=git_head)
    check_runtime(control, historical)
    hashes, baseline, disposition = certify_weights(control, historical, baseline, disposition)
    if baseline is None or disposition["status"] != "CERTIFIED_REUSE":
        raise HistoryUnavailable(disposition.get("d0_reuse_blocker", "certified D0 is required"))
    identity = {"source_policy": source, "stage_a_sha256": STAGE_A_SHA, "projection": projection,
                "projection_provenance_sha256": sha256_file(projection_dir / PROJECTION_MANIFEST),
                "population": summary, "baseline": disposition, "baseline_checkpoints": hashes,
                "source_compatibility": compatibility, "historical_environment": inherited["environment"],
                "historical_process_diagnostics": inherited["process_diagnostics"],
                "historical_sampler_sha256": json_identity(historical["batch_pairing"])}
    return datasets, entries, historical, baseline, identity


def _archived_rows(package, path):
    return list(csv.DictReader(StringIO(package.extractfile(path).read().decode("utf-8"))))


def verify_e1_sources(inventory):
    if not inventory:
        raise ValueError("E1 source inventory is empty")
    for name, expected in inventory.items():
        source = (ROOT / name).resolve()
        if not source.is_relative_to(ROOT) or not source.is_file():
            raise ValueError(f"E1 historical source is missing or outside the source tree: {name}")
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != expected and (os.name != "nt"
                or sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected):
            raise ValueError(f"E1 historical source SHA mismatch: {name}")
    return {"files": len(inventory), "inventory_sha256": json_identity(inventory)}


def certify_d_archive(path, dev_entries):
    """Use the archived D0 TSV and Best evidence through the original D Stage B reader."""
    path = Path(path)
    if sha256_file(path) != STAGE_B_SHA:
        raise ValueError("reviewed D Stage B archive SHA mismatch")
    with tarfile.open(path, "r:gz") as package:
        stage_raw = package.extractfile("stage_a.json").read()
        if sha256(stage_raw).hexdigest() != STAGE_A_SHA:
            raise ValueError("archived D Stage A receipt SHA mismatch")
        stage = json.loads(stage_raw)
        best = json.load(package.extractfile("d0/reports/validation_best_dev_evidence.json"))
        manifest = json.load(package.extractfile("d0/manifests/run_manifest.json"))
        log = csv.DictReader(StringIO(package.extractfile("d0/logs/epoch_metrics.tsv").read().decode()), delimiter="\t")
        records = list(log)
        validate_hold(stage)
        validate_hold(best, legacy=True)
        if (stage["status"] != "PASS" or not stage["numerical_audit"]["numerical_identity"]
                or stage["projection"]["sha256"] != PROJECTION_SHA or best["split"] != "dev"
                or manifest["optimizer_steps"] != 210 or manifest["best_epoch"] != 21
                or manifest["experiment"]["train_label_smoothing"] != 0.0
                or best["metrics"] != manifest["best_dev_metrics"]):
            raise ValueError("archived D0 recipe, selection or historical reference differs")
        validate_predictions(best["predictions"], dev_entries)
    result = read_history_archive(path, dev_entries, records, best)
    return {"archive_sha256": STAGE_B_SHA, "stage_a_sha256": STAGE_A_SHA,
            "best_epoch": 21, "best": result["Best"]["metrics"], "e30": result["E30"]["metrics"],
            "weight_identity": "REMOTE_REQUIRED", "trajectory_epochs": len(result["history"])}


def certify_e1(path, *, expected_dev=None):
    path = Path(path)
    if sha256_file(path) != E1_SHA256:
        raise ValueError("reviewed E1 archive SHA mismatch")
    receipt = verify_e1_bundle(path)
    with tarfile.open(path, "r:gz") as package:
        preflight = json.load(package.extractfile("preflight.json"))
        protocol = json.load(package.extractfile("analysis_protocol.json"))
        recorded = json.load(package.extractfile("run_identity.json"))["B0"]
        recipe = yaml.safe_load(package.extractfile("configs/seed100.yaml").read())
        b0_recipe = yaml.safe_load(package.extractfile("configs/b0.yaml").read())
        validate_hold(preflight)
        experiment = recorded["experiment"]
        validate_hold(experiment)
        projection = preflight["identity"]["projection"]
        validate_hold(projection)
        sources = verify_e1_sources(preflight["identity"]["files_sha256"])
        if (receipt["mode"] != "formal" or preflight["status"] != "PASS" or preflight["batch_id"] != E1_BATCH
                or preflight["optimizer_updates"] != 0 or experiment["batch_id"] != E1_BATCH
                or experiment["mode"] != "formal" or recorded["optimizer_steps"] != 210
                or recipe != experiment["config"] or b0_recipe != e1_arm_config("B0")
                or experiment["arm_config"] != b0_recipe or recipe["seed"] != 100
                or recipe["protocol"] != "ORIGINAL_CT_MULTIDAG_DEV" or recipe["steps_per_epoch"] != 7
                or recipe["epochs"] != 30 or projection["sha256"] != PROJECTION_SHA
                or projection["splits"] != ["train", "dev"]
                or protocol["population"] != {"dev_dialogues": 20, "dev_utterances": 980, "fit_utterances": 4830}):
            raise ValueError("E1 B0 provenance, projection or recipe differs")
        trajectory = [r for r in _archived_rows(package, "tables/trajectory.csv") if r["arm"] == "B0"]
        overall = [r for r in _archived_rows(package, "tables/overall_metrics.csv") if r["arm"] == "B0"]
        dev = {int(r["epoch"]): r for r in trajectory if r["population"] == "Dev"}
        selected = min(dev, key=lambda e: (-float(dev[e]["weighted_f1"]), float(dev[e]["loss"]), e))
        best_by_endpoint = {r["endpoint"]: int(r["epoch"]) for r in overall}
        if best_by_endpoint != {"Best": selected, "E30": 30} or selected != 13:
            raise ValueError("E1 B0 archived endpoint or Best selector differs")
        predictions = [r for r in _archived_rows(package, "tables/predictions.csv") if r["arm"] == "B0"]
        endpoints = {}
        for endpoint in ("Best", "E30"):
            rows = [{"utterance_id": r["utterance_id"], "dialogue_id": r["dialogue_id"],
                     "true_label": int(r["true_label_id"]), "predicted_label": int(r["predicted_label_id"]),
                     "speaker": int(r["speaker"]), "position": int(r["position"]),
                     "logits": [float(r[f"logit_{k}"]) for k in LABEL_VOCAB],
                     "probabilities": [float(r[f"prob_{k}"]) for k in LABEL_VOCAB]}
                    for r in predictions if r["endpoint"] == endpoint]
            if expected_dev is not None:
                validate_predictions(rows, expected_dev)
            report = next(r for r in overall if r["endpoint"] == endpoint)
            endpoints[endpoint] = {"predictions": rows, "metrics": {k: float(report[k]) for k in
                ("accuracy", "weighted_f1", "macro_f1", "uar", "loss")}}
    if sha256_file(path) != E1_SHA256:
        raise ValueError("E1 archive changed during certification")
    endpoints["trajectory"] = trajectory
    return {**receipt, "batch": E1_BATCH, "arm": "B0", "best_epoch": selected,
            "updates": recorded["optimizer_steps"], "projection": projection["sha256"],
            "population_sha256": protocol["population_sha256"], "overall": overall,
            "checkpoints": recorded["checkpoints"], "historical_head": preflight["identity"]["git_head"],
            "historical_source_inventory": sources}, endpoints
