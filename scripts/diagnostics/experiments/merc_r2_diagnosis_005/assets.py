"""Authenticate the historical ZIP, certified Train view and four fixed endpoints."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np
import torch

from datasets.iemocap.tav_full_audit_dataset import COUNTS, TAVAuditDataset
from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003, PRODUCT, SEEDS
from scripts.analysis.models.multidag_cl.protocol_b_analysis import SCORE_COLUMNS
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS
from scripts.runtime.multidag_cl_group_isolated.budget import assignments
from scripts.runtime.multidag_cl_group_isolated.protocol import (
    CONFIG_DIR, PROJECTION_FIELDS, describe, population, read_frozen,
)
from scripts.runtime.multidag_cl_protocol_b.protocol import (
    GRID, HOLD_RECORD, PAIRS, RULE, SCHEMA, TASK, Population, pair_name, recipe,
    role_manifests, select_budget, unseal,
)
from scripts.runtime.multidag_cl_protocol_b.training import exposure, tape
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.workflows.benchmarks.run_merc_design005_cie import P_DIGESTS

from . import LABELS, ROOT, SESSIONS

JSON_FILES = ("protocol_manifest", "source_identity", "data_identity", "role_manifests", "budget_lock",
              "sampler_manifest", "outer_checkpoint_manifest", "test_access_counters", "split_preflight",
              "gpu_preflight", "run_state")
CSV_FILES = ("population", "oof_predictions")
PROJECTION_FILES = ("train_dev_provenance.json", "model_input_manifest.csv", "train_dev_tav.pkl")


class AssetHold(ValueError):
    def __init__(self, failures):
        super().__init__("historical asset authentication failed")
        self.failures = failures


@dataclass(frozen=True)
class Historical:
    archive_sha256: str
    records: dict
    rows: dict
    folds: dict


def authenticated_zip(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Protocol B archive SHA256 mismatch: {path} (expected {digest})")
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate Protocol B archive member")
        checksums = {}
        for line in archive.read("SHA256SUMS.txt").decode("ascii").splitlines():
            expected, name = line.split("  ", 1)
            if name in checksums:
                raise ValueError("duplicate Protocol B checksum entry")
            checksums[name] = expected

        def read(name):
            value = archive.read(name)
            if sha256(value).hexdigest() != checksums.get(name):
                raise ValueError(f"invalid Protocol B member checksum: {name}")
            return value

        records = {name: json.loads(read(name + ".json")) for name in JSON_FILES}
        rows = {name: list(csv.DictReader(StringIO(read(name + ".csv").decode("utf-8")))) for name in CSV_FILES}
    return records, rows


def authenticate_protocol(records, cfg, *, synthetic=False):
    protocol = records["protocol_manifest"]
    source = records["source_identity"]
    hold = records["test_access_counters"]
    lock, split, run_state = (records[name] for name in ("budget_lock", "split_preflight", "run_state"))
    roles = records["role_manifests"]
    step = cfg["protocol_b"]["step"]
    mode = "synthetic" if synthetic else "formal"
    grid = tuple(protocol["grid"])
    if (hold != HOLD_RECORD or protocol["task"] != TASK or protocol["schema"] != SCHEMA
            or protocol["mode"] != mode or run_state["phase"] != "analysis_complete"
            or protocol["source"] != source or protocol["data"] != records["data_identity"]
            or protocol["config"]["label_order"] != list(LABELS)
            or json_identity(protocol["config"]) != json_identity(recipe(ROOT))):
        raise ValueError("wrong historical protocol, source, population certificate, label order or Test policy")
    for record in (protocol, lock, run_state):
        validate_hold(record)
    for record in (lock, split, run_state):
        unseal(record)
    if (split["identity"] != protocol or lock["split_sha256"] != split["sha256"]
            or split["roles"] != roles or protocol["roles_sha256"] != json_identity(roles)
            or split["real_inferences"] != 0 or split["optimizer_updates"] != 0
            or split["protocol_a_dev_used"] is not False
            or lock["run_identity"] != protocol or lock["roles"] != roles
            or lock["grid"] != list(grid) or lock["selection_rule"] != list(RULE)
            or lock["selected"] != select_budget(lock["views"], grid)
            or any(lock["selected"][s]["updates"] != step for s in SESSIONS)):
        raise ValueError(f"inconsistent Protocol B budget lock or non-U{step} outer selection")
    for view, (outer, validation, pair) in zip(
            sorted(lock["views"], key=lambda row: (row["outer"], row["validation"])), sorted(assignments())):
        name = pair_name(pair)
        if (view["outer"] != outer or view["validation"] != validation or view["pair"] != name
                or view["fit_role_sha256"] != roles[f"{outer}/{validation}/INNER_FIT"]["role_sha256"]
                or view["role_sha256"] != roles[f"{outer}/{validation}/INNER_VALIDATION"]["role_sha256"]
                or view["checkpoints"] != lock["inner_trajectories"][name]["checkpoints"]):
            raise ValueError("inner selection view does not bind to its fit/validation role")
    if not synthetic:
        gpu = records["gpu_preflight"]
        unseal(gpu)
        validate_hold(gpu)
        rng = gpu["init"]["first_update_rng"]
        if (source["git_head"] != cfg["protocol_b"]["head"] or grid != GRID
                or gpu["split_sha256"] != split["sha256"]
                or gpu["real_inferences"] != 0 or gpu["optimizer_updates"] != 0
                or any(gpu["init"][k] != digest for k, digest in P_DIGESTS.items())
                or set(rng) != {"python", "numpy", "torch_cpu", "torch_cuda"}):
            raise ValueError("historical source or V1 initialization is inconsistent")


def checkpoint(path, digest, identity, step):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"checkpoint SHA256 mismatch: {path} (expected {digest})")
    payload = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    if payload["identity"] != identity or type(payload["step"]) is not int or payload["step"] != step:
        raise ValueError("checkpoint internal trajectory or step differs from the manifest")
    model = DeepIntegrated003(PRODUCT)
    model.load_state_dict(payload["model"], strict=True)
    if not all(torch.isfinite(param).all() for param in model.parameters()):
        raise ValueError("checkpoint contains nonfinite model parameters")
    return model.eval().requires_grad_(False)


def authenticate_assets(archive_path, run_dir, cfg, *, synthetic=False):
    step = cfg["protocol_b"]["step"]
    digest = cfg["protocol_b"]["sha256"]
    try:
        records, rows = authenticated_zip(archive_path, digest)
        authenticate_protocol(records, cfg, synthetic=synthetic)
        manifest = records["outer_checkpoint_manifest"]
        if set(manifest) != set(SESSIONS):
            raise ValueError("outer checkpoint manifest must contain exactly four Sessions")
    except Exception as exc:
        raise AssetHold([{"asset": str(archive_path), "expected_sha256": digest,
                          "reason": str(exc)}]) from exc
    failures, folds = [], {}
    for session in SESSIONS:
        directory = run_dir / "outer" / session
        path, complete_path = directory / f"u{step}.pt", directory / "complete.json"
        expected = manifest[session]
        try:
            raw = complete_path.read_bytes()
            complete = json.loads(raw)
            unseal(complete)
            if {k: complete[k] for k in ("identity", "checkpoints", "sha256")} != expected:
                raise ValueError("complete.json does not match the official outer checkpoint record")
            identity = complete["identity"]
            schedule = records["sampler_manifest"]["outer"][session]
            lock = records["budget_lock"]
            context = {"budget_sha256": lock["sha256"], "kind": "outer", "session": session}
            init = identity["initialization"]
            trajectory = complete["trajectory"]
            max_tape = records["split_preflight"]["outer_max_tapes"][session]
            expected_schedule = {**max_tape, "order": max_tape["order"][:step]}
            if (identity["schema"] != SCHEMA or identity["context"] != context
                    or identity["updates"] != step or identity["save_steps"] != [step]
                    or set(expected["checkpoints"]) != {str(step)}
                    or init["seeds"] != SEEDS or tuple(init["parameters"]) != PARAMETERS[PRODUCT]
                    or (not synthetic and init != records["gpu_preflight"]["init"])
                    or schedule != expected_schedule or len(schedule["order"]) != step
                    or json_identity(schedule) != identity["tape_sha256"]
                    or [row["step"] for row in trajectory] != list(range(1, step + 1))
                    or trajectory[0]["rng_before_sha256"] != json_identity(init["first_update_rng"])
                    or any({k: row[k] for k in batch} != batch for row, batch in zip(trajectory, schedule["order"]))
                    or any(a["rng_after_sha256"] != b["rng_before_sha256"] for a, b in zip(trajectory, trajectory[1:]))):
                raise ValueError("outer role, update tape, initialization or budget identity mismatch")
            model = checkpoint(path, expected["checkpoints"][str(step)], identity, step)
            folds[session] = {"model": model, "complete": complete, "complete_file_sha256": sha256(raw).hexdigest()}
        except Exception as exc:
            failures.append({"session": session, "asset": str(path), "complete": str(complete_path),
                             "expected_sha256": expected.get("checkpoints", {}).get(str(step)),
                             "reason": str(exc)})
    if failures:
        raise AssetHold(failures)
    return Historical(digest, records, rows, folds)


def train_population(directory, hashes):
    """Read the exact projection bytes, then instantiate only its Train view."""
    frozen, _ = read_frozen(ROOT)
    reference = frozen["formal_f0"]
    blobs = {}
    for name in PROJECTION_FILES:
        path = directory / name
        try:
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != hashes[name]:
                raise ValueError("certified Train/Dev projection SHA256 mismatch")
            blobs[name] = raw
        except (OSError, ValueError) as exc:
            raise AssetHold([{"asset": str(path), "expected_sha256": hashes[name], "reason": str(exc)}]) from exc
    cert = json.loads(blobs["train_dev_provenance.json"])
    validate_hold(cert)
    archived_fields = {key: cert[key] for key in PROJECTION_FIELDS}
    expected = {**frozen["certified_projection"], **{k: HOLD_RECORD[k] for k in PROJECTION_FIELDS if k in HOLD_RECORD},
                "splits": ["train", "dev"], "split_counts": {key: COUNTS[key] for key in ("train", "dev")},
                "source_data_identity": reference["data_identity"]}
    if archived_fields != expected:
        raise ValueError("projection provenance differs from the frozen Train/Dev certificate")
    asset = pickle.loads(blobs.pop("train_dev_tav.pkl"))
    if (set(asset["splits"]) != {"train", "dev"} or set(asset["dialogues"]) !=
            set(asset["splits"]["train"]) | set(asset["splits"]["dev"])
            or set(asset["splits"]["train"]) & set(asset["splits"]["dev"])):
        raise ValueError("projection contains an unexpected split or dialogue")
    manifest = csv.DictReader(StringIO(blobs["model_input_manifest.csv"].decode("utf-8-sig")))
    rows = []
    for row in manifest:
        if row["split"] not in ("train", "dev"):
            raise ValueError("projection manifest contains a forbidden row")
        if row["split"] == "train":
            rows.append(row)
    train_ids = asset["splits"]["train"]
    view = {**asset, "splits": {"train": train_ids, "dev": [], "test": []},
            "dialogues": {did: asset["dialogues"][did] for did in train_ids}}
    counts = {**dict.fromkeys(("dev", "test"), {"dialogues": 0, "utterances": 0}), "train": COUNTS["train"]}
    dataset = TAVAuditDataset(view, rows, split="train", expected_counts=counts)
    records = population(dataset)
    actual = describe(records)
    if ({k: actual[k] for k in ("dialogues", "utterances")} | {"sha256": actual["order_sha256"]}
            != reference["population"]["train"] or actual["labeled_tape_sha256"] != reference["labeled_tape_sha256"]["train"]):
        raise ValueError("projected Train order or label identity mismatch")
    return Population((dataset[i] for i in range(len(dataset))), {
        "projection": archived_fields, "provenance_sha256": hashes["train_dev_provenance.json"],
        "population_registry_sha256": sha256_file(ROOT / CONFIG_DIR / "fold_identities.json"),
    }, synthetic=False)


def bind_population(history, data, step):
    records, rows = history.records, history.rows
    protocol, roles, sampler, lock = (records[k] for k in ("protocol_manifest", "role_manifests",
                                                           "sampler_manifest", "budget_lock"))
    if (data.certificate != records["data_identity"] or json_identity(data.rows) != protocol["population_sha256"]
            or role_manifests(data) != roles or len(roles) != 32):
        raise ValueError("historical population or fit/evaluation role does not match the certified Train projection")
    pop = rows["population"]
    full = rows["oof_predictions"]
    if len(pop) != len(full) or len(pop) != len(data.rows):
        raise ValueError("historical FULL OOF coverage is incomplete")
    budgets = {}
    for session in SESSIONS:
        train_sessions = tuple(s for s in SESSIONS if s != session)
        schedule = tape(data, train_sessions, step)
        complete = history.folds[session]["complete"]
        if (json_identity(schedule) != json_identity(sampler["outer"][session])
                or complete["exposure"] != exposure(data, schedule)):
            raise ValueError(f"{session}: independently computed Train-only tape or exposure differs")
        budgets[session] = {"fit_role_sha256": roles[f"{session}/OUTER_FIT"]["role_sha256"],
                            "role_sha256": roles[f"{session}/OUTER_EVALUATION"]["role_sha256"],
                            "checkpoint_sha256": complete["checkpoints"][str(step)],
                            "complete_sha256": complete["sha256"],
                            "complete_file_sha256": history.folds[session]["complete_file_sha256"],
                            "initialization_sha256": json_identity(complete["identity"]["initialization"]),
                            "tape_sha256": complete["identity"]["tape_sha256"], "step": step}
    for pair in PAIRS:
        name = pair_name(pair)
        schedule = tape(data, pair, protocol["grid"][-1])
        identity = lock["inner_trajectories"][name]["identity"]
        if (json_identity(schedule) != json_identity(sampler["inner"][name])
                or json_identity(schedule) != identity["tape_sha256"]
                or identity["initialization"] != history.folds[pair[0]]["complete"]["identity"]["initialization"]
                or identity["context"] != {"run_sha256": json_identity(protocol), "kind": "inner", "pair": name}
                or identity["save_steps"] != protocol["grid"] or identity["updates"] != protocol["grid"][-1]):
            raise ValueError(f"{name}: historical inner tape or trajectory identity mismatch")
    scores = []
    for row, archived, prediction in zip(data.rows, pop, full):
        expected = {k: str(v) if v is not None else "" for k, v in row.items()}
        session = row["session"]
        fold = budgets[session]
        context = {k: str(fold[k]) for k in ("checkpoint_sha256", "step", "role_sha256")}
        if (archived != expected or {key: prediction[key] for key in expected} != expected
                or prediction["view"] != "FULL" or prediction["outer_fold"] != session
                or prediction["budget_sha256"] != lock["sha256"]
                or {k: prediction[k] for k in context} != context):
            raise ValueError(f"historical FULL row identity mismatch: {row['utterance_id']}")
        logits = np.array([float(prediction[key]) for key in SCORE_COLUMNS], dtype=np.float64)
        if not np.isfinite(logits).all() or int(prediction["predicted"]) != int(logits.argmax()):
            raise ValueError("invalid historical FULL logits or label order")
        scores.append(logits)
    return np.stack(scores), budgets
