"""Protocol B scope, immutable role manifests and nested selection."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import DIMS
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import (
    CLASS_ORDER, HOLD, PROJECTION_MANIFEST, SPLITS, TRAIN_DEV_COUNTS,
    load_projected_train_dev, validate_hold,
)
from scripts.analysis.models.multidag_cl.post_ph.internal_protocol import metadata
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING, load_recipe
from scripts.runtime.multidag_cl_group_isolated.budget import assignments
from scripts.runtime.multidag_cl_group_isolated.protocol import (
    CONFIG_DIR, PROJECTION_FIELDS, SESSIONS, describe, population, read_frozen, read_json,
)
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file

TASK = "R2-GENERALIZATION-001"
SCHEMA = "merc_v1_nested_session_v1"
GROUP = "merc_r2_generalization_001"
START_HEAD = "83d02117ea3bc38e5ce027ac694795b7c0d7b6b4"
CONFIG = Path("configs/multidag_cl/r2_generalization_001/protocol_b.yaml")
GRID = (30, 60, 90, 120, 150)
SMOKE_GRID = (1, 2, 3, 4, 5)
PAIRS = tuple(combinations(SESSIONS, 2))
COUNTS = dict(zip(SESSIONS, ((28, 1373), (30, 1356), (32, 1569), (10, 532))))
RULE = ("max_session_mean_weighted_f1", "min_session_mean_hard_nll", "min_updates")
VIEWS = ("FULL", "REMOVE_ALL_STRICT_PAST", "REMOVE_SAME_STRICT_PAST",
         "REMOVE_OTHER_STRICT_PAST", "REMOVE_T", "REMOVE_A", "REMOVE_V")
HOLD_RECORD = {**HOLD, "TEST_TOUCHED": "NO"}


def recipe(root):
    config = yaml.safe_load((root / CONFIG).read_bytes())
    expected = {"schema": SCHEMA, "enabled": True, "model": "DESIGN_003_P_Track_L0",
                "seed": 100, "inner_updates": list(GRID), "synthetic_inner_updates": list(SMOKE_GRID),
                "bootstrap": {"resamples": 2000, "seed": 7100}, "test": "HOLD"}
    if json_identity(config) != json_identity(expected):
        raise ValueError("Protocol B must use the enabled frozen recipe")
    parent = load_recipe()
    return {**config, "training": {k: v for k, v in TRAINING.items() if k not in ("epochs", "steps_per_epoch")},
            "v1_recipe_sha256": json_identity(parent), "label_order": list(CLASS_ORDER),
            "selection": list(RULE), "interventions": list(VIEWS)}


class Population:
    """Train-only dialogue index with immutable canonical row order."""

    def __init__(self, items, certificate, *, synthetic):
        self.items, self.by_dialogue, self.rows = {}, {}, []
        self.certificate, self.synthetic = certificate, synthetic
        seen = set()
        for item in items:
            did = item["dialogue_id"]
            ids = item["utterance_ids"]
            labels = item["labels"].tolist()
            slots = item["speaker_ids_int"].tolist()
            if (item["split"] != "train" or did in self.items or not ids
                    or len(ids) != len(labels) or len(ids) != len(slots)):
                raise ValueError("duplicate, empty or non-Train dialogue")
            previous = {}
            rows = []
            for pos, (uid, gold, slot) in enumerate(zip(ids, labels, slots), 1):
                meta = metadata(uid, did)
                actor = meta["speaker_id"]
                if (uid in seen or type(gold) is not int or gold not in range(6)
                        or slot != {"F": 0, "M": 1}[meta["speaker"]] or meta["session"] not in SESSIONS):
                    raise ValueError("invalid or duplicate Train turn, actor or slot")
                prior = previous.get(actor)
                other = pos - 1 - sum(r["actor"] == actor for r in rows)
                rows.append({"utterance_id": uid, "dialogue_id": did, "position": pos,
                             "session": meta["session"], "actor": actor, "speaker_slot": slot,
                             "gold": gold, "history_length": pos - 1, "other_history": other,
                             "same_history": pos - 1 - other, "previous_gold": prior,
                             "shift": "NO_HISTORY" if prior is None else "SHIFT" if prior != gold else "STABLE"})
                previous[actor] = gold
                seen.add(uid)
            self.items[did], self.by_dialogue[did] = item, rows
            self.rows.extend(rows)
        for session in SESSIONS:
            rows = self.turns((session,))
            counts = len({row["dialogue_id"] for row in rows}), len(rows)
            if ({row["actor"] for row in rows} != {session + s for s in "FM"}
                    or (not synthetic and (counts != COUNTS[session] or {r["gold"] for r in rows} != set(range(6))))):
                raise ValueError(f"unexpected actor, class or population support in {session}")

    def ids(self, sessions):
        return [did for did, rows in self.by_dialogue.items() if rows[0]["session"] in sessions]

    def turns(self, sessions):
        return [row for row in self.rows if row["session"] in sessions]

    def manifest(self, sessions):
        ids, rows = self.ids(sessions), self.turns(sessions)
        support = Counter(row["gold"] for row in rows)
        return {"sessions": list(sessions), "actors": sorted({r["actor"] for r in rows}),
                "dialogues": len(ids), "utterances": len(rows), "dialogue_ids": ids,
                "class_support": [support[i] for i in range(6)], "rows_sha256": json_identity(rows)}


def synthetic_population():
    generator = torch.Generator().manual_seed(7100)
    items = []
    for i, session in enumerate(SESSIONS):
        for j in range((4, 5, 7, 10)[i]):
            length = 1 if j == 0 else 8 + (i + j) % 3
            did = f"{session}F_impro{j:02d}"
            slots = [int((t + j) % 4 >= 2) for t in range(length)]
            items.append({"dialogue_id": did, "split": "train", "labels": (torch.arange(length) + i + j) % 6,
                          "speaker_ids_int": torch.tensor(slots), "utterance_ids": tuple(
                              f"{did}_{'FM'[s]}{t:03d}" for t, s in enumerate(slots)),
                          **{k: torch.randn(length, d, generator=generator) for k, d in DIMS.items()}})
    return Population(items, {"fixture": SCHEMA, "feature_seed": 7100, **HOLD_RECORD}, synthetic=True)


def real_population(root, projection_dir):
    frozen, _ = read_frozen(root)
    reference = frozen["formal_f0"]
    path = projection_dir / PROJECTION_MANIFEST
    certificate = read_json(path)
    validate_hold(certificate)
    expected = {**frozen["certified_projection"], **HOLD, "splits": list(SPLITS),
                "split_counts": TRAIN_DEV_COUNTS, "source_data_identity": reference["data_identity"]}
    if {key: certificate.get(key) for key in PROJECTION_FIELDS} != expected:
        raise ValueError("projection provenance differs from the certified Train/Dev-only package")
    datasets, verified = load_projected_train_dev(
        projection_dir, SimpleNamespace(manifest={"data_identity": reference["data_identity"]}))
    if verified != expected:
        raise ValueError("projection changed during certification")
    records = {key: population(dataset) for key, dataset in datasets.items()}
    for key, rows in records.items():
        actual = describe(rows)
        if ({k: actual[k] for k in ("dialogues", "utterances")} | {"sha256": actual["order_sha256"]}
                != reference["population"][key] or actual["labeled_tape_sha256"] != reference["labeled_tape_sha256"][key]):
            raise ValueError(f"canonical {key} population differs from the certificate")
    for column in (0, 1):
        if {r[column] for r in records["train"]} & {r[column] for r in records["dev"]}:
            raise ValueError("original Train overlaps original Dev")
    for session in SESSIONS:
        fold = frozen["folds"][session]
        for role, match in (("fit", False), ("held_out", True)):
            if describe([row for row in records["train"] if (row[1][:5] == session) == match]) != fold[role]:
                raise ValueError(f"canonical Train population differs for {session}/{role}")
    train = datasets["train"]
    return Population((train[i] for i in range(len(train))), {
        "projection": verified, "provenance_sha256": sha256_file(path),
        "population_registry_sha256": sha256_file(root / CONFIG_DIR / "fold_identities.json"),
    }, synthetic=False)


def pair_name(pair):
    return "_".join(pair)


def role_manifests(data):
    result = {}
    for outer in SESSIONS:
        fit = tuple(s for s in SESSIONS if s != outer)
        result[f"{outer}/OUTER_FIT"] = data.manifest(fit)
        result[f"{outer}/OUTER_EVALUATION"] = data.manifest((outer,))
    for outer, val, pair in assignments():
        result[f"{outer}/{val}/INNER_FIT"] = data.manifest(pair)
        result[f"{outer}/{val}/INNER_VALIDATION"] = data.manifest((val,))
    return {key: {**value, "role_sha256": json_identity([key, value])} for key, value in result.items()}


def seal(payload):
    return {**payload, "sha256": json_identity(payload)}


def unseal(record):
    payload = {k: v for k, v in record.items() if k != "sha256"}
    if record.get("sha256") != json_identity(payload):
        raise ValueError("receipt SHA256 mismatch")
    return payload


def select_budget(views, grid):
    """Require all inner views and all grid points before ranking any fold."""
    expected = {(outer, val) for outer, val, _ in assignments()}
    if {(row["outer"], row["validation"]) for row in views} != expected or len(views) != len(expected):
        raise ValueError("missing, duplicate or foreign inner validation views")
    selected = {}
    for outer in SESSIONS:
        members = [row for row in views if row["outer"] == outer]
        if any(tuple(sorted(map(int, row["metrics"]))) != grid for row in members):
            raise ValueError("inner validation metrics differ from frozen budget grid")
        scores = {}
        for u in grid:
            metrics = [row["metrics"][str(u)]["metrics"] for row in members]
            wf1, ce = (np.array([m[key] for m in metrics]) for key in ("weighted_f1", "hard_nll"))
            if not np.isfinite(wf1).all() or not np.isfinite(ce).all():
                raise ValueError("nonfinite inner budget score")
            scores[str(u)] = {"weighted_f1": float(wf1.mean()), "hard_nll": float(ce.mean())}
        chosen = min(grid, key=lambda u: (-scores[str(u)]["weighted_f1"], scores[str(u)]["hard_nll"], u))
        selected[outer] = {"updates": chosen, "session_mean_by_update": scores}
    return selected
