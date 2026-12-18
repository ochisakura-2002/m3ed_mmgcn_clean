"""Offline analysis of seven independently sealed I007 arms."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import combinations
import json
from math import isclose
from pathlib import Path, PurePosixPath
import re
import stat
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


ARMS = ("V1-R", "V1-N", "V1-LS", "P-R", "A-N", "B-N", "C-N")
MATCH = {"P-R": "V1-R", "A-N": "V1-N", "B-N": "V1-N", "C-N": "V1-N"}
V1_SEEDS = ("42", "100", "2024", "2026", "3407")
HISTORY_MODELS = ("R01-R", "R02-CS", "R03", "R03-BCE", "R04", "R05", "AHR", "BAL", "AB",
                  "C004", "C005", "A006-A", "A006-B")
COHORT = "I007-S100-B02"
I007_HEAD = "365eac30abe915515bae52b5a83978c540a88cf6"
I007_TREE = "c6940ae559ecb498778323368238cd6d72f0559f"
TASK = "MERC-ASTRA-007-INTEGRATION"
HOLD = {"test_policy": "HOLD", **dict.fromkeys(("test_loader_built", "test_labels_inspected",
        "test_forward_count", "test_evaluation_count", "test_checkpoint_selection_count"), 0)}
PREDICTION_COLUMNS = ("seed", "mode", "endpoint", "population", "utterance_id", "dialogue_id", "position",
                      "speaker", "slot", "true_label", "predicted_label", "logits", "probabilities")
KEYS = PREDICTION_COLUMNS[4:10]
SCORE_NAMES = ("accuracy", "weighted_f1", "macro_f1", "uar", "nll", "brier", "ece10")
SIZES = {"Dev": (20, 980), "Fit": (100, 4830)}
TABLES = {"predictions.csv", "mechanism.csv", "trajectory.csv", "updates.csv", "per_class.csv", "confusion.csv"}
COMPLETE = {"TASK_STATE.json", "checkpoint_inventory.json", "SHA256SUMS", "preflight.json", "baseline.json",
            "approval.json", "run/run_identity.json", "run/result.json", "run/last_possible_update.json",
            "analysis.json", "curves.png", "curves.svg", *TABLES}
PARTIAL_STATES = {"PREFLIGHT_PASS", "RUNNING", "RESUMING", "INTERRUPTED", "TRAINING_COMPLETE"}
RECEIPTS = {"archive", "preflight", "approval", "status", "verify", "failure"}
REPEAT = 20000
WF = .7109162689688828
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024


def digest(raw):
    return sha256(raw).hexdigest()


def unique_json(raw):
    def object_pairs(pairs):
        mapped = dict(pairs)
        if len(mapped) != len(pairs):
            raise ValueError("duplicate JSON field")
        return mapped

    def reject_number(value):
        raise ValueError(f"nonfinite JSON value {value}")

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=reject_number)


def read_receipt(root, record):
    if set(record) != {"path", "sha256"} or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
        raise ValueError("expected relative evidence path and external SHA256")
    raw_path = record["path"]
    path = PurePosixPath(raw_path)
    if str(path) != raw_path or path.is_absolute() or ".." in path.parts or ":" in raw_path or "\\" in raw_path:
        raise ValueError("invalid evidence path")
    current = root.resolve()
    for part in path.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("evidence path may not be a symbolic link")
    fs = current.stat()
    if not stat.S_ISREG(fs.st_mode) or fs.st_nlink != 1 or fs.st_size > MAX_FILE_BYTES:
        raise ValueError("evidence is not a bounded, unique regular file")
    raw = current.read_bytes()
    if len(raw) != fs.st_size or digest(raw) != record["sha256"]:
        raise ValueError(f"evidence SHA256 mismatch for {raw_path}")
    return raw


def archive_members(raw, *, complete):
    with ZipFile(BytesIO(raw)) as archive:
        index = archive.infolist()
        names = {item.filename for item in index}
        allowed = COMPLETE | {"failure.json"}
        if (len(index) != len(names) or names - allowed or "SHA256SUMS" not in names
                or "TASK_STATE.json" not in names or complete and not COMPLETE <= names
                or sum(i.file_size for i in index) > MAX_ARCHIVE_BYTES):
            raise ValueError("unexpected native archive inventory")
        for info in index:
            kind = stat.S_IFMT(info.external_attr >> 16)
            if (kind not in (0, stat.S_IFREG) or info.flag_bits & 1 or info.file_size > MAX_FILE_BYTES
                    or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
                raise ValueError("invalid native ZIP member type or size")
        files = {item.filename: archive.read(item) for item in index}
    lines = files.pop("SHA256SUMS").decode("utf-8").splitlines()
    expected = []
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError("invalid native SHA256SUMS member")
        expected.append((match[2], match[1]))
    if len(expected) != len(files) or dict(expected) != {p: digest(b) for p, b in files.items()}:
        raise ValueError("native archive member hash mismatch")
    return files


def identity(record, row, date, *, check_hold=True):
    expected = {"task": TASK, "arm": row["arm"], "scope": "formal", "batch_id": row["batch_id"],
                "experiment_date": date}
    if check_hold:
        expected.update(HOLD, cohort_id=COHORT, head=row["head"])
    for key, value in expected.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"{row['arm']} has inconsistent {key}")
    own = {"group": "I007", "run_id": row["run_id"], "head": row["head"], "seed": 100}
    if any(key in record and record[key] != value for key, value in own.items()):
        raise ValueError("foreign run, head, seed or group")
    if record.get("synthetic_only", False) is not False:
        raise ValueError("synthetic evidence cannot enter the formal summary")


def paired_keys(row):
    return tuple(row[key] for key in KEYS)


def secure_predictions(raw, arm):
    reader = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
        raise ValueError("noncanonical predictions.csv schema")
    groups = {}
    for row in reader:
        if row["seed"] != "100" or row["mode"] not in (arm, "V1") or row["endpoint"] not in ("Best", "E30"):
            raise ValueError("foreign seed, arm or endpoint in predictions")
        if row["population"] not in SIZES or row["mode"] == "V1" and row["population"] != "Dev" or None in row:
            raise ValueError("unapproved prediction population")
        for field in KEYS[2:] + ("predicted_label",):
            row[field] = int(row[field])
        for field in ("logits", "probabilities"):
            row[field] = unique_json(row[field])
        groups.setdefault((row["mode"], row["endpoint"], row["population"]), []).append(row)
    expected = {(mode, endpoint, population) for endpoint in ("Best", "E30")
                for mode, populations in ((arm, SIZES), ("V1", ("Dev",))) for population in populations}
    if set(groups) != expected:
        raise ValueError("missing prediction population or endpoint")
    for (_, _, population), rows in groups.items():
        nd, nt = SIZES[population]
        if len(rows) != nt or len({r["dialogue_id"] for r in rows}) != nd or len({r["utterance_id"] for r in rows}) != nt:
            raise ValueError("incomplete or duplicate formal population")
        ids, seen = {}, set()
        last = None
        for row in rows:
            did = row["dialogue_id"]
            if did != last:
                if did in seen:
                    raise ValueError("noncontiguous dialogue order")
                position = 0
                seen.add(did)
                last = did
            speakers = ids.setdefault(did, {})
            slot = speakers.setdefault(row["speaker"], len(speakers))
            if row["position"] != position or row["slot"] != slot or slot > 1 or not 0 <= row["true_label"] < 6:
                raise ValueError("incorrect formal slots, positions or labels")
            position += 1
        y, z = values(rows)
        p = probability(z)
        observed = np.asarray([row["probabilities"] for row in rows])
        if (observed.shape != p.shape or not np.allclose(p, observed, rtol=1e-5, atol=1e-6)
                or not np.array_equal([r["predicted_label"] for r in rows], p.argmax(1))):
            raise ValueError("prediction columns do not match logit softmax")
    for population in SIZES:
        aligned(groups[(arm, "Best", population)], groups[(arm, "E30", population)])
    for endpoint in ("Best", "E30"):
        aligned(groups[(arm, endpoint, "Dev")], groups[("V1", endpoint, "Dev")])
    return groups


def read_local(raw, arm, groups, hashes):
    reader = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    must = {"arm", "seed", "endpoint", "population", "checkpoint_sha256", "z00", "z11", *KEYS}
    if not must <= set(reader.fieldnames or ()):
        raise ValueError("missing native mechanism columns")
    result = {}
    for row in reader:
        end, pop = row["endpoint"], row["population"]
        if row["arm"] != arm or row["seed"] != "100" or row["checkpoint_sha256"] != hashes.get(end):
            raise ValueError("mechanism evidence has a foreign identity")
        for key in KEYS[2:]:
            row[key] = int(row[key])
        row["logits"] = unique_json(row["z00"])
        row["full"] = unique_json(row["z11"])
        result.setdefault((end, pop), []).append(row)
    if set(result) != {(end, pop) for _, end, pop in groups}:
        raise ValueError("missing mechanism population")
    for (end, pop), rows in result.items():
        expected = groups[(arm, end, pop)]
        aligned(expected, rows)
        _, z = values(rows)
        if not np.array_equal([r["full"] for r in rows], [r["logits"] for r in expected]):
            raise ValueError("mechanism full prediction changed")
        result[end, pop] = z
    return result


def aligned(left, right):
    if len(left) != len(right) or any(paired_keys(a) != paired_keys(b) for a, b in zip(left, right)):
        raise ValueError("paired formal six-key population differs; intersection is prohibited")


def values(rows):
    y = np.asarray([r["true_label"] for r in rows], dtype=np.int64)
    z = np.asarray([r["logits"] for r in rows], dtype=np.float64)
    if z.shape != (len(rows), 6) or not np.isfinite(z).all():
        raise ValueError("invalid prediction logits")
    return y, z


def probability(logits):
    exponent = np.exp(logits - logits.max(1, keepdims=True))
    return exponent / exponent.sum(1, keepdims=True)


def nll(logits, y):
    return np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(y)), y]


def scores(cm, errors, brier, bins):
    observed, predicted = cm.sum(axis=-1), cm.sum(axis=-2)
    n = observed.sum(axis=-1)
    diagonal = cm.diagonal(axis1=-2, axis2=-1)
    class_f = np.divide(2 * diagonal, observed + predicted, out=np.zeros_like(observed, dtype=float),
                        where=observed + predicted > 0)
    recall = np.divide(diagonal, observed, out=np.zeros_like(observed, dtype=float), where=observed > 0)
    return np.stack((diagonal.sum(-1) / n, (observed * class_f).sum(-1) / n, class_f.mean(-1), recall.mean(-1),
                     errors / n, brier / n, np.abs(bins[..., 1] - bins[..., 2]).sum(-1) / n), axis=-1)


def sufficient(rows, order):
    position = {name: i for i, name in enumerate(order)}
    group = np.asarray([position[r["dialogue_id"]] for r in rows])
    y, z = values(rows)
    p = probability(z)
    predicted = z.argmax(1)
    cm = np.zeros((len(order), 6, 6), dtype=np.int64)
    np.add.at(cm, (group, y, predicted), 1)
    zeros = np.zeros(len(order))
    errors = np.bincount(group, weights=nll(z, y), minlength=len(zeros))
    brier = np.bincount(group, weights=np.square(p - np.eye(6)[y]).sum(1), minlength=len(zeros))
    bins = np.zeros((len(order), 10, 3))
    confidence = p.max(1)
    index = np.minimum(9, np.floor(10 * confidence).astype(np.int64))
    for i, weight in enumerate((1, predicted == y, confidence)):
        np.add.at(bins[..., i], (group, index), weight)
    return cm, errors, brier, bins


def enough(record, order):
    if set(record) != set(order):
        raise ValueError("epoch sufficiency dialogue population changed")
    cm, errors, brier, bins = (np.asarray([record[did][key] for did in order]) for key in
                              ("confusion_matrix", "nll_sum", "brier_sum", "bins"))
    if (cm.shape != (len(order), 6, 6) or errors.shape != (len(order),) or brier.shape != errors.shape
            or bins.shape != (len(order), 10, 3) or any(not np.isfinite(a).all() or np.any(a < 0) for a in
                                                     (cm, errors, brier, bins))):
        raise ValueError("epoch sufficiency shape or values differ")
    counts = cm.sum((1, 2))
    if (np.any(counts == 0) or not np.array_equal(counts, bins[:, :, 0].sum(1))
            or not np.array_equal(cm.diagonal(axis1=-2, axis2=-1).sum(1), bins[:, :, 1].sum(1))
            or np.any(bins[:, :, 1] > bins[:, :, 0]) or np.any(bins[:, :, 2] > bins[:, :, 0] + 1e-8)):
        raise ValueError("invalid per-dialogue empirical totals")
    return cm, errors, brier, bins


def common_draws(order, repetitions=REPEAT):
    if not order:
        raise ValueError("empty dialogue sampling population")
    n = len(order)
    matrix = np.random.Generator(np.random.PCG64(20261216)).multinomial(n, [1 / n] * n, size=repetitions)
    return matrix, {"seed": 20261216, "draws": repetitions, "numpy_version": np.__version__, "order": list(order),
                    "matrix_sha256": digest(matrix.astype("<i8").tobytes(order="C"))}


def score_batch(parts, matrix):
    def totals(part):
        return (matrix @ part.reshape(len(part), -1)).reshape((len(matrix), *part.shape[1:]))
    return scores(*(totals(part) for part in parts))


def prepared(parts, matrix):
    n = len(parts[0])
    all_rows = np.ones((1, n), dtype=np.int64)
    return (score_batch(parts, all_rows)[0], score_batch(parts, matrix),
            score_batch(parts, all_rows - np.eye(n, dtype=np.int64)))


def mean_prepared(parts, matrix):
    return tuple(np.stack(items).mean(0) for items in zip(*(prepared(part, matrix) for part in parts)))


def interval(left, right, order):
    point, samples, leave = (b - a for a, b in zip(left, right))
    quantiles = np.quantile(samples, [.025, .975], axis=0, method="linear")
    return {key: {"difference": float(point[i]), "ci95": quantiles[:, i].tolist(),
                  "leave_one_dialogue": {did: float(leave[j, i]) for j, did in enumerate(order)},
                  "leave_sign_counts": {"positive": int((leave[:, i] > 0).sum()),
                                        "negative": int((leave[:, i] < 0).sum()),
                                        "tie": int((leave[:, i] == 0).sum())}}
            for i, key in enumerate(SCORE_NAMES)}


def migrations(y, before, after, selection):
    gold, left, right = y[selection], before[selection], after[selection]
    b, a = left == gold, right == gold
    repair, damage = int((~b & a).sum()), int((b & ~a).sum())
    return {"n": len(gold), "retained": int((b & a).sum()), "repair": repair, "damage": damage, "net": repair - damage,
            "original_correct": int(b.sum()), "original_wrong": int((~b).sum()),
            "wrong_to_different_wrong": int((~b & ~a & (left != right)).sum())}


def movement(left, right, *, local=None):
    aligned(left, right)
    y, za = values(left)
    _, zb = values(right)
    before, after = za.argmax(1), zb.argmax(1)
    all_rows = np.ones(len(y), dtype=bool)
    same_before = {}
    groups = {"SHIFT": [], "STABLE": [], "NO_SAME_SPEAKER": []}
    actors, scripts = [], []
    for i, row in enumerate(right):
        key = row["dialogue_id"], row["speaker"]
        actual = same_before.get(key)
        label = row["true_label"]
        same_before[key] = label
        group = "NO_SAME_SPEAKER" if actual is None else "SHIFT" if actual != label else "STABLE"
        groups[group].append(i)
        did, uid = row["dialogue_id"], row["utterance_id"]
        actor = re.match(r"^(Ses[0-9]{2}).*_([FM])[0-9]{3}$", uid)
        actors.append("".join(actor.groups()) if actor else None)
        scripts.append("improvised" if "impro" in did else "scripted" if "script" in did else None)
    confidence_margin = np.sort(za, axis=1)[:, -1] - np.sort(za, axis=1)[:, -2]
    result = {"all": migrations(y, before, after, all_rows),
              "classes": {i: migrations(y, before, after, y == i) for i in range(6)},
              "dialogue": {did: migrations(y, before, after, np.asarray([r["dialogue_id"] == did for r in right]))
                           for did in sorted({r["dialogue_id"] for r in right})},
              "actor": {name: migrations(y, before, after, np.asarray([item == name for item in actors]))
                        for name in sorted(set(actors) - {None})},
              "script": {name: migrations(y, before, after, np.asarray([item == name for item in scripts]))
                         for name in sorted(set(scripts) - {None})},
              "shift": {key: migrations(y, before, after, np.isin(np.arange(len(y)), group))
                        for key, group in groups.items()},
              "left_top2_margin": {f"{lo}-{hi}": migrations(y, before, after, (confidence_margin >= lo) & (confidence_margin < hi))
                                   for lo, hi in zip((0, .5, 1, 2), (.5, 1, 2, float("inf")))}}
    if local is not None:
        local_before, local_after = local
        a, b = local_before.argmax(1) == y, before == y
        result["historical_four_groups"] = {f"{i}{j}": migrations(y, before, after, (a == bool(i)) & (b == bool(j)))
                                            for i in (0, 1) for j in (0, 1)}
        repairs = ~a & b & (after == y)
        result["historical_repairs_retained"] = {"total": int(repairs.sum()),
             "local_now_correct": int((repairs & (local_after.argmax(1) == y)).sum()),
             "strict_history_still_required": int((repairs & (local_after.argmax(1) != y)).sum())}
    return result


def nll_partitions(left, right):
    aligned(left, right)
    y, before = values(left)
    _, after = values(right)
    old, new = before.argmax(1), after.argmax(1)
    old_right, new_right = old == y, new == y
    delta = nll(after, y) - nll(before, y)
    first = before - before.mean(axis=1, keepdims=True)
    second = after - after.mean(axis=1, keepdims=True)
    r1, r2 = (np.linalg.norm(value, axis=1, keepdims=True) for value in (first, second))
    u1 = np.divide(first, r1, out=np.zeros_like(first), where=r1 > 0)
    u2 = np.divide(second, r2, out=np.zeros_like(second), where=r2 > 0)
    l00, l01, l10, l11 = [nll(radius * direction, y) for radius in (r1, r2) for direction in (u1, u2)]
    active = ((r1 > 0) & (r2 > 0)).ravel()
    radius = np.where(active, (l10 - l00 + l11 - l01) * .5, 0.)
    direction = np.where(active, (l01 - l00 + l11 - l10) * .5, 0.)
    unallocated = np.where(active, 0., delta)
    if not np.allclose(delta, radius + direction + unallocated, atol=1e-9, rtol=1e-9):
        raise ValueError("paired NLL decomposition does not reconstruct its endpoint difference")
    groups = {"stayed_correct": old_right & new_right, "repaired": ~old_right & new_right,
              "damaged": old_right & ~new_right, "same_wrong": ~old_right & ~new_right & (old == new),
              "changed_wrong": ~old_right & ~new_right & (old != new)}
    return {key: {"count": int(mask.sum()), "nll_sum": float(delta[mask].sum()),
                  "nll_contribution": float(delta[mask].sum() / len(y)),
                  "radius_contribution": float(radius[mask].sum() / len(y)),
                  "direction_contribution": float(direction[mask].sum() / len(y)),
                  "unassigned_contribution": float(unallocated[mask].sum() / len(y))}
            for key, mask in groups.items()}


def records_metrics(rows, expected):
    parts = sufficient(rows, sorted({row["dialogue_id"] for row in rows}))
    values = scores(*(x.sum(axis=0) for x in parts))
    reported = (expected["accuracy"], expected["weighted_f1"], expected["macro_f1"], expected["uar"])
    if not np.allclose(values[:4], reported, atol=1e-12, rtol=1e-12) or not isclose(
            float(values[4]), expected["loss"], abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError("committed endpoint does not reproduce")
    return dict(zip(SCORE_NAMES, values.tolist()))


def ready(root, row, date):
    records = row["evidence"]
    arm = row["arm"]
    stage = row["stage"]
    raw_status = read_receipt(root, records["status"])
    status = unique_json(raw_status)
    identity(status, row, date)
    if stage != status["status"]:
        raise ValueError("index stage and committed status differ")
    if stage == "NOT_STARTED":
        if set(records) != {"status"} or not row["reason"] or status.get("optimizer_updates", 0) != 0:
            raise ValueError("unstarted arms require a reason and original zero-update status")
        return None
    if not {"preflight", "archive", "verify"} <= set(records):
        raise ValueError("sealed arm is missing required external records")
    bundle = archive_members(read_receipt(root, records["archive"]), complete=stage == "VERIFIED")
    sha = records["archive"]["sha256"]
    verified = unique_json(read_receipt(root, records["verify"]))
    identity(verified, row, date)
    state = unique_json(bundle["TASK_STATE.json"])
    identity(state, row, date)
    preflight_raw = read_receipt(root, records["preflight"])
    if bundle["preflight.json"] != preflight_raw:
        raise ValueError("internal/external preflight differs")
    preflight = unique_json(preflight_raw)
    identity(preflight, row, date)
    source = preflight["source"]
    if (source["head"] != row["head"] or source["tree"] != preflight["tree"]
            or source.get("revision") != "I007-FIX01" or source.get("revision_base_head") != I007_HEAD
            or source.get("revision_base_tree") != I007_TREE or preflight["status"] != "PASS"
            or preflight["optimizer_updates"] != 0 or preflight["training_authorized"] is not False):
        raise ValueError("historical qualification is not from the indexed arm/head")
    if "failure" in records and bundle.get("failure.json") != read_receipt(root, records["failure"]):
        raise ValueError("failure evidence differs from the archived record")
    if "failure.json" in bundle and "failure" not in records:
        raise ValueError("unindexed archived failure")
    if "approval.json" in bundle or "approval" in records:
        approved_raw = read_receipt(root, records["approval"])
        if bundle["approval.json"] != approved_raw:
            raise ValueError("internal/external approval differs")
        approved = unique_json(approved_raw)
        identity(approved, row, date, check_hold=False)
        if (len(approved) != 13 or approved["approved_head"] != row["head"] or approved["approved"] is not True
                or type(approved["seed"]) is not int or approved["seed"] != 100
                or approved["preflight_sha256"] != records["preflight"]["sha256"]
                or approved["max_updates"] != 210 or approved["max_targets"] != 144900
                or any(type(approved[k]) is not int or approved[k] <= 0
                       for k in ("gpu_budget_seconds", "disk_budget_bytes"))):
            raise ValueError("indexed approval does not bind the approved formal run")
    if stage != "VERIFIED":
        if (stage not in PARTIAL_STATES or not row["reason"] or state["status"] != stage
                or verified.get("partial_archive_sha256") != sha
                or verified.get("partial_archive_verification") != "PASS" or verified.get("partial") is not True
                or verified.get("action") != "verify" or verified.get("status") != stage
                or verified.get("optimizer_updates", 0) != status.get("optimizer_updates", 0)):
            raise ValueError("incomplete arm has no independently verified partial archive")
        return None
    for receipt in (status, verified):
        if (receipt["status"] != "VERIFIED" or receipt["archive_sha256"] != sha
                or receipt["archive_verification"] != "PASS" or receipt["plot_ready"] is not True
                or receipt["optimizer_updates"] != 210):
            raise ValueError("archive has no eligible external verification")
    result = unique_json(bundle["run/result.json"])
    run_id = unique_json(bundle["run/run_identity.json"])
    ledger = unique_json(bundle["run/last_possible_update.json"])
    report = unique_json(bundle["analysis.json"])
    if (state["status"] != "ANALYZED" or state["optimizer_updates"] != 210 or row["reason"]
            or result["synthetic_only"] is not False or report["evidence_scope"] != "PROTOCOL_A_DEV"
            or result["optimizer_steps"] != 210 or result["endpoint_epoch"] != 30 or report["main_targets"] != 144900
            or report["arm"] != arm or report["optimizer_steps"] != 210 or ledger["step"] != 210 or "approval" not in records
            or any(result[k] != v or report[k] != v for k, v in HOLD.items())):
        raise ValueError("archive does not contain the complete original result")
    identity(result["experiment"], row, date)
    if ("runtime" in run_id and run_id["runtime"]["experiment"] != result["experiment"]
            or result["experiment"] != preflight["configuration"]):
        raise ValueError("archive run identity is inconsistent")
    item_hashes = unique_json(bundle["checkpoint_inventory.json"])
    if (item_hashes != result["checkpoints"] or
            report["checkpoint_sha256s"] != {"Best": item_hashes["best_model.pt"], "E30": item_hashes["last_model.pt"]}):
        raise ValueError("native checkpoint inventory differs")
    groups = secure_predictions(bundle["predictions.csv"], arm)
    local = read_local(bundle["mechanism.csv"], arm, groups, report["checkpoint_sha256s"])
    selected = min(result["history"], key=lambda e: (-e["dev"]["weighted_f1"], e["dev"]["loss"], e["epoch"]))
    if (selected["epoch"] != result["best_epoch"] or report["best_epoch"] != result["best_epoch"]
            or [r["epoch"] for r in result["history"]] != list(range(1, 31))):
        raise ValueError("incorrect committed Best or trajectory")
    for (mode, endpoint, population), rows in groups.items():
        if mode == arm:
            ep = result[endpoint]
            raw_rows = ep["predictions"] if population == "Dev" else ep["fit_predictions"]
            aligned(raw_rows, rows)
            if not np.array_equal([r["logits"] for r in raw_rows], [r["logits"] for r in rows]):
                raise ValueError("sealed table and result logits differ")
            native = ep["metrics"] if population == "Dev" else ep["fit_metrics"]
            records_metrics(rows, native)
    baseline = unique_json(bundle["baseline.json"])
    if preflight["baseline_sha256"] != digest(bundle["baseline.json"]):
        raise ValueError("sealed V1 baseline binding differs")
    return {"rows": groups, "local": local, "report": report, "result": result,
            "baseline": baseline, "baseline_sha256": preflight["baseline_sha256"]}


def ranked(arm, entry):
    result, report = entry["result"], entry["report"]
    history = result["history"]
    best = result["Best"]["metrics"]
    tail = history[20:30]
    hits = sum(row["predicted_label"] == row["true_label"] for row in entry["rows"][arm, "Best", "Dev"])
    fit_e30, dev_e30 = history[-1]["fit"], history[-1]["dev"]
    ece = report["endpoints"]["Best"]["Dev"]["ece10"]
    brier = report["endpoints"]["Best"]["Dev"]["brier"]
    ca, wf, ce = (np.asarray([r["dev"][k] for r in tail]) for k in ("accuracy", "weighted_f1", "loss"))
    acc_gap = fit_e30["accuracy"] - dev_e30["accuracy"]
    ce_gap = dev_e30["loss"] - fit_e30["loss"]
    rebound = dev_e30["loss"] - min(row["dev"]["loss"] for row in history)
    ce_slope = float((np.arange(10) - 4.5) @ ce / 82.5)
    tail_hits = sum(round(float(row["dev"]["accuracy"]) * 980) for row in tail)
    q_values = {"best_ce": best["loss"] <= .9744021353672961, "e30_ce": dev_e30["loss"] <= 1.796596549725046,
                "tail_ce": ce.mean() <= 1.4678512631873695, "e30_rebound": rebound <= .8963928992650947,
                "tail_ce_slope": ce_slope <= .046897942866524114}
    g_values = {"tail_hits": tail_hits > 6528, "tail_wf": wf.mean() > .6663645597069008,
                "tail_acc_sd": ca.std() <= .00989795918367349, "e30_hits": round(dev_e30["accuracy"] * 980) >= 655,
                "e30_acc_gap": acc_gap <= .32376515823720786, "e30_ce_gap": ce_gap <= 1.7680611405917739}
    tier = 2 if hits >= 706 and best["weighted_f1"] >= WF else 1 if hits >= 701 and best["weighted_f1"] >= WF else 0
    high = max(history, key=lambda row: (row["dev"]["accuracy"], -row["epoch"]))
    row = {"arm": arm, "tier": tier, "correct": hits, "wf_pass": best["weighted_f1"] >= WF, "best_epoch": result["best_epoch"],
           "best_acc": best["accuracy"], "best_wf": best["weighted_f1"], "best_ce": best["loss"],
           "best_brier": brier, "best_ece10": ece, "tail_acc": float(ca.mean()), "tail_wf": float(wf.mean()),
           "tail_ce": float(ce.mean()), "tail_acc_sd": float(ca.std()), "tail_ce_slope": ce_slope,
           "e30_ce": dev_e30["loss"], "e30_ce_rebound": rebound, "e30_ce_gap": ce_gap, "e30_acc_gap": acc_gap,
           "e30_hits": round(dev_e30["accuracy"] * 980), "tail_hits": tail_hits, "q": all(q_values.values()),
           "g": all(g_values.values()), "q_checks": {k: bool(v) for k, v in q_values.items()},
           "g_checks": {k: bool(v) for k, v in g_values.items()}, "deploy": result["deployment_parameter_count"],
           "max_acc_epoch": high["epoch"], "max_acc": high["dev"]["accuracy"],
           "max_acc_wf": high["dev"]["weighted_f1"], "max_acc_ce": high["dev"]["loss"],
           "max_acc_tied_epochs": [h["epoch"] for h in history if h["dev"]["accuracy"] == high["dev"]["accuracy"]],
           "beats_E1_B0_tail": bool(ca.mean() > .68184 and wf.mean() > .67776 and dev_e30["loss"] < 1.213),
           "beats_F0_tail": bool(ca.mean() > .68398 and wf.mean() > .67848 and dev_e30["loss"] < 1.311)}
    return row


def rank_axes(row):
    return (-row["correct"], row["best_ce"], -row["best_wf"], -row["tail_acc"], -row["tail_wf"],
            row["tail_ce"], row["tail_acc_sd"], row["e30_acc_gap"], row["deploy"])


def subset_rank(rows):
    eligible = [row for row in rows if row["tier"]]
    priority = sorted(eligible, key=lambda r: (-r["tier"], *rank_axes(r), ARMS.index(r["arm"])))
    def dominates(a, b):
        pairs = list(zip(rank_axes(a), rank_axes(b)))
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)
    pareto = [a["arm"] for a in rows if not any(dominates(b, a) for b in rows)]
    return [r["arm"] for r in priority], pareto


def compare_cohort(loaded, *, repetitions=REPEAT):
    comparisons, samplers = {}, {}
    if not loaded:
        return comparisons, samplers
    first_arm = next(iter(loaded))
    first = loaded[first_arm]
    baseline_sha = first["baseline_sha256"]
    for arm, entry in loaded.items():
        if baseline_sha != entry["baseline_sha256"]:
            raise ValueError("arms have different certified historical references")
        for pop in SIZES:
            aligned(first["rows"][first_arm, "Best", pop], entry["rows"][arm, "Best", pop])
    for population in SIZES:
        order = sorted({row["dialogue_id"] for row in first["rows"][first_arm, "Best", population]})
        matrix, receipt = common_draws(order, repetitions)
        samplers[population] = receipt
        endpoints = ("Best", "E30")
        endpoints_data = {end: {arm: entry["rows"][arm, end, population] for arm, entry in loaded.items()}
                          for end in endpoints}
        if population == "Dev":
            for endpoint in endpoints:
                endpoints_data[endpoint]["V1-L0"] = first["rows"]["V1", endpoint, population]
        for end, data in endpoints_data.items():
            prepared_rows = {arm: prepared(sufficient(rows, order), matrix) for arm, rows in data.items()}
            for left, right in combinations(data, 2):
                baseline, candidate = left, right
                if candidate == "V1-L0":
                    baseline, candidate = candidate, baseline
                pre, post = data[baseline], data[candidate]
                local = None
                if baseline == "V1-L0" and end == "Best":
                    historical = np.asarray(first["baseline"][end]["local_logits"], dtype=np.float64)
                    if historical.shape != (len(pre), 6) or not np.isfinite(historical).all():
                        raise ValueError("historical local scores do not match the complete Dev population")
                    local = historical, loaded[candidate]["local"][end, population]
                item = {"interval": interval(prepared_rows[baseline], prepared_rows[candidate], order),
                        "transitions": movement(pre, post, local=local),
                        "nll_partitions": nll_partitions(pre, post)}
                if baseline in loaded and candidate in loaded:
                    local_left = loaded[baseline]["local"][end, population]
                    local_right = loaded[candidate]["local"][end, population]
                    row_sets = (pre, post)
                    data_sets = [list(dict(row, logits=value.tolist()) for row, value in zip(rows, z))
                                 for rows, z in zip(row_sets, (local_left, local_right))]
                    a, b = (prepared(sufficient(rows, order), matrix)[0] for rows in data_sets)
                    full_delta = prepared_rows[candidate][0] - prepared_rows[baseline][0]
                    item["delta_local"] = dict(zip(SCORE_NAMES, (b - a).tolist()))
                    item["delta_relative_history"] = dict(zip(SCORE_NAMES, (full_delta - b + a).tolist()))
                if population == "Dev":
                    support = item["transitions"]["shift"]
                    if [support[k]["n"] for k in ("SHIFT", "STABLE", "NO_SAME_SPEAKER")] != [273, 667, 40]:
                        raise ValueError("formal Dev SHIFT/STABLE populations differ from certified population")
                comparisons[f"{population}/{end}/{candidate}-{baseline}"] = item
        tail = {}
        for arm, entry in loaded.items():
            curves = entry["result"]["history"][20:30]
            populated = [enough(epoch["calibration"][population.lower()]["dialogues"], order) for epoch in curves]
            tail[arm] = mean_prepared(populated, matrix)
        for a, b in combinations(tail, 2):
            comparisons[f"{population}/tail/{b}-{a}"] = {"interval": interval(tail[a], tail[b], order)}
        if population == "Dev":
            for a in loaded:
                comparisons[f"Dev/tail/{a}-V1-L0"] = {"status": "NA", "reason": "historical per-dialogue tail unavailable"}
    return comparisons, samplers


def historical_strata(root, reference, loaded):
    if reference is None or not loaded:
        return {"five_seed_601_168_211": "NA", "unanimous_wrong_14_18": "NA",
                "reason": "no independently verified history index and complete candidate Dev endpoints"}
    entry = unique_json(read_receipt(root, reference))
    if set(entry) != {"protocol", "population", "endpoint", "v1_seeds", "combined14_other"} or (
            entry["protocol"], entry["population"], entry["endpoint"]) != ("protocol_a", "Dev", "Best"):
        raise ValueError("unsupported historical strata index")
    seeds, extra = entry["v1_seeds"], entry["combined14_other"]
    if set(seeds) != set(V1_SEEDS) or not set(extra) <= set(HISTORY_MODELS):
        raise ValueError("the historical strata model definitions differ")
    baseline = next(iter(loaded.values()))["rows"]["V1", "Best", "Dev"]
    y, full = values(baseline)
    used = set()

    def pick(item):
        if item["path"] in used:
            raise ValueError("historical prediction identities must have independent material")
        used.add(item["path"])
        rows = unique_json(read_receipt(root, item))
        if not isinstance(rows, list):
            raise ValueError("expected sealed historical prediction rows")
        slots = {}
        for row in rows:
            local = slots.setdefault(row["dialogue_id"], {})
            slot = local.setdefault(row["speaker"], len(local))
            if row.setdefault("slot", slot) != slot:
                raise ValueError("historical prediction speaker slot differs")
        aligned(baseline, rows)
        labels, logits = values(rows)
        decision = logits.argmax(1)
        if not np.array_equal(decision, [r["predicted_label"] for r in rows]):
            raise ValueError("historical label/decision follows different logits")
        return decision, labels

    seed_predictions = {str(seed): pick(seeds[seed])[0] for seed in V1_SEEDS}
    if not np.array_equal(seed_predictions["100"], full.argmax(1)):
        raise ValueError("historical seed100 predictions disagree with R1")
    ncorrect = (np.stack(tuple(seed_predictions.values())) == y).sum(0)
    strata = {"V1_all_correct": ncorrect == 5, "V1_mixed": (ncorrect > 0) & (ncorrect < 5),
              "V1_all_wrong": ncorrect == 0}
    if [int(mask.sum()) for mask in strata.values()] != [601, 168, 211]:
        raise ValueError("V1 historical five-seed score groups do not match 601/168/211")
    combined = None
    if set(extra) == set(HISTORY_MODELS):
        combined14 = np.stack([seed_predictions["100"], *(pick(extra[m])[0] for m in HISTORY_MODELS)])
        combined18 = np.concatenate((combined14, [z for k, z in seed_predictions.items() if k != "100"]))
        combined = {}
        for key, predictions, expected in (("combined14", combined14, (189, 159)),
                                           ("combined18", combined18, (180, 147))):
            unanimous_wrong = np.all(predictions != y, axis=0)
            same_wrong = unanimous_wrong & np.all(predictions == predictions[0], axis=0)
            if (int(unanimous_wrong.sum()), int(same_wrong.sum())) != expected:
                raise ValueError("historical common-wrong groups disagree with authenticated definitions")
            strata[f"{key}_all_wrong"], strata[f"{key}_same_wrong"] = unanimous_wrong, same_wrong
            combined[key] = {"all_wrong": expected[0], "same_wrong": expected[1]}
    reports = {}
    for arm, candidate in loaded.items():
        candidate_rows = candidate["rows"][arm, "Best", "Dev"]
        aligned(baseline, candidate_rows)
        prediction = values(candidate_rows)[1].argmax(1)
        reports[arm] = {name: migrations(y, seed_predictions["100"], prediction, mask)
                        for name, mask in strata.items()}
    return {"history_index_sha256": reference["sha256"], "five_seed_601_168_211": [601, 168, 211],
            "unanimous_wrong_14_18": combined if combined is not None else "NA", "arms": reports}


def summarize(root, index_record, date):
    index = unique_json(read_receipt(root, index_record))
    if set(index) != {"cohort", "experiment_date", "arms"} or index["cohort"] != COHORT or index["experiment_date"] != date:
        raise ValueError("invalid cohort index identity")
    rows = index["arms"]
    if tuple(row["arm"] for row in rows) != ARMS:
        raise ValueError("the index must contain seven independent arms in frozen order")
    expected_fields = {"arm", "batch_id", "run_id", "head", "stage", "reason", "evidence"}
    history_reference = rows[0].get("historical_index")
    if any(row.get("historical_index") != history_reference for row in rows):
        raise ValueError("all seven rows must bind the same optional historical strata index")
    paths = set()
    loaded, completeness = {}, []
    for row in rows:
        arm = row["arm"]
        batch = f"{COHORT}__{arm}"
        if (set(row) - {"historical_index"} != expected_fields or row["run_id"] != batch or row["batch_id"] != batch
                or not set(row["evidence"]) <= RECEIPTS or not isinstance(row["reason"], str)
                or not re.fullmatch(r"[0-9a-f]{40}", row["head"]) or row["head"] == I007_HEAD):
            raise ValueError("foreign index row identity or evidence key")
        for evidence in row["evidence"].values():
            if evidence["path"] in paths:
                raise ValueError("two evidence roles use the same path")
            paths.add(evidence["path"])
        sealed = ready(root, row, date)
        completeness.append({"arm": arm, "stage": row["stage"], "complete": sealed is not None, "reason": row["reason"]})
        if sealed is not None:
            loaded[arm] = sealed
    if len({row["head"] for row in rows}) != 1:
        raise ValueError("the cohort does not bind one candidate tree")
    table = [ranked(arm, value) for arm, value in loaded.items()]
    priority, pareto = subset_rank(table)
    complete = len(loaded) == len(ARMS)
    comparisons, samplers = compare_cohort(loaded)
    for population in SIZES:
        for a, b in combinations(ARMS, 2):
            for endpoint in ("Best", "E30", "tail"):
                comparisons.setdefault(f"{population}/{endpoint}/{b}-{a}",
                                       {"status": "NA", "reason": "one or both arms are unsealed"})
    for arm in ARMS:
        for endpoint in ("Best", "E30", "tail"):
            comparisons.setdefault(f"Dev/{endpoint}/{arm}-V1-L0",
                                   {"status": "NA", "reason": "candidate endpoint or historical evidence unavailable"})
    metrics = {item["arm"]: item for item in table}
    controls = ("V1-R", "V1-N", "V1-LS")
    matched = {}
    for arm, control in MATCH.items():
        if arm not in metrics:
            matched[arm] = {"status": "NA", "reason": "candidate is unsealed"}
            continue
        row = metrics[arm]
        comparisons_to_controls = {}
        for label in controls:
            if label not in metrics:
                comparisons_to_controls[label] = {"status": "NA", "reason": "control is unsealed"}
                continue
            ref = metrics[label]
            comparisons_to_controls[label] = {"delta_correct": row["correct"] - ref["correct"],
                "delta_wf": row["best_wf"] - ref["best_wf"], "delta_nll": row["best_ce"] - ref["best_ce"],
                "control_q": ref["q"], "control_g": ref["g"], "candidate_q": row["q"], "candidate_g": row["g"]}
        direct = comparisons_to_controls[control]
        matched[arm] = {"control": control, "controls": comparisons_to_controls,
                        "matched_increment": None if "status" in direct else direct["delta_correct"] > 0 and direct["delta_wf"] >= 0}
    confirmation = priority and (max(metrics[a]["tier"] for a in priority) == 2
                                 or any(a in MATCH for a in priority))
    return {"experiment_date": date, "cohort": COHORT, "candidate_head": rows[0]["head"],
            "index_sha256": index_record["sha256"], "completeness": completeness, "complete_comparable": complete,
            "best": table, "all_by_correct": [item["arm"] for item in sorted(table, key=lambda r: -r["correct"])],
            "priority": priority if complete else None, "pareto": pareto if complete else None,
            "discussion": "ENGINEERING_UNDECIDED" if not complete else (
                "DISCUSS_CONFIRMATION" if confirmation else "FULL_HISTORY_DISCUSSION"),
            "resources": {arm: entry["report"]["resources"] for arm, entry in loaded.items()},
            "matched_controls": matched, "samplers": samplers, "comparisons": comparisons,
            "historical_strata": historical_strata(root, history_reference, loaded),
            "scope": ("Paired intervals describe fixed models on this reused Dev population. "
                      "Fit is a training-population diagnostic. Test remains under HOLD.")}


def run(index, index_sha, date, *, root=Path.cwd()):
    if datetime.strptime(date, "%Y%m%d").strftime("%Y%m%d") != date:
        raise ValueError("expected YYYYMMDD")
    root = root.resolve()
    if index.is_absolute():
        index = index.relative_to(root)
    target = root / "outputs" / date / "I007" / "reports" / "batches" / COHORT
    result = summarize(root, {"path": index.as_posix(), "sha256": index_sha}, date)
    for folder in (*target.parents, target):
        if folder.is_symlink():
            raise ValueError("joint report path may not use a symbolic link")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    pending = target.parent / f".pending_i007_{uuid4().hex}"
    pending.mkdir()
    try:
        (pending / "joint.json").write_text(json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n",
                                            encoding="utf-8")
        for name, rows in (("completeness", result["completeness"]), ("best", result["best"])):
            if rows:
                with (pending / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                                         for k, v in row.items()})
        if target.exists():
            raise FileExistsError(target)
        pending.rename(target)
    finally:
        if pending.exists():
            for name in ("joint.json", "completeness.csv", "best.csv"):
                (pending / name).unlink(missing_ok=True)
            pending.rmdir()
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--experiment-date", required=True)
    args = parser.parse_args(argv)
    print(run(args.index, args.index_sha256, args.experiment_date))


if __name__ == "__main__":
    main()
