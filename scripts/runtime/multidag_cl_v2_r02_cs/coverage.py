"""Authenticate Train metadata and replay the frozen sampler without a model or features."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import torch

from datasets.iemocap.tav_full_audit_dataset import LABEL_VOCAB, MANIFEST_FIELDS, integer
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.post_ph.internal_protocol import metadata
from scripts.runtime.multidag_cl_design003_p2.history import DESIGN_SHA, PAIRED_SHA
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import members
from scripts.runtime.multidag_cl_group_isolated.protocol import describe, SESSIONS
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_r01_r.spec import PROJECTION_HASHES
from scripts.workflows.benchmarks.run_merc_design005_cie import P_TAPE

from .pairing import Turn, generator, replay_batch
from .spec import EPOCHS, EXPORTED_TAPE_SHA, R01_ARCHIVE_SHA, TASK


def prior_train_evidence(path, *, expected_archive_sha=R01_ARCHIVE_SHA, expected_tape_sha=EXPORTED_TAPE_SHA):
    if sha256_file(path) != expected_archive_sha:
        raise ValueError("R01-R archive outer SHA differs")
    with tarfile.open(path, "r:gz") as archive:
        index = members(archive)
        identity = json.load(archive.extractfile(index["identity.json"]))
        receipt = json.load(archive.extractfile(index["preflight.json"]))
        tape_bytes = archive.extractfile(index["sampler_tape.json"]).read()
    validate_hold(identity)
    validate_hold(receipt)
    history = identity["history"]
    if (receipt["status"] != "PASS" or receipt["optimizer_updates"] != 0 or identity["mode"] != "formal"
            or receipt["identity_sha256"] != json_identity(identity)
            or sha256(tape_bytes).hexdigest() != expected_tape_sha or receipt["sampler_sha256"] != expected_tape_sha
            or history["status"] != "CERTIFIED" or history["identity"]["sampler_sha256"] != P_TAPE
            or any((history["assets"][name]["sha256"], history["assets"][name]["status"]) != (digest, "BYTE_IDENTITY_PASS")
                   for name, digest in (("original", DESIGN_SHA), ("paired", PAIRED_SHA)))):
        raise ValueError("R01-R archived preflight, P history or exported tape identity differs")
    return json.loads(tape_bytes)["train"], identity["population"]["train"], identity["projection"]


def manifest_turns(path):
    dialogues = defaultdict(list)
    observed, asset_dialogues = set(), {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(MANIFEST_FIELDS) <= set(fields):
            raise ValueError("invalid TAV manifest fields")
        for row in reader:
            if row["split"] == "dev":
                continue
            if row["split"] != "train":
                raise ValueError("expected Train/Dev-only manifest")
            uid, did = row["utterance_id"], row["dialogue_id"]
            identity = metadata(uid, did)
            position = integer(row["canonical_dialogue_order"], "canonical_dialogue_order")
            label = integer(row["benchmark_label_id"], "benchmark_label_id")
            asset_id = row["asset_dialogue_id"]
            asset_index = integer(row["asset_row_index"], "asset_row_index")
            if (uid in observed or identity["speaker"] != row["speaker"] or position < 1 or asset_index < 0
                    or label not in range(len(LABEL_VOCAB)) or row["benchmark_label"] != LABEL_VOCAB[label]
                    or not asset_id or asset_dialogues.setdefault(asset_id, did) != did):
                raise ValueError("invalid canonical Train identity, position, speaker or label")
            observed.add(uid)
            dialogues[did].append((asset_id, asset_index, Turn(uid, label, identity["session"],
                                                             identity["speaker_id"], position)))
    result = {}
    for did, rows in dialogues.items():
        turns = tuple(sorted((turn for _, _, turn in rows), key=lambda turn: turn.position))
        if (len({turn.position for turn in turns}) != len(rows) or len({a for a, _, _ in rows}) != 1
                or sorted(i for _, i, _ in rows) != list(range(len(rows)))):
            raise ValueError("invalid canonical Train dialogue ordering")
        result[did] = turns
    return result


def read_real_inputs(projection_dir, archive):
    tape, historical, projection = prior_train_evidence(archive)
    for name, expected in PROJECTION_HASHES.items():
        if sha256_file(projection_dir / name) != expected:
            raise ValueError(f"frozen projection byte identity differs: {name}")
    provenance = json.loads((projection_dir / "train_dev_provenance.json").read_bytes())
    validate_hold(provenance)
    if {key: provenance[key] for key in projection} != projection or projection["splits"] != ["train", "dev"]:
        raise ValueError("Train/Dev-only projection receipt differs from certified history")
    dialogues = manifest_turns(projection_dir / "model_input_manifest.csv")
    if (len(dialogues) != 100 or sum(map(len, dialogues.values())) != 4830
            or set(historical["dialogue_ids"]) != set(dialogues)):
        raise ValueError("unexpected frozen Train population")
    labeled = [(turn.uid, did, turn.label) for did in historical["dialogue_ids"] for turn in dialogues[did]]
    if describe(labeled) != historical or set(historical["sessions"]) != set(SESSIONS) or len(historical["actors"]) != 8:
        raise ValueError("Train canonical identities/order, six-class support, Sessions or actors differ")
    return dialogues, tape


def _coverage(valid, paired):
    return {"valid": valid, "paired": paired, "coverage": paired / valid if valid else None}


def _distribution(values):
    if not values:
        return None
    tensor = torch.tensor(list(values), dtype=torch.float64, device="cpu")
    levels = torch.tensor([0., .05, .5, .95, 1.], dtype=tensor.dtype, device="cpu")
    return {"count": len(tensor), "mean": float(tensor.mean()), "min_p05_median_p95_max": torch.quantile(tensor, levels).tolist()}


def replay(dialogues, tape, *, formal):
    """Check exact ordered batch IDs, then report Train-only pairing and exposures."""
    if not tape or list(map(str, range(1, len(tape) + 1))) != list(sorted(tape, key=int)) or formal and len(tape) != EPOCHS:
        raise ValueError("frozen tape does not contain the expected contiguous epochs")
    pair_rng, lambda_rng = generator("pairing"), generator("lambda")
    exposure = {turn.uid: {"valid": 0, "anchor": 0, "partner": 0, "anchor_weight": 0., "partner_weight": 0.}
                for turns in dialogues.values() for turn in turns}
    if len(exposure) != sum(map(len, dialogues.values())):
        raise ValueError("duplicate utterance in frozen Train population")
    rows, lambdas, epoch_reports = [], [], []
    valid, paired, frequencies = Counter(), Counter(), Counter()
    directed, undirected = Counter(), Counter()
    for epoch in range(1, len(tape) + 1):
        batches = tape[str(epoch)]
        if formal and [len(b["dialogue_ids"]) for b in batches] != [16] * 6 + [4]:
            raise ValueError("wrong frozen 16x6 + 4 schedule")
        if Counter(did for batch in batches for did in batch["dialogue_ids"]) != Counter(dialogues.keys()):
            raise ValueError("frozen epoch must visit each Train dialogue exactly once")
        epoch_edges, epoch_actors = Counter(), Counter()
        for batch_index, batch in enumerate(batches, 1):
            ids = batch["dialogue_ids"]
            ordered = [(did, [turn.uid for turn in dialogues[did]]) for did in ids]
            turns = [turn for did in ids for turn in dialogues[did]]
            if batch["valid_targets"] != len(turns) or batch["sha256"] != json_identity(ordered):
                raise ValueError("ordered utterance identities differ from the frozen batch")
            edges, weights, stats = replay_batch(turns, pair_rng, lambda_rng)
            valid.update((turn.label, turn.session) for turn in turns)
            for turn in turns:
                exposure[turn.uid]["valid"] += 1
            for (left, right), weight in zip(edges, weights.tolist()):
                a, p = turns[left], turns[right]
                paired[a.label, a.session] += 1
                frequencies[a.session, p.session] += 1
                directed[a.uid, p.uid] += 1
                epoch_edges[a.uid, p.uid] += 1
                undirected[tuple(sorted((a.uid, p.uid)))] += 1
                exposure[a.uid]["anchor"] += 1
                exposure[p.uid]["partner"] += 1
                exposure[a.uid]["anchor_weight"] += weight
                exposure[p.uid]["partner_weight"] += 1 - weight
                epoch_actors[a.actor] += 1
                lambdas.append(weight)
            rows.append({"epoch": epoch, "batch": batch_index, "dialogues": len(ids),
                         "batch_sha256": batch["sha256"], **stats})
        epoch_reports.append({"epoch": epoch, "actor_anchors": dict(sorted(epoch_actors.items())),
                              "repeated_directed_within_epoch": sum(n - 1 for n in epoch_edges.values()),
                              "reciprocal_undirected": sum((b, a) in epoch_edges for a, b in epoch_edges) // 2})
    classes = {name: _coverage(sum(valid[c, s] for s in SESSIONS), sum(paired[c, s] for s in SESSIONS))
               for c, name in enumerate(LABEL_VOCAB)}
    sessions = {s: _coverage(sum(valid[c, s] for c in range(6)), sum(paired[c, s] for c in range(6))) for s in SESSIONS}
    overall = _coverage(sum(valid.values()), sum(paired.values()))
    gates = {"overall_at_least_70pct": overall["valid"] > 0 and 10 * overall["paired"] >= 7 * overall["valid"],
             "each_class_at_least_50pct": all(x["valid"] and 2 * x["paired"] >= x["valid"] for x in classes.values()),
             "each_session_has_pairs": all(x["paired"] > 0 for x in sessions.values())}
    return {**HOLD, "task": TASK, "schema": "v2_r02_cs_pairing_coverage_v1", "mode": "formal" if formal else "synthetic",
            "status": ("PASS" if all(gates.values()) else "BELOW_TARGET") if formal else "SYNTHETIC_ONLY",
            "gates": gates, "overall": overall, "classes": classes, "sessions": sessions,
            "class_session": {name: {s: _coverage(valid[c, s], paired[c, s]) for s in SESSIONS}
                              for c, name in enumerate(LABEL_VOCAB)},
            "session_pairs": {a: {b: frequencies[a, b] for b in SESSIONS} for a in SESSIONS},
            "pair_reuse": {"directed_exposures": sum(directed.values()), "unique_directed": len(directed),
                           "unique_undirected": len(undirected), "max_directed_reuse": max(directed.values(), default=0),
                           "max_undirected_reuse": max(undirected.values(), default=0)},
            "lambda": _distribution(lambdas), "partner_weight": _distribution([1 - x for x in lambdas]),
            "turn_weight_exposure": _distribution([r["anchor_weight"] + r["partner_weight"] for r in exposure.values()]),
            "epochs": epoch_reports, "batches": rows, "exposure": exposure,
            "zero_pair_batches": [[r["epoch"], r["batch"], r["zero_pair_reason"]] for r in rows if not r["pair_count"]],
            "short_tail_batches": [[r["epoch"], r["batch"], r["real_denominator"], r["pair_count"]]
                                   for r in rows if r["dialogues"] < 16]}
