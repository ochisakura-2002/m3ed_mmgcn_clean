"""Stateless I007 source, schedule, checkpoint and archive verification."""

from copy import deepcopy
import hashlib
import json
from math import fsum, isfinite
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as NATIVE_CONFIG
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import ROOT
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_merc_a006 import evidence
from scripts.runtime.multidag_cl_merc_a006.binding import (
    rng_digest, snapshot_digest, verify_adam, verify_context, verify_embedded_best,
)
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import DIMS, SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.reference import MANIFEST, decode, digest, exact, freeze
from scripts.workflows.benchmarks.run_merc_c004 import (
    CHARTS, CHECKPOINTS, FOLDS, GUARD, RECORDS, RUN_RECORDS, TABLES,
)
from scripts.workflows.benchmarks.run_merc_c005 import validate_approval

from .recipe import close, coefficients, overflow_fields, recipe, verify_step


PARENT = "fb53167d572db256ccdc3dd26cbf811a681fb1f0"
PARENT_TREE = "af361db6249f2e5e2ef623f4e9dbed83f6e5dc89"
I007_HEAD = "365eac30abe915515bae52b5a83978c540a88cf6"
I007_TREE = "c6940ae559ecb498778323368238cd6d72f0559f"
FIX01_COHORT = "I007-S100-B02"
FIX01_REVISION = "I007-FIX01"
FIX01_LOCAL_REVISION = "I007-FIX01-LOCAL"
R1_SHA = "7aa43642c02badf227a2c3a5698e94658fb34be0f7878a758eb495e22a4c3751"
R1_GENERATOR_SHA = "7d06a763e67dca833116273ee7af0d790184fb8f6e7b5efbfb445a937346aede"
TAPE_SHA = "06ae2513a530d48bd94f5bd55bf17a1ebfaa979bac604bb5fec0b8be6b9039d8"
TRAIN_TAPE_SHA = "e29b675f748c0f52baf8fcae9b3d3e2a81f3d1cc7e38eed36093c5991d2bc4fb"
V1_RNG_SHA = "9723968a8e4458a73c3c13543960976324e2d030de0674d022ab9fd71b65340e"


def whitelist():
    paths = set()
    for key in ("v1r", "v1n", "v1ls", "pr", "an", "bn", "cn"):
        paths.update((
            f"configs/multidag_cl/merc_i007_{key}/seed100.yaml",
            f"scripts/runtime/multidag_cl_merc_i007_{key}/runtime.py",
            f"scripts/analysis/models/multidag_cl/merc_i007_{key}.py",
            f"scripts/workflows/benchmarks/run_merc_i007_{key}.py",
            f"tests/models/multidag_cl/merc_i007_{key}/test_i007_{key}.py",
        ))
        if key in ("pr", "an", "bn", "cn"):
            paths.add(f"models/experimental/merc_i007_{key}/model.py")
    return paths | {
        "scripts/runtime/multidag_cl_merc_i007/recipe.py",
        "scripts/runtime/multidag_cl_merc_i007/binding.py",
        "scripts/analysis/models/multidag_cl/merc_i007_joint.py",
        "tests/models/multidag_cl/merc_i007/test_isolation.py",
        "tests/models/multidag_cl/merc_i007/test_recovery.py",
        "tests/models/multidag_cl/merc_i007/test_joint.py",
    }


def fix01_whitelist():
    paths = {
        "scripts/runtime/multidag_cl_merc_i007/binding.py",
        "scripts/runtime/multidag_cl_merc_i007_cn/runtime.py",
        "scripts/analysis/models/multidag_cl/merc_i007_joint.py",
        "tests/models/multidag_cl/merc_i007/test_isolation.py",
        "tests/models/multidag_cl/merc_i007/test_joint.py",
        "tests/models/multidag_cl/merc_i007_cn/test_i007_cn.py",
    }
    for key in ("v1r", "v1n", "v1ls", "pr", "an", "bn", "cn"):
        paths.add(f"configs/multidag_cl/merc_i007_{key}/seed100.yaml")
        paths.add(f"scripts/workflows/benchmarks/run_merc_i007_{key}.py")
    return paths


def bound_files(config, *, required):
    files = source_hashes(ROOT, (config, NATIVE_CONFIG, ROOT / MANIFEST, GUARD, FOLDS))
    if {path for path in files if "merc_i007" in path} != set(required) or set(required) - whitelist():
        raise ValueError("I007 source closure has missing or foreign arm files")
    return files


def blob_sha(raw):
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def _source_git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "--no-replace-objects", *args], cwd=ROOT)


def _confirm_commit(commit, tree, *, parent=None):
    headers = _source_git("cat-file", "commit", commit).split(b"\n\n", 1)[0].splitlines()
    expected_tree = [f"tree {tree}".encode("ascii")]
    if [line for line in headers if line.startswith(b"tree ")] != expected_tree:
        raise ValueError("I007 commit tree differs from the required identity")
    if parent is not None:
        expected_parent = [f"parent {parent}".encode("ascii")]
        if [line for line in headers if line.startswith(b"parent ")] != expected_parent:
            raise ValueError("I007 requires the exact sole parent")


def _require_delta(base, head, expected, *, status):
    fields = _source_git("diff-tree", "--raw", "--no-abbrev", "--no-renames", "--no-commit-id",
                         "-r", "-z", base, head).split(b"\0")[:-1]
    paths = [path.decode("utf-8") for path in fields[1::2]]
    if len(fields) != 2 * len(expected) or set(paths) != expected:
        raise ValueError("I007 commit differs from the exact changed-path whitelist")
    for header in fields[::2]:
        old_mode, new_mode, old_blob, new_blob, change = header[1:].split()
        if (change != status or new_mode not in (b"100644", b"100755") or old_blob == new_blob
                or old_mode != (new_mode if status == b"M" else b"000000")):
            raise ValueError("I007 commit has a foreign change type, empty modification or mode change")


def verify_revision(head, tree, *, formal, approved_head):
    """Verify the live Git identity before any I007 FIX01 qualification."""
    live = _source_git("rev-parse", "HEAD", "HEAD^{tree}").decode("ascii").splitlines()
    if live != [head, tree]:
        raise ValueError("I007 checked HEAD/tree differ from the actual worktree")
    if os.environ.get("MERC_A006_CPU_SNAPSHOT_SHA256") is not None:
        raise ValueError("Obsolete CPU source override")
    if _source_git("diff", "--cached", "--name-only", "-z", "HEAD", "--"):
        raise ValueError("I007 requires an empty staged diff")
    _confirm_commit(PARENT, PARENT_TREE)
    _confirm_commit(I007_HEAD, I007_TREE, parent=PARENT)
    _require_delta(PARENT, I007_HEAD, whitelist(), status=b"A")
    if formal:
        if (approved_head != head or head == I007_HEAD or len(head) != 40
                or any(character not in "0123456789abcdef" for character in head)):
            raise ValueError("I007 B02 requires the exact approved FIX01 HEAD")
        _confirm_commit(head, tree, parent=I007_HEAD)
        _require_delta(I007_HEAD, head, fix01_whitelist(), status=b"M")
        index_flags = _source_git("ls-files", "-v", "-z").split(b"\0")[:-1]
        if (any(not row.startswith(b"H ") for row in index_flags)
                or _source_git("diff", "--no-ext-diff", "--no-textconv", "--name-only", "-z", "HEAD", "--")):
            raise ValueError("Formal I007 FIX01 requires a clean tracked worktree and ordinary index entries")
    elif (head, tree) != (I007_HEAD, I007_TREE) or approved_head is not None:
        raise ValueError("Local I007 FIX01 must bind the exact original I007 commit and tree")
    return {"revision": FIX01_REVISION if formal else FIX01_LOCAL_REVISION,
            "revision_base_head": I007_HEAD, "revision_base_tree": I007_TREE}


def source_evidence(config, *, required, formal, approved_head):
    head, tree = _source_git("rev-parse", "HEAD", "HEAD^{tree}").decode("ascii").splitlines()
    revision = verify_revision(head, tree, formal=formal, approved_head=approved_head)
    files = bound_files(config, required=required)
    protected = sorted(set(files) | whitelist())
    entries = _source_git("ls-tree", "-rz", head, "--", *protected).split(b"\0")
    blobs = {}
    for entry in filter(None, entries):
        header, name = entry.split(b"\t", 1)
        mode, kind, blob = header.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError("Source entry is not a regular Git blob")
        blobs[name.decode()] = blob.decode()
    tracked = _source_git("ls-files", "-z", "--", *protected).decode("utf-8").split("\0")[:-1]
    if set(protected) != set(blobs) or set(protected) != set(tracked) or len(tracked) != len(protected):
        raise ValueError("I007 source and original inventory must be tracked in Git")
    converted = []
    local_changes = []
    file_blobs = {}
    editable = set() if formal else fix01_whitelist()
    for name in protected:
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"I007 protected source is not a regular file: {name}")
        raw = path.read_bytes()
        actual_blob = blob_sha(raw)
        if name in files:
            exact(digest(raw), files[name])
            file_blobs[name] = actual_blob
        if actual_blob == blobs[name]:
            continue
        if not formal and os.name == "nt" and blob_sha(raw.replace(b"\r\n", b"\n")) == blobs[name]:
            converted.append(name)
        elif name in editable:
            local_changes.append(name)
        else:
            raise ValueError(f"I007 protected source differs from HEAD: {name}")
    return {
        "head": head, "tree": tree, "parent_head": PARENT, "parent_tree": PARENT_TREE,
        **revision, "files_sha256": files, "files_git_blob": file_blobs,
        "local_modified_sources": local_changes, "uncommitted_sources": [], "windows_crlf_only": converted,
        "tracked_closure_required": formal, "frozen_f0": verify_frozen_source(),
        "historical_inventory": freeze(synthetic=not formal),
    }


def closure_guard(config, required, source, *, diagnostic=False):
    def check(stage):
        current = bound_files(config, required=required)
        expected = source["files_sha256"]
        changes = {name: [expected.get(name), current.get(name)]
                   for name in expected.keys() | current.keys() if expected.get(name) != current.get(name)}
        if diagnostic or changes:
            temp = Path(tempfile.gettempdir()).resolve()
            scratch = {}
            modules = {}
            for name, module in tuple(sys.modules.items()):
                path = getattr(module, "__file__", None)
                if path and path.endswith(".py") and Path(path).is_absolute():
                    file = Path(path).resolve()
                    if file.is_relative_to(ROOT):
                        modules[name] = file.relative_to(ROOT).as_posix()
                    if file.is_relative_to(temp) and file.is_file():
                        scratch[name] = [str(file), sha256_file(file)]
            print(json.dumps({"stage": stage, "source_sha256": json_identity(current), "delta": changes,
                              "modules": modules, "temporary_modules": scratch}, sort_keys=True),
                  file=sys.stderr, flush=True)
        if changes:
            raise ValueError(f"I007 source closure changed at {stage}: {sorted(changes)}")
    return check


def certify(args, check_live):
    if args.action not in ("preflight", "audit-prepare", "audit-bind", "run", "analyze"):
        raise ValueError("I007 requires the native R1 consume action")
    if args.historical_evidence != evidence.R1 or args.evidence_sha256 != R1_SHA:
        raise ValueError("I007 R1 identity differs")
    if not evidence.R1.is_file():
        raise FileNotFoundError("REMOTE_REQUIRED: registered A006 R1 archive is absent")
    generator = Path(evidence.__file__).resolve()
    generator_rel = generator.relative_to(ROOT).as_posix()
    parent_bytes = subprocess.check_output(["git", "show", f"{PARENT}:{generator_rel}"], cwd=ROOT)
    exact(digest(parent_bytes), R1_GENERATOR_SHA)
    exact(sha256_file(generator), R1_GENERATOR_SHA)
    parts = evidence.unpack(evidence.R1.read_bytes(), R1_SHA)
    receipt = decode(parts["receipt.json"])
    expected = {"head": PARENT, "tree": PARENT_TREE, "generator": generator_rel,
                "generator_sha256": R1_GENERATOR_SHA, "origin_missing": True}
    exact(json_identity({key: receipt[key] for key in expected}), json_identity(expected))
    check_live("r1_origin")
    return evidence.certify(args, {"head": PARENT, "tree": PARENT_TREE}, check_live)


def synthetic_data(epochs):
    if type(epochs) is not int or epochs not in (2, 30):
        raise ValueError("I007 synthetic epochs must be 2 or 30")
    data = {split: SyntheticDialogues(split) for split in ("train", "dev")}
    if epochs == 30:
        for split, population in (("train", 100), ("dev", 20)):
            stream = torch.Generator().manual_seed(100 if split == "train" else 101)
            items = []
            for i in range(population):
                length = 3 + i % 3
                did = f"synthetic_i007_{split}_{i:03d}"
                positions = torch.arange(length)
                items.append({
                    "split": split, "dialogue_id": did, "utterance_ids": tuple(f"{did}_{k}" for k in range(length)),
                    **{name: torch.randn(length, dim, generator=stream) for name, dim in DIMS.items()},
                    "speaker_ids_int": positions % 2, "labels": (positions + i) % 6,
                })
            data[split].items = items
    return data


def step_signature(row):
    return [row["rng_before_sha256"], row["rng_after_sha256"], row["dropout"]]


def validate_tape(result, tape):
    validate_hold(result)
    experiment = result["experiment"]
    width = experiment["model"]["dropout_width"]
    history, pairing = result["history"], result["batch_pairing"]
    train = tape["train"]
    if (not history or set(train) != {str(i) for i in range(1, len(history) + 1)}
            or pairing["dev"]["batch_sha256"] != [row["sha256"] for row in tape["dev"]["1"]]):
        raise ValueError("I007 Dev order or Train epoch population differs")
    step = 0
    previous_rng = json_identity(result["initialization"]["first_update_rng"])
    previous_weight = result["initialization"]["all_sha256"]
    for epoch, record in enumerate(history, 1):
        batches = train[str(epoch)]
        if (record["epoch"] != epoch or len(record["steps"]) != len(batches)
                or pairing["train"][str(epoch)]["batch_sha256"] != [b["sha256"] for b in batches]):
            raise ValueError("I007 Train order differs")
        for index, (row, batch) in enumerate(zip(record["steps"], batches), 1):
            step += 1
            calls = row["dropout"]
            shape = calls[0]["shape"] if len(calls) == 1 else []
            if (row["step"] != step or row["epoch"] != epoch or row["step_in_epoch"] != index
                    or row["valid_targets"] != batch["valid_targets"] or row["batch_sha256"] != batch["sha256"]
                    or len(shape) != 3 or shape[::2] != [len(batch["dialogue_ids"]), width]
                    or calls[0]["training"] is not True or shape[0] * shape[1] < row["valid_targets"]
                    or row["rng_before_sha256"] != previous_rng or row["parameter_before_sha256"] != previous_weight):
                raise ValueError("I007 tape, stochastic chain or displacement continuity differs")
            verify_step(experiment["arm"], row)
            previous_rng = row["rng_after_sha256"]
            previous_weight = row["parameter_after_sha256"]
        n = sum(r["valid_targets"] for r in record["steps"])
        if n != pairing["population"]["train"]["utterances"]:
            raise ValueError("I007 epoch exposure differs")
        if experiment.get("scope") == "formal":
            if n != 4830 or len(batches) != 7:
                raise ValueError("I007 formal epoch budget differs")
    if step != result["optimizer_steps"]:
        raise ValueError("I007 committed update count differs")
    return step


def optimizer_groups(groups, arm, steps):
    expected = deepcopy(groups)
    if steps:
        expected[0]["lr"] = recipe(arm, steps, 1)["lr"]
    return expected


def parameter_sha(named):
    return state_digest({name: value.detach().cpu() for name, value in named})


def gradient_evidence(named, group_for_name):
    groups = {}
    for name, value in named:
        if value.grad is None or not torch.isfinite(value.grad).all():
            raise ValueError(f"I007 missing or nonfinite gradient: {name}")
        group = group_for_name(name)
        groups.setdefault(group, []).append(value.grad.detach().norm())
    return {group: float(torch.linalg.vector_norm(torch.stack(values))) for group, values in groups.items()}


def displacement(before, named):
    norm_squared, change_squared = [], []
    for name, tensor in named:
        old = before[name].flatten()
        new = tensor.detach().flatten()
        for old_chunk, new_chunk in zip(old.split(65536), new.split(65536)):
            old64, new64 = old_chunk.double(), new_chunk.double()
            norm_squared.append(float(old64.square().sum()))
            change_squared.append(float((new64 - old64).square().sum()))
    return fsum(norm_squared) ** .5, fsum(change_squared) ** .5


def validate_batch(batch, split, expected_fields):
    if split not in ("train", "dev") or set(batch) != expected_fields or batch["split"] != split:
        raise ValueError("I007 requires the canonical Train/Dev input keys and split")
    mask = batch["attention_mask"].bool()
    speakers, labels = batch["speaker_ids_int"], batch["labels"]
    if (speakers.dtype != torch.int64 or labels.dtype != torch.int64
            or speakers.shape != mask.shape or labels.shape != mask.shape
            or torch.any(speakers[~mask] != -1) or torch.any(speakers[mask] < 0)
            or torch.any(labels[~mask] != -100) or torch.any((labels[mask] < 0) | (labels[mask] > 5))):
        raise ValueError("I007 label or speaker schema/padding differs")
    ids, dialogues = batch["utterance_ids"], batch["dialogue_ids"]
    if (len(ids) != mask.shape[0] or len(dialogues) != mask.shape[0] or len(set(dialogues)) != len(dialogues)
            or any(len(row) != int(mask[i].sum()) for i, row in enumerate(ids))):
        raise ValueError("I007 dialogue identities do not align with the mask")
    flat = [uid for row in ids for uid in row]
    if len(set(flat)) != len(flat) or any(type(uid) is not str or not uid for uid in (*flat, *dialogues)):
        raise ValueError("I007 missing or repeated utterance identity")


def endpoint_rows(batch, output, views, auxiliary):
    mask = output.mask
    n = int(mask.sum())
    fields = {**views, "availability": output.availability, "u": auxiliary["T"], "v": auxiliary["AV"]}
    if any(value.shape[:2] != mask.shape for value in fields.values()):
        raise ValueError("I007 endpoint mechanism shapes differ from the mask")
    values = {key: value[mask].detach().cpu() for key, value in fields.items()}
    if any(not torch.isfinite(value).all() for value in values.values()):
        raise ValueError("I007 nonfinite endpoint mechanism")
    values = {key: item.tolist() for key, item in values.items()}
    rows = []
    for i, dialogue in enumerate(batch["dialogue_ids"]):
        slots = {}
        for position, uid in enumerate(batch["utterance_ids"][i]):
            speaker = int(batch["speaker_ids_int"][i, position])
            row = {key: array[len(rows)] for key, array in values.items()}
            rows.append({"dialogue_id": dialogue, "utterance_id": uid, "position": position, "speaker": speaker,
                         "slot": slots.setdefault(speaker, len(slots)), "true_label": int(batch["labels"][i, position]),
                         "mechanism": {**row, "valid": True, "main_denominator": n}})
    if len(rows) != n:
        raise ValueError("I007 endpoint rows do not cover true targets")
    return rows


def calibration(predictions):
    dialogues = {}
    for row in predictions:
        key = row["dialogue_id"]
        if key not in dialogues:
            dialogues[key] = {"n": 0, "confusion_matrix": [[0] * 6 for _ in range(6)], "nll_sum": 0.,
                              "brier_sum": 0., "bins": [[0, 0, 0.] for _ in range(10)]}
    logits = torch.tensor([row["logits"] for row in predictions], dtype=torch.float64)
    targets = torch.tensor([row["true_label"] for row in predictions], dtype=torch.int64)
    probabilities = logits.softmax(dim=-1)
    nll = logits.logsumexp(dim=-1) - logits.gather(1, targets[:, None]).squeeze(1)
    brier = (probabilities - torch.nn.functional.one_hot(targets, num_classes=6)).square().sum(dim=-1)
    confidence, predicted = probabilities.max(dim=-1)
    for row, loss, score, conf, guess in zip(predictions, nll.tolist(), brier.tolist(),
                                            confidence.tolist(), predicted.tolist()):
        target = row["true_label"]
        if guess != row["predicted_label"]:
            raise ValueError("I007 Hard CE scores changed an argmax")
        summary = dialogues[row["dialogue_id"]]
        summary["n"] += 1
        summary["confusion_matrix"][target][guess] += 1
        summary["nll_sum"] += loss
        summary["brier_sum"] += score
        bucket = summary["bins"][min(9, int(10 * conf))]
        bucket[0] += 1
        bucket[1] += int(target == guess)
        bucket[2] += conf
    bins = [[sum(d["bins"][i][j] for d in dialogues.values()) for j in range(3)] for i in range(10)]
    n = len(predictions)
    return {"dialogues": dialogues, "nll": fsum(d["nll_sum"] for d in dialogues.values()) / n,
            "brier": fsum(d["brier_sum"] for d in dialogues.values()) / n,
            "ece": fsum(abs(hits - conf) for _, hits, conf in bins) / n, "bins": bins,
            "high_confidence_wrong": bins[-1][0] - bins[-1][1]}


def validate_snapshot(checkpoint, *, identity, initialization, groups, gradients, tape, rng_chain,
                      steps_per_epoch, git_head, model_state, cuda):
    validate_hold(checkpoint)
    for key, value in identity.items():
        if json_identity(checkpoint.get(key)) != json_identity(value):
            raise ValueError(f"I007 checkpoint identity differs: {key}")
    epoch, step = checkpoint["epoch"], checkpoint["optimizer_steps"]
    if (checkpoint["git_head"] != git_head or checkpoint["epoch_complete"] is not True
            or type(epoch) is not int or not 1 <= epoch <= 30 or type(step) is not int
            or step != epoch * steps_per_epoch or checkpoint["global_step"] != step
            or checkpoint["initialization"] != initialization or set(checkpoint["batch_pairing"]["train"])
            != {str(i) for i in range(1, epoch + 1)} or len(checkpoint["history"]) != epoch):
        raise ValueError("I007 checkpoint progress, identity or population differs")
    arm = identity["experiment"]["arm"]
    prefix = {**tape, "train": {str(i): tape["train"][str(i)] for i in range(1, epoch + 1)}}
    validate_tape(checkpoint, prefix)
    selector = ValidationCheckpointSelector()
    for row in checkpoint["history"]:
        dev = row["dev"]
        selector.update(epoch=row["epoch"], val_weighted_f1=dev["weighted_f1"], val_loss=dev["loss"],
                        global_step=row["epoch"] * steps_per_epoch)
        if (dev["valid_target_count"] != checkpoint["batch_pairing"]["population"]["dev"]["utterances"]
                or row["fit"]["valid_target_count"] != checkpoint["batch_pairing"]["population"]["train"]["utterances"]):
            raise ValueError("I007 checkpoint has wrong Fit or Dev population")
    if (checkpoint["selector"] != selector.state_dict()
            or checkpoint["best_dev_weighted_f1"] != selector.best.val_weighted_f1
            or checkpoint["best_dev_loss"] != selector.best.val_loss):
        raise ValueError("I007 checkpoint selector differs from the committed trajectory")
    step_rows = [r for row in checkpoint["history"] for r in row["steps"]]
    if any(set(row["gradient_groups"]) != gradients for row in step_rows) or (
            rng_chain is not None and [step_signature(row) for row in step_rows] != rng_chain[:step]):
        raise ValueError("I007 checkpoint gradient groups or expected RNG chain differs")
    final = step_rows[-1]
    expected_schedule = {"version": "I007.1", **recipe(arm, step, final["valid_targets"])}
    if checkpoint["schedule"] != expected_schedule:
        raise ValueError("I007 checkpoint schedule differs")
    state = checkpoint["model_state_dict"]
    names = [p["name"] for p in initialization["parameters"]]
    if set(state) != set(model_state) or state["_extra_state"] != model_state["_extra_state"]:
        raise ValueError("I007 model checkpoint key set or identity differs")
    for key in state.keys() - {"_extra_state"}:
        expected = model_state[key]
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.shape != expected.shape or value.dtype != expected.dtype
                or value.device.type != "cpu" or not torch.isfinite(value).all()):
            raise ValueError(f"I007 checkpoint contains altered tensor {key}")
    if arm == "A-N" and state["recipe_step"].item() != step:
        raise ValueError("I007 A-N step buffer differs from its own checkpoint step")
    verify_adam([(name, state[name]) for name in names], checkpoint["optimizer_state_dict"],
                expected_groups=optimizer_groups(groups, arm, step), steps=step, device=torch.device("cpu"))
    if (parameter_sha([(name, state[name]) for name in names]) != final["parameter_after_sha256"]
            or rng_digest(checkpoint["rng_state"], cuda=cuda) != final["rng_after_sha256"]
            or snapshot_digest(checkpoint, cuda=cuda) != checkpoint["snapshot_sha256"]):
        raise ValueError("I007 checkpoint or RNG digest differs")
    if "best_checkpoint" in checkpoint:
        verify_embedded_best(checkpoint, checkpoint["best_checkpoint"])


def probe_rng_signature(device, shape, p):
    devices = [] if device.type == "cpu" else [device]
    first = training_rng_identity(device)
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.nn.functional.dropout(torch.ones(shape, dtype=torch.float32, device=device), p, training=True)
        after = training_rng_identity(device)
    if training_rng_identity(device) != first:
        raise ValueError("I007 standalone Dropout probe replay changed a generator")
    return [json_identity(first), json_identity(after), [{"shape": shape, "training": True}]]


def c_same_slot_coverage(tape, dataset):
    """Count dialogues with a GRU predecessor in each certified C-N batch."""
    supported = {}
    for index in range(len(dataset)):
        row = dataset[index]
        speakers = row["speaker_ids_int"]
        supported[row["dialogue_id"]] = speakers.numel() > speakers.unique().numel()
    coverage = [sum(supported[key] for key in row["dialogue_ids"])
                for epoch in range(1, len(tape["train"]) + 1) for row in tape["train"][str(epoch)]]
    if not coverage or any(count < 1 for count in coverage):
        raise ValueError("I007 C-N has a Train batch without a same-slot GRU successor")
    return coverage


def verify_probe(probe, *, arm, width, first_rng, gradient_keys, formal):
    n = probe["targets"]
    if type(n) is not int or n <= 0:
        raise ValueError("I007 probe has invalid target count")
    schedule = recipe(arm, 1, n)
    weights = coefficients(schedule)
    keys = {*weights, "hard_ce"}
    active_losses = set(probe).intersection({
        "hard_ce", "text_ce", "extra_ce", "center_sq", "local_ce", "margin6", "smooth_ce",
    })
    if (probe["denominators"] != dict.fromkeys(keys, n)
            or any(type(value) is not int for value in probe["denominators"].values())
            or any(probe[key] != value for key, value in schedule.items()) or probe["coefficients"] != weights
            or active_losses != keys
            or {k.removeprefix("weighted_") for k in probe if k.startswith("weighted_")} != set(weights)
            or any(type(probe[k]) not in (int, float) or not isfinite(probe[k]) or probe[k] < 0 for k in keys)
            or probe["signature"] != probe["replay_signature"] or probe["signature"][0] != first_rng
            or probe["signature"][2] != [{"shape": [*probe["shape"], width], "training": True}]
            or probe["optimizer_updates"] != 0 or type(probe["optimizer_updates"]) is not int):
        raise ValueError("I007 probe loss, Dropout, parameters or target count differs")
    if schedule["recipe"] == "N":
        names = ("overflow_rows", "overflow_coordinates", "overflow_true")
        counts = tuple(probe[key] for key in names)
        lines, cells, true = counts
        if any(type(value) is not int for value in counts) or not (0 <= true <= lines <= n and lines <= cells <= 5 * lines):
            raise ValueError("I007 probe overflow counts differ")
    else:
        counts = None
    if any(probe[key] != value for key, value in overflow_fields(n, counts).items()):
        raise ValueError("I007 probe overflow ratios differ")
    for key, weight in weights.items():
        close(probe[f"weighted_{key}"], weight * probe[key])
    total = fsum(weight * probe[key] for key, weight in weights.items())
    close(probe["raw_objective"], total)
    close(probe["backward_objective"], total * schedule["backward_scale"])
    if probe["objective"] != probe["backward_objective"]:
        raise ValueError("I007 probe backward scalar differs")
    norm = probe["gradient_norm"]
    groups = probe["gradient_groups"]
    if (set(groups) != set(gradient_keys) or not groups or probe["gradient_none"] != []
            or any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in groups.values())
            or probe["clipped"] is not (norm > 5)):
        raise ValueError("I007 probe gradient groups differ")
    close(norm, fsum(value ** 2 for value in groups.values()) ** .5, rel_tol=2e-5)
    close(probe["raw_gradient_norm"], norm / schedule["backward_scale"], rel_tol=2e-5)
    close(probe["post_clip_norm"], norm * min(1., 5 / (norm + 1e-6)), rel_tol=2e-5)
    wall, gpu = probe["wall_seconds"], probe["gpu_memory"]
    if type(wall) not in (int, float) or not isfinite(wall) or wall < 0:
        raise ValueError("I007 probe time evidence differs")
    if not formal:
        if gpu is not None:
            raise ValueError("I007 CPU probe reports GPU memory")
    else:
        fields = {"allocated_before", "allocated_after", "allocated_peak", "reserved_before", "reserved_after",
                  "reserved_peak", "free_before", "free_after", "total"}
        if (not isinstance(gpu, dict) or set(gpu) != fields or any(type(value) is not int or value < 0
                                                                for value in gpu.values())
                or max(gpu["free_before"], gpu["free_after"]) > gpu["total"]
                or any(gpu[key + "_peak"] < max(gpu[key + "_before"], gpu[key + "_after"])
                       for key in ("allocated", "reserved"))):
            raise ValueError("I007 formal probe memory evidence differs")


def verify_receipt(receipt, *, identity, experiment, parameters):
    verify_context(receipt, identity)
    source = receipt["source"]
    tape = receipt["tape"]
    arm = identity["arm"]
    synthetic = identity["scope"] == "synthetic"
    width = experiment["model"]["dropout_width"]
    probes = receipt["probes"]
    expected_counts = sum(len(batch) for batch in tape["train"].values())
    chain = receipt["rng_chain"]
    if (identity["cohort_id"] != FIX01_COHORT
            or source["revision"] != (FIX01_LOCAL_REVISION if synthetic else FIX01_REVISION)
            or source["revision_base_head"] != I007_HEAD or source["revision_base_tree"] != I007_TREE
            or (source["head"] == I007_HEAD) is not synthetic
            or source["head"] != identity["head"] or source["tree"] != identity["tree"]
            or source["parent_head"] != PARENT or source["parent_tree"] != PARENT_TREE
            or json_identity(source) != experiment["source_sha256"] or receipt["configuration"] != experiment
            or receipt["status"] != "PASS" or type(receipt["optimizer_updates"]) is not int
            or receipt["optimizer_updates"] != 0 or receipt["training_authorized"] is not False
            or receipt["synthetic_only"] is not synthetic or receipt["parameters"] != list(parameters)
            or receipt["parameter_sha256_after"] != receipt["initialization"]["all_sha256"]
            or receipt["tape_sha256"] != json_identity(tape) or len(chain) != expected_counts
            or receipt["rng_chain_sha256"] != json_identity(chain)
            or set(probes) != {"first", "largest_padded"}
            or probes["first"]["signature"] != receipt["first_shape_signature"]
            or len(tape["train"]) != experiment["endpoint_epoch"] or not tape["dev"]["1"]):
        raise ValueError("I007 receipt identity, tape, initialization or optimizer counters differ")
    first_rng = json_identity(receipt["initialization"]["first_update_rng"])
    previous = first_rng
    for signature, batch in zip(chain, (b for i in range(1, len(tape["train"]) + 1)
                                        for b in tape["train"][str(i)])):
        before, after, calls = signature
        shape = calls[0]["shape"]
        if (before != previous or len(calls) != 1 or calls[0]["training"] is not True or len(shape) != 3
                or shape[::2] != [len(batch["dialogue_ids"]), width]
                or shape[0] * shape[1] < batch["valid_targets"]):
            raise ValueError("I007 receipt RNG signature is inconsistent with tape")
        previous = after
    if probes["first"]["signature"] != chain[0]:
        raise ValueError("I007 first probe RNG differs from the bound chain")
    for probe in probes.values():
        verify_probe(probe, arm=arm, width=width, first_rng=first_rng,
                     gradient_keys=receipt["initialization"]["gradient_keys"], formal=not synthetic)
    coverage = receipt["c_same_slot_train_batches"]
    if arm == "C-N":
        if (not isinstance(coverage, list) or len(coverage) != expected_counts
                or any(type(value) is not int or not 1 <= value <= 16 for value in coverage)):
            raise ValueError("I007 C-N lacks a GRU successor for part of the Train tape")
    elif coverage is not None:
        raise ValueError("I007 non-C probe has C-N GRU coverage")
    if not synthetic:
        if (not source["historical_inventory"]["raw_pass"] or not source["tracked_closure_required"]
                or source["local_modified_sources"] or source["uncommitted_sources"] or source["windows_crlf_only"]):
            raise ValueError("I007 formal source qualification is incomplete")
        exact(receipt["tape_sha256"], TAPE_SHA)
        exact(json_identity(tape["train"]), TRAIN_TAPE_SHA)
        if arm.startswith("V1-") or arm == "P-R":
            exact(receipt["rng_chain_sha256"], V1_RNG_SHA)
        if (probes["first"]["shape"], probes["first"]["targets"],
                probes["largest_padded"]["shape"], probes["largest_padded"]["targets"]) != (
                    [16, 78], 682, [16, 110], 801):
            raise ValueError("I007 formal Probe shapes and exposure differ")


def verify_state(state, *, identity, directory, run_dir, analysis, archive, experiment, parameters):
    verify_context(state, identity)
    stages = ("PREFLIGHT_PASS", "RUNNING", "RESUMING", "INTERRUPTED", "TRAINING_COMPLETE",
              "ANALYZED", "COLLECTED", "VERIFIED")
    level = stages.index(state["status"])
    raw = (directory / "preflight.json").read_bytes()
    exact(digest(raw), state["preflight_sha256"])
    receipt = decode(raw)
    verify_receipt(receipt, identity=identity, experiment=experiment, parameters=parameters)
    exact(sha256_file(directory / "baseline.json"), receipt["baseline_sha256"])
    if (not level and any(k in state for k in ("approval_sha256", "optimizer_updates"))
            or level < 5 and any(k in state for k in ("analysis_sha256", "artifact_sha256", "scientific"))
            or level < 6 and "archive_sha256" in state):
        raise ValueError("I007 state qualifies an uncommitted transition")
    if level:
        raw = (directory / "approval.json").read_bytes()
        exact(digest(raw), state["approval_sha256"])
        approved = validate_approval(raw, receipt, state["preflight_sha256"])
        if level >= 4:
            if type(state["optimizer_updates"]) is not int or state["optimizer_updates"] != approved["max_updates"]:
                raise ValueError("I007 state optimizer progress differs")
            for name in RUN_RECORDS:
                exact(sha256_file(run_dir / name), state["run_sha256"][name])
            for name in CHECKPOINTS:
                exact(sha256_file(run_dir / "checkpoints" / name), state["checkpoints"][name])
    if level >= 5:
        exact(sha256_file(analysis / "analysis.json"), state["analysis_sha256"])
        for name in (*TABLES, *CHARTS):
            exact(sha256_file(analysis / name), state["artifact_sha256"][name])
        if decode((analysis / "analysis.json").read_bytes())["gate"]["decision"] != state["scientific"]:
            raise ValueError("I007 state and report decisions differ")
    if level >= 6:
        exact(sha256_file(archive), state["archive_sha256"])
    if level == 7:
        if state["archive_verification"] != "PASS" or state["plot_ready"] is not True:
            raise ValueError("I007 verification state differs")
    elif "archive_verification" in state or "plot_ready" in state:
        raise ValueError("I007 archive verification is premature")
    return state


def verify_package(path, sha, *, identity, experiment, parameters, partial, artifacts, external, run_dir):
    exact(sha256_file(path), sha)
    common = {"TASK_STATE.json", "checkpoint_inventory.json", "SHA256SUMS", "preflight.json", "baseline.json"}
    possible = common | set(RECORDS) | {"run/" + name for name in RUN_RECORDS}
    complete = {"analysis.json", *TABLES, *CHARTS}
    with ZipFile(path) as package:
        entries = package.infolist()
        names = [i.filename for i in entries]
        if (len(set(names)) != len(names) or not common <= set(names) <= (possible if partial else possible | complete)
                or sum(i.file_size for i in entries) > 768 << 20
                or any(i.is_dir() or i.flag_bits & 1 or (i.external_attr >> 28) not in (0, 8)
                       or i.filename != PurePosixPath(i.filename).as_posix() for i in entries)):
            raise ValueError("I007 archive inventory, type or resource limit differs")
        files = {name: package.read(name) for name in names if name != "SHA256SUMS"}
        manifest = "".join(f"{digest(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
        if package.read("SHA256SUMS") != manifest:
            raise ValueError("I007 archive member SHA differs")
    state = decode(files["TASK_STATE.json"])
    receipt = decode(files["preflight.json"])
    verify_context(state, identity)
    verify_receipt(receipt, identity=identity, experiment=experiment, parameters=parameters)
    exact(digest(files["preflight.json"]), state["preflight_sha256"])
    exact(digest(files["baseline.json"]), receipt["baseline_sha256"])
    exact(state["preflight_sha256"], external["preflight_sha256"])
    if "approval_sha256" in state:
        exact(digest(files["approval.json"]), state["approval_sha256"])
        validate_approval(files["approval.json"], receipt, state["preflight_sha256"])
    if partial:
        checkpoints = {name: sha256_file(run_dir / "checkpoints" / name)
                       for name in CHECKPOINTS if (run_dir / "checkpoints" / name).is_file()}
        if (state["status"] not in ("PREFLIGHT_PASS", "RUNNING", "RESUMING", "INTERRUPTED", "TRAINING_COMPLETE")
                or json_identity(state) != json_identity(external)
                or decode(files["checkpoint_inventory.json"]) != checkpoints
                or ("approval.json" in files) != ("approval_sha256" in state)):
            raise ValueError("I007 partial archive is not bound to the original incomplete state")
        for name in RUN_RECORDS:
            disk = run_dir / name
            if (("run/" + name in files) != disk.is_file()
                    or disk.is_file() and digest(files["run/" + name]) != sha256_file(disk)):
                raise ValueError("I007 partial run bytes differ from the original")
    else:
        if not (possible - {"failure.json"} | complete) <= set(names) or state["status"] != "ANALYZED":
            raise ValueError("I007 complete archive requires sealed analysis")
        committed = {key: value for key, value in external.items()
                     if key not in ("archive_sha256", "archive_verification", "plot_ready")}
        exact(json_identity(state), json_identity(dict(committed, status="ANALYZED")))
        run = decode(files["run/run_identity.json"])
        result = decode(files["run/result.json"])
        validate_hold(result)
        inventory = decode(files["checkpoint_inventory.json"])
        if (set(inventory) != set(CHECKPOINTS) or inventory != result["checkpoints"] or inventory != state["checkpoints"]
                or run["runtime"]["experiment"] != experiment or result["experiment"] != experiment
                or result["initialization"] != receipt["initialization"] or run["initialization"] != receipt["initialization"]
                or run["git_head"] != identity["head"] or state["optimizer_updates"] != result["optimizer_steps"]
                or decode(files["run/last_possible_update.json"]) != {
                    "recipe": json_identity(experiment), "step": result["optimizer_steps"]}):
            raise ValueError("I007 archive run identity or ledger differs")
        validate_tape(result, receipt["tape"])
        steps = [row for epoch in result["history"] for row in epoch["steps"]]
        if [step_signature(row) for row in steps] != receipt["rng_chain"]:
            raise ValueError("I007 archive stochastic chain differs")
        hashes = {"Best": inventory["best_model.pt"], "E30": inventory["last_model.pt"]}
        report, tables = artifacts(dict(result, disk_bytes=state["disk_bytes"], run_seconds=state["run_seconds"]),
                                   decode(files["baseline.json"]), synthetic=identity["scope"] == "synthetic",
                                   checkpoint_sha256s=hashes)
        if (json_identity(decode(files["analysis.json"])) != json_identity(report)
                or set(tables) != set(TABLES) or any(files[key] != raw for key, raw in tables.items())
                or not files["curves.png"].startswith(b"\x89PNG\r\n\x1a\n")
                or b"<svg" not in files["curves.svg"][:1024]):
            raise ValueError("I007 archive table reconstruction or chart formats differ")
        exact(digest(files["analysis.json"]), state["analysis_sha256"])
        for name in RUN_RECORDS:
            exact(digest(files["run/" + name]), state["run_sha256"][name])
        for name in (*TABLES, *CHARTS):
            exact(digest(files[name]), state["artifact_sha256"][name])
    exact(sha256_file(path), sha)
