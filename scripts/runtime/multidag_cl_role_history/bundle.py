"""Publish and independently check the single-seed development evidence."""

from hashlib import sha256 as digest
from io import BytesIO
import json
from math import isclose
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.analysis.models.multidag_cl.role_history import summarize


ARMS = ["speaker", "transition", "balanced", "parity"]
COUNTERS = ("test_loader_built", "test_labels_inspected", "test_forward_count",
            "test_evaluation_count", "test_checkpoint_selection_count")
FILES = {"receipt.json", "runs.json", "ledgers.json", "dev_predictions.json", "analysis.json", "manifest.json"}
LIMIT = 64 * 1024 * 1024
RATES = ("accuracy", "weighted_f1", "macro_f1", "uar")
SEED = 2026


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _identity(obj):
    # Identical to the training runtime's json_identity, including whitespace.
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _hold(data):
    _check(data["test_policy"] == "HOLD" and all(type(data[k]) is int and data[k] == 0 for k in COUNTERS),
           "test policy or access counters changed")


def _check_run(arm, receipt, run, journal, analysis, rows):
    _hold(run)
    exp = run["experiment"]
    n, steps = receipt["epochs"], receipt["steps_per_epoch"]
    history = run["history"]
    _check(run["synthetic_only"] is receipt["synthetic"] and exp["routing"] == journal["trajectory"] == arm
           and exp["binding"] == receipt["binding_sha256"] == journal["recipe_sha256"]
           and exp["seed"] == journal["seed"] == SEED, "trajectory identity mismatch")
    _check(len(history) == run["endpoint_epoch"] == n and len(journal["commits"]) == n
           and run["optimizer_steps"] == n * steps == len(journal["rows"])
           and journal["phase"] == "EPOCH_COMMITTED" and journal["intent"] is None,
           "incomplete training or pending update")
    _check(journal["rows"] == [step for epoch in history for step in epoch["steps"]]
           and [s["step"] for s in journal["rows"]] == list(range(1, n * steps + 1))
           and journal["commits"][-1]["last_sha256"] == run["checkpoints"]["last_model.pt"],
           "checkpoint or optimizer ledger differs from history")
    if "batches" in receipt:
        _check(len(receipt["batches"]) == len(receipt["signatures"]) == n * steps, "incomplete sampler")
        for step, batch, signature in zip(journal["rows"], receipt["batches"], receipt["signatures"]):
            _check(step["batch_sha256"] == batch["batch_sha256"] and step["valid_targets"] == batch["targets"]
                   and [step["rng_before_sha256"], step["rng_after_sha256"], step["dropout"]] == signature,
                   "training order or random stream differs from preflight")
            if arm == "transition":
                _check(step["transition"]["support"] == batch["changes"], "change support differs")
    for i, (epoch, commit) in enumerate(zip(history, journal["commits"]), 1):
        _check(epoch["epoch"] == commit["epoch"] == i and len(epoch["steps"]) == steps
               and commit["step"] == steps * i and re.fullmatch("[0-9a-f]{64}", commit["last_sha256"]),
               "invalid epoch boundary")
        targets = sum(s["valid_targets"] for s in epoch["steps"])
        _check(all(s["valid_targets"] > 0 for s in epoch["steps"])
               and targets == epoch["fit"]["valid_target_count"]
               and (receipt["synthetic"] or targets == 4830)
               and epoch["dev"]["valid_target_count"] == analysis["utterances"],
               "epoch population mismatch")
        for metric in (epoch["fit"], epoch["dev"]):
            _check(metric["loss"] >= 0 and all(0 <= metric[k] <= 1 for k in RATES), "invalid curve metric")
    selected = max(history, key=lambda r: (r["dev"]["weighted_f1"], -r["dev"]["loss"], -r["epoch"]))
    _check(run["best_epoch"] == selected["epoch"], "wrong validation checkpoint selected")
    for endpoint, epoch in (("Best", selected), ("E30", history[-1])):
        report = run[endpoint]
        metric = epoch["dev"]
        score = analysis["endpoints"][endpoint]["arms"][arm]["by_seed"][str(SEED)]
        _check(score["epoch"] == epoch["epoch"] and metric == report["metrics"]
               and score["confusion_matrix"] == report["confusion_matrix"]
               and all(isclose(score[k], metric[k], abs_tol=1e-12) for k in RATES)
               and isclose(score["nll"], metric["loss"], abs_tol=2e-6, rel_tol=2e-6),
               "recomputed metrics or endpoint mismatch")
        indexed = {r["utterance_id"]: r for r in rows if r["arm"] == arm and r["endpoint"] == endpoint}
        predictions = report["predictions"]
        _check(len(predictions) == len(indexed) == len({p["utterance_id"] for p in predictions})
               and all(all(p[k] == indexed[p["utterance_id"]][k] for k in (
                   "dialogue_id", "speaker", "position", "true_label", "predicted_label", "logits", "probabilities"))
                       for p in predictions), "predictions differ from the reloaded model report")


def _compute(receipt, runs, ledgers, rows):
    return paired_analysis(receipt, runs, ledgers, rows, arms=ARMS)


def paired_analysis(receipt, runs, ledgers, rows, *, arms, archived=()):
    """Compare a registered candidate against the certified original speaker model."""
    _hold(receipt["hold"])
    synthetic = receipt["synthetic"]
    n, steps = receipt["epochs"], receipt["steps_per_epoch"]
    _check(type(synthetic) is bool and type(n) is int and type(steps) is int
           and n > 0 and steps > 0 and (synthetic or (n, steps) == (30, 7))
           and receipt["seed"] == SEED and receipt["arms"] == arms
           and re.fullmatch("[0-9a-f]{64}", receipt["binding_sha256"])
           and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", receipt["head"]), "invalid experiment receipt")
    trained = arms if synthetic else [arm for arm in arms[1:] if arm not in archived]
    _check(trained and not (archived and synthetic), "invalid reference plan")
    _check(set(runs) == set(ledgers) == set(trained), "missing or unexpected trained trajectory")
    if not synthetic or "checks" in receipt:
        binding = {k: v for k, v in receipt.items() if k not in ("binding_sha256", "checks")}
        historical = [] if synthetic else [row for row in rows if row["arm"] == "speaker"]
        _check(receipt["binding_sha256"] == _identity(binding)
               and receipt["reference_sha256"] == _identity(historical)
               and receipt["new"] == trained and receipt["initialization"] == runs[trained[0]]["initialization"],
               "preflight binding or historical reference mismatch")
    analysis = summarize(rows, arms, [SEED], formal=not synthetic)
    reference = runs[trained[0]]
    for a in trained:
        _check(runs[a]["initialization"] == reference["initialization"]
               and runs[a]["batch_pairing"] == reference["batch_pairing"], "unpaired training")
        _check_run(a, receipt, runs[a], ledgers[a], analysis, rows)
    best = analysis["endpoints"]["Best"]["arms"]
    raw, candidate = (best[a]["by_seed"][str(SEED)] for a in arms[:2])
    _check(synthetic or (raw["epoch"] == 8 and raw["correct"] == 697 and
                         isclose(raw["weighted_f1"], 0.7069825506567467, rel_tol=0, abs_tol=1e-12)),
           "historical speaker reference mismatch")
    advance = candidate["correct"] >= 703 and candidate["weighted_f1"] >= 0.7119825506567467
    analysis["summary"] = {
        "updates": n * steps * len(trained), "test_policy": "HOLD",
        "speaker_correct": raw["correct"], f"{arms[1]}_correct": candidate["correct"],
        f"{arms[1]}_weighted_f1": candidate["weighted_f1"],
        "decision": "SYNTHETIC_ONLY" if synthetic else "ADVANCE_TO_CONFIRMATION" if advance else "STOP",
    }
    return analysis


def _manifest(files):
    return {name: digest(data).hexdigest() for name, data in files.items()}


def _same(a, b):
    # Keep byte-level archive integrity while allowing libm rounding on a second OS.
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return isclose(a, b, rel_tol=0, abs_tol=1e-12)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def verify(path: Path, sha256: str):
    return verify_archive(path, sha256, compute=_compute)


def verify_archive(path, sha256, *, compute):
    """Read only a bounded in-memory ZIP. No member is ever extracted to disk."""
    path = Path(path).absolute()
    _check(path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT, "invalid archive path or size")
    data = path.read_bytes()
    _check(digest(data).hexdigest() == sha256, "archive SHA256 mismatch")
    with ZipFile(BytesIO(data)) as archive:
        members = archive.infolist()
        _check(len(members) == len(FILES) and {z.orig_filename for z in members} == FILES
               and all(z.compress_type == ZIP_DEFLATED and not z.flag_bits & 1 for z in members)
               and sum(z.file_size for z in members) <= LIMIT, "unsafe or unexpected archive contents")
        files = {z.filename: archive.read(z) for z in members}
    _check(files.pop("manifest.json") == _json(_manifest(files)), "member digest mismatch")
    payload = {}
    for name, raw in files.items():
        payload[name] = json.loads(raw)
        _check(_json(payload[name]) == raw, "invalid or duplicate JSON fields")
    analysis = compute(payload["receipt.json"], payload["runs.json"], payload["ledgers.json"],
                        payload["dev_predictions.json"])
    _check(_same(analysis, payload["analysis.json"]), "analysis did not reproduce")
    return dict(analysis["summary"], archive=str(path), sha256=sha256)


def collect(directory: Path, *, receipt: dict, runs: dict, ledgers: dict, rows: list):
    return publish_archive(directory, "role_history_2026.zip", receipt=receipt, runs=runs, ledgers=ledgers,
                           rows=rows, compute=_compute, verifier=verify)


def publish_archive(directory, filename, *, receipt, runs, ledgers, rows, compute, verifier):
    """Publish by atomic no-replace link, including on concurrent collection attempts."""
    directory = Path(directory).absolute()
    _check(directory.is_dir() and directory.resolve() == directory, "invalid archive directory")
    _check(Path(filename).name == filename and filename.endswith(".zip"), "invalid archive name")
    path = directory / filename
    objects = {"receipt.json": receipt, "runs.json": runs, "ledgers.json": ledgers,
               "dev_predictions.json": rows, "analysis.json": compute(receipt, runs, ledgers, rows)}
    files = {name: _json(obj) for name, obj in objects.items()}
    files["manifest.json"] = _json(_manifest(files))
    _check(sum(map(len, files.values())) <= LIMIT, "evidence exceeds size limit")
    stream = BytesIO()
    with ZipFile(stream, mode="w") as archive:
        for name in sorted(files):
            entry = ZipInfo(name)
            entry.create_system = 3
            archive.writestr(entry, files[name], compress_type=ZIP_DEFLATED)
    data = stream.getvalue()
    expected = digest(data).hexdigest()
    if not os.path.lexists(path):
        tmp = tempfile.NamedTemporaryFile(dir=directory, delete=False)
        temporary = Path(tmp.name)
        try:
            with tmp as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            verifier(temporary, expected)
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            temporary.unlink()
    return verifier(path, expected)
