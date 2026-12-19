"""Build and independently verify the R3 Train/Dev evidence package."""

import io
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import re
import stat
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from scripts.analysis.models.multidag_cl import r3_screen_plots
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import compare_population, vector
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    DESIGN_SHA, EPOCHS, STEPS, TASK, durable_json, inside, recipe, require, validate_chain,
)
from scripts.runtime.multidag_cl_r3_screen.runtime import ALPHA, ARMS, SEED, select, validate_step
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.runtime.multidag_cl_v2_r03.preflight import static_support

LABELS = {"l0": "V1-L0-Raw", "ema": "V1-L0-EMA", "full": "V1-Full", "base": "V1-Base"}
COMPARISONS = (("base", "l0"), ("base", "full"), ("ema", "l0"), ("full", "l0"))
TAGS = ("Best", "E30")
METRICS = ("accuracy", "weighted_f1", "macro_f1", "uar", "loss")
THRESHOLD = 706
LIMIT_BYTES = 64 * (1 << 20)
HEX = re.compile(r"[0-9a-f]{64}\Z")
GIT_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
PLOTTER = "scripts/analysis/models/multidag_cl/r3_screen_plots.py"
PAYLOAD_MEMBERS = {
    "DESIGN.md", "seed2026.yaml", "git_identity.json", "preflight.json", "state.json",
    "results.json", "updates.json", "analysis.json", "dev_predictions.json", "confusion.json",
    "epoch_history.json", "mechanism.json", "runtime.log", "verification.json",
    "r3_screen_plots.py", "README.md", "plot_index.json",
}


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def read_ema(runtime, run):
    result = read_json(run / "ema_result.json")
    validate_hold(result)
    directory = run / "checkpoints"
    last = runtime.validate_ema_endpoint(run)
    expected = {"ema_best.pt": last["ema_best_state_dict"], "ema_e30.pt": last["ema_state_dict"]}
    for name, state in expected.items():
        require(_state_identity(load_checkpoint(directory / name, torch.device("cpu"))) == _state_identity(state),
                f"{name} differs from committed EMA tensors")
    runtime.ema.load_state_dict(expected["ema_best.pt"], strict=True)
    deployed = runtime.ema.deployment().cpu().state_dict()
    name = "ema_deploy_state_dict.pt"
    require(_state_identity(load_checkpoint(directory / name, torch.device("cpu"))) == _state_identity(deployed),
            "EMA deployment differs from committed Best")
    files = (*expected, name)
    require(result["checkpoints"] == {n: sha256_file(directory / n) for n in files}
            and result["checkpoint_paths"] == {n: (directory / n).as_posix() for n in files}
            and result["strict_reload"] is True and result["history"] == last["ema_history"]
            and result["best_epoch"] == last["ema_best_epoch"] and result["endpoint_epoch"] == last["epoch"]
            and result["ema_updates"] == last["ema_updates"],
            "EMA result differs from its committed Last or checkpoint inventory")
    return result


def validate_preflight(receipt, *, config_text=None):
    validate_hold(receipt)
    b = receipt["binding"]
    validate_hold(b)
    require(receipt["optimizer_updates"] == receipt["real_inferences"] == 0
            and b["task"] == TASK and b["design_sha256"] == DESIGN_SHA
            and json_identity(b["recipe"]) == json_identity(recipe(config_text)) and type(b["synthetic"]) is bool
            and b["initialization"]["seeds"]["shared"] == SEED and b["initialization"]["fit_seed"] == SEED,
            "invalid zero-update preflight, mode or seed")
    for name, expected in (("tape", "tape"), ("support", "support"), ("dev", "dev"),
                           ("history", "history"), ("rng_chain", "rng"), ("train_turns", "train_turns")):
        require(json_identity(receipt[name]) == b[f"{expected}_sha256"], f"preflight {name} identity differs")
    support = static_support(receipt["train_turns"], receipt["tape"]["train"], formal=not b["synthetic"])
    require(support == receipt["support"], "support cannot be reconstructed from ordered Train metadata")
    validate_chain(b["initialization"], receipt["rng_chain"], support["batches"])
    probe = receipt["probe"]
    require(probe["full"]["fp64_gradient_match"] is True
            and all(p["signature"] == receipt["rng_chain"][0] for p in probe["first_shape"].values()),
            "required preflight numerical or first-shape probe is absent")
    if not b["synthetic"]:
        history = receipt["history"]
        require((b["epochs"], b["steps_per_epoch"], support["targets"], len(receipt["dev"])) ==
                (EPOCHS, STEPS, 144900, 980)
                and len({r[0] for r in receipt["dev"]}) == 20 and len(receipt["train_turns"]) == 100
                and history["actor_overlap"] == ["Ses04F", "Ses04M"]
                and history["2026"]["initialization"] == b["initialization"]
                and set(probe["resource"]) == set(ARMS), "formal preflight is incomplete")
    require(len(support["batches"]) == b["epochs"] * b["steps_per_epoch"], "preflight update grid differs")
    return b


def endpoint_metrics(tag, arm, result, epoch, dev):
    report = result[tag]
    predictions = report["predictions"]
    population, y, pred, _, _, _ = vector(predictions)
    require([list(row) for row in population] == dev, "endpoint ordered Dev speaker/position/gold differs")
    metrics = result["history"][epoch - 1]["dev"]
    scores, extra, details, bins = _endpoint(predictions, [(u, d, g) for d, u, _, _, g in population], metrics["loss"])
    require(all(isclose(scores["metrics"][k], report["metrics"][k], rel_tol=1e-9, abs_tol=1e-12)
                and isclose(scores["metrics"][k], metrics[k], rel_tol=1e-9, abs_tol=1e-12)
                for k in (*METRICS, "valid_target_count")), "Dev metrics differ from strict-reload logits or trajectory")
    cm = np.asarray(scores["confusion_matrix"])
    require(cm.tolist() == report["confusion_matrix"] and scores["per_class"] == report["per_class"],
            "Dev confusion matrix or per-class metrics differ from logits")
    n = cm.sum(axis=1, keepdims=True)
    correct = int((y == pred).sum())
    checkpoint = (f"ema_{tag.lower()}.pt" if arm == "ema" else
                  "best_model.pt" if tag == "Best" else "last_model.pt")
    return {"epoch": epoch, "metrics": {**scores["metrics"], **extra}, "correct": correct,
            "threshold_reached": correct >= THRESHOLD if len(y) == 980 else None,
            "checkpoint": result["checkpoint_paths"][checkpoint], "sha256": result["checkpoints"][checkpoint],
            "strict_reload": True, "confusion_matrix": cm.tolist(), "per_class": scores["per_class"],
            "confusion_normalized": np.divide(cm, n, out=np.zeros_like(cm, dtype=float), where=n > 0).tolist(),
            "calibration": bins, "confidence": details["confidence"].tolist(), "correctness": (y == pred).tolist()}


def paired(before, after, left, right):
    comparison = compare_population(before, after)
    ids, labels, a, *_ = vector(before)
    _, _, b, *_ = vector(after)
    turns, dialogues = [], defaultdict(list)
    first, repeat = [], []
    seen = set()
    for i, (did, uid, speaker, pos, gold) in enumerate(ids):
        old, new = int(a[i]), int(b[i])
        group = "rescue" if old != gold and new == gold else "damage" if old == gold and new != gold else (
            "wrong_to_different_wrong" if old != new else "same_correct" if old == gold else "same_wrong")
        row = {"dialogue_id": did, "utterance_id": uid, "speaker": speaker, "position": pos,
               "gold": gold, "control": old, "candidate": new, "movement": group}
        turns.append(row)
        dialogues[did].append(row)
        (repeat if (did, speaker) in seen else first).append(row)
        seen.add((did, speaker))
    totals = Counter(r["movement"] for r in turns)
    net = totals["rescue"] - totals["damage"]
    require(net == int((labels == b).sum() - (labels == a).sum()), "R-D identity differs")
    migration = np.zeros((6, 6, 6), dtype=int)
    np.add.at(migration, (labels, a, b), 1)
    delta = {k: 100 * (left["metrics"][k] - right["metrics"][k]) for k in METRICS[:-1]}
    delta_probability = {k: left["metrics"][k] - right["metrics"][k] for k in ("nll", "brier", "ece10")}
    require(isclose(delta["accuracy"], 100 * net / len(turns), abs_tol=1e-10), "ACC migration identity differs")
    return {**comparison, "totals": dict(totals), "R": totals["rescue"], "D": totals["damage"], "net_correct": net,
            "prediction_changes": int((a != b).sum()), "delta_pp": delta,
            "delta_probability": delta_probability, "turns": turns,
            "class_migration_gold_control_candidate": migration.tolist(),
            "first_speaker": dict(Counter(r["movement"] for r in first)),
            "repeat_speaker": dict(Counter(r["movement"] for r in repeat)),
            "dialogue_contribution": {d: dict(Counter(r["movement"] for r in rows)) for d, rows in dialogues.items()}}


def ema_verdict(net_correct, raw_metrics, ema_metrics):
    if net_correct > 0:
        return "EXPLORATORY_ACC_GAIN"
    if any(ema_metrics[k] < raw_metrics[k] for k in ("nll", "ece10")):
        return ("ACC_TIED_PROBABILITY_QUALITY_GAIN" if net_correct == 0
                else "ACC_DOWN_PROBABILITY_QUALITY_GAIN")
    return "NO_EMA_BENEFIT"


def summarize(receipt, results, ledgers, state, *, config_text=None):
    b = validate_preflight(receipt, config_text=config_text)
    validate_hold(state)
    epochs, steps = b["epochs"], b["steps_per_epoch"]
    require(set(results) == set(LABELS) and set(ledgers) == set(ARMS)
            and state["binding_sha256"] == json_identity(b)
            and state["task"] == TASK and state["synthetic"] is b["synthetic"]
            and state["budget"] == len(ARMS) * epochs * steps
            and state["TRAINING_COMPLETE"] == "YES" and state["TEST"] == "HOLD",
            "missing trajectories, HOLD, budget or batch binding")
    fit_n, dev_n = receipt["support"]["epochs"][0]["targets"], len(receipt["dev"])
    trajectory, endpoints, mechanism, costs = {}, {}, {}, {}
    for arm, result in results.items():
        validate_hold(result)
        history = result["history"]
        require([r["epoch"] for r in history] == list(range(1, epochs + 1)) and result["endpoint_epoch"] == epochs,
                "evaluation grid is incomplete")
        best = select(history, steps).best.epoch
        require(best == result["best_epoch"], "Best fails independent selection")
        require(set(result["checkpoint_paths"]) == set(result["checkpoints"])
                and all(HEX.fullmatch(d) for d in result["checkpoints"].values()), "bad checkpoint hashes")
        trajectory[arm] = []
        for row in history:
            for name, count in (("fit", fit_n), ("dev", dev_n)):
                require(row[name]["valid_target_count"] == count and all(isfinite(row[name][k]) for k in METRICS),
                        "Fit/Dev target counts or metrics differ")
            trajectory[arm].append({"epoch": row["epoch"], "best": row["epoch"] == best,
                                    "fit": row["fit"], "dev": row["dev"]})
        endpoints[arm] = {tag: endpoint_metrics(tag, arm, result, epoch, receipt["dev"])
                          for tag, epoch in (("Best", best), ("E30", epochs))}
        costs[arm] = {"epoch_timing": [{k: v for k, v in r.items() if k.endswith(("_seconds", "_bytes"))
                                       or k in ("seconds", "epoch")} for r in history]}
        if arm == "ema":
            require(result["ema_updates"] == epochs * steps and result["strict_reload"] is True
                    and all("steps" not in row for row in history), "EMA must share the L0 update records")
            costs[arm].update(ema_alpha=ALPHA, shadow_bytes=receipt["probe"]["parameter_bytes"])
            continue
        require(result["optimizer_steps"] == epochs * steps and result["initialization"] == b["initialization"]
                and result["experiment"]["binding"] == json_identity(b) and result["experiment"]["seed"] == SEED
                and result["experiment"]["trajectory"] == arm and result["synthetic_only"] is b["synthetic"]
                and (result["parameter_count"], result["deployment_parameter_count"]) == (2326402, 2325238),
                "run recipe, seed, scope or parameters differ")
        validate_tape(result, receipt["tape"])
        rows = [r for epoch in history for r in epoch["steps"]]
        ledger = ledgers[arm]
        require(len(rows) == epochs * steps and ledger["intent"] is None and ledger["rows"] == rows
                and ledger["trajectory"] == arm and ledger["phase"] == "EPOCH_COMMITTED"
                and ledger["recipe_sha256"] == state["binding_sha256"] and ledger["task"] == TASK
                and ledger["batch_id"] == state["batch_id"] and ledger["date"] == state["date"]
                and [(c["epoch"], c["step"]) for c in ledger["commits"]] ==
                [(e, e * steps) for e in range(1, epochs + 1)]
                and ledger["commits"][-1]["last_sha256"] == result["checkpoints"]["last_model.pt"],
                "durable applied rows or committed Last do not match the result")
        mechanism[arm] = []
        for i, row in enumerate(rows):
            batch = receipt["support"]["batches"][i]
            validate_step(row, arm, batch, receipt["rng_chain"][i], i)
            if arm != "l0":
                stats = row["reference_support"]
                mechanism[arm].append({"step": i + 1, **stats, "targets": row["valid_targets"],
                                       "coverage": stats["support"] / row["valid_targets"],
                                       "view_ce": row["reference_ce"], "weighted_contribution":
                                       row["view_weight"] * row["reference_ce"]})
        costs[arm].update(parameters=result["parameter_count"], deployed=result["deployment_parameter_count"],
                          checkpoint_seconds=[c["seconds"] for c in ledger["commits"]],
                          update_seconds=sum(r["update_seconds"] for r in rows),
                          ema_update_seconds=sum(r["ema_seconds"] for r in rows))
        require(sum(r["valid_targets"] for r in rows) == receipt["support"]["targets"], "Train exposure differs")
    comparisons = []
    for candidate, control in COMPARISONS:
        comparisons.append({"candidate": candidate, "control": control, "endpoints": {
            tag: paired(results[control][tag]["predictions"], results[candidate][tag]["predictions"],
                        endpoints[candidate][tag], endpoints[control][tag]) for tag in TAGS}})
    draw_ids = {data["interval"]["index_sha256"] for comparison in comparisons
                for data in comparison["endpoints"].values()}
    require(len(draw_ids) == 1, "bootstrap index differs across comparisons")
    ema_raw = [{"epoch": i, "delta_dev": {k: ema["dev"][k] - raw["dev"][k] for k in METRICS}}
               for i, (ema, raw) in enumerate(zip(trajectory["ema"], trajectory["l0"]), 1)]
    acc = [comparison["endpoints"]["Best"]["net_correct"] for comparison in comparisons]
    verdict = {"base": ("SUPPORTS_HISTORY_SEPARATION" if acc[0] > 0 and acc[1] > 0 else
                        "EXTRA_SUPERVISION_POSSIBLE" if acc[0] > 0 else "NO_BASE_ACC_GAIN"),
               "ema": ema_verdict(acc[2], endpoints["l0"]["Best"]["metrics"], endpoints["ema"]["Best"]["metrics"]),
               "review": any(v["endpoints"]["Best"]["delta_pp"]["accuracy"] *
                             v["endpoints"]["Best"]["delta_pp"]["weighted_f1"] < 0 for v in comparisons)}
    return {"labels": LABELS, "trajectories": trajectory, "endpoints": endpoints, "comparisons": comparisons,
            "bootstrap_index_sha256": next(iter(draw_ids)), "mechanism": mechanism, "ema_vs_raw_by_epoch": ema_raw,
            "costs": costs, "verdict": verdict, "updates": len(ARMS) * epochs * steps,
            "epochs_evaluated": len(LABELS) * epochs, "predictions": len(LABELS) * len(TAGS) * dev_n,
            "synthetic": b["synthetic"],
            "test_policy": "HOLD"}


def _verification(summary):
    return {k: summary[k] for k in ("updates", "epochs_evaluated", "predictions", "synthetic",
                                     "test_policy", "bootstrap_index_sha256")}


def file_sizes(results):
    return {arm: {name: Path(path).stat().st_size for name, path in result["checkpoint_paths"].items()}
            for arm, result in results.items()}


def evidence_tables(receipt, results, summary):
    binding = receipt["binding"]
    predictions, confusion = [], []
    for arm in LABELS:
        for tag in TAGS:
            endpoint = summary["endpoints"][arm][tag]
            key = {"arm": arm, "endpoint": tag, "epoch": endpoint["epoch"]}
            predictions.extend({**key, **row} for row in results[arm][tag]["predictions"])
            confusion.append({**key, **{name: endpoint[name] for name in
                             ("confusion_matrix", "confusion_normalized", "per_class")}})
    return {
        "git_identity.json": {"head": binding["head"], "candidate": binding["git_identity"],
                              "source_sha256": binding["sources"], "design_sha256": binding["design_sha256"],
                              "config_sha256": binding["config_sha256"]},
        "dev_predictions.json": predictions,
        "confusion.json": confusion,
        "epoch_history.json": summary["trajectories"],
        "mechanism.json": {"view": summary["mechanism"], "ema_vs_raw_by_epoch": summary["ema_vs_raw_by_epoch"]},
    }


def manifest_for(files):
    return {name: {"sha256": sha256(data).hexdigest(), "bytes": len(data)} for name, data in files.items()}


def sha256sums(files):
    return "".join(f"{sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)).encode("ascii")


def export(paths, state, design, config, receipt_path, results, *, batch, collect, run_log):
    root = paths.analysis_root
    root.mkdir(parents=True, exist_ok=True)
    receipt = read_json(receipt_path)
    ledgers = {arm: read_json(paths.manifest_root / f"{arm}_updates.json") for arm in ARMS}
    config_bytes = config.read_bytes()
    summary = summarize(receipt, results, ledgers, state, config_text=config_bytes.decode("utf-8"))
    sizes = file_sizes(results)
    report = {**_verification(summary), "semantic_verification": "PASS",
              "analysis_sha256": json_identity(summary), "checkpoint_bytes": sizes}
    files = {"DESIGN.md": design.read_bytes(), "seed2026.yaml": config_bytes,
             "preflight.json": receipt_path.read_bytes(), "state.json": encode(state),
             "results.json": encode(results), "updates.json": encode(ledgers), "analysis.json": encode(summary),
             "r3_screen_plots.py": Path(r3_screen_plots.__file__).read_bytes(),
             "runtime.log": inside(run_log, paths.output_base).read_bytes(),
             "README.md": r3_screen_plots.README.encode("utf-8")}
    files.update({name: encode(table) for name, table in evidence_tables(receipt, results, summary).items()})
    for name, data in files.items():
        inside(root / name, paths.output_base).write_bytes(data)
    plots = r3_screen_plots.render(summary, ledgers, root)
    files.update({name: inside(root / name, paths.output_base).read_bytes() for name in plots})
    files["plot_index.json"] = encode(plots)
    files["verification.json"] = encode(report)
    verify_members(files)
    for name in ("plot_index.json", "verification.json"):
        inside(root / name, paths.output_base).write_bytes(files[name])
    if not collect:
        return {"ANALYSIS_EXPORT": "COMPLETE", "ANALYSIS_BUNDLE": "PENDING", "PLOT_READY": "YES"}
    files["manifest.json"] = encode(manifest_for(files))
    files["SHA256SUMS.txt"] = sha256sums(files)
    package = inside(root / f"{batch}.zip", paths.output_base)
    temporary = inside(package.with_suffix(".zip.tmp"), paths.output_base)
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as out:
        for name, data in files.items():
            out.writestr(name, data)
    digest = sha256_file(temporary)
    verify(temporary, expected_sha=digest)
    temporary.replace(package)
    verify(package, expected_sha=digest)
    for name in ("manifest.json", "SHA256SUMS.txt"):
        inside(root / name, paths.output_base).write_bytes(files[name])
    durable_json(root / "bundle_sha256.json", {"file": package.name, "sha256": digest})
    return {"ANALYSIS_EXPORT": "COMPLETE", "ANALYSIS_BUNDLE": "PASS", "PLOT_READY": "YES",
            "bundle_sha256": digest, "bundle": package.as_posix()}


def verify_members(files):
    expected_plots = r3_screen_plots.index()
    require(set(files) == PAYLOAD_MEMBERS | set(expected_plots), "analysis archive members are incomplete or unexpected")
    require(json.loads(files["plot_index.json"]) == expected_plots, "plot inventory differs")
    for name in expected_plots:
        require(files[name].startswith(b"\x89PNG\r\n\x1a\n" if name.endswith(".png") else b"<?xml"),
                f"invalid plot artifact: {name}")
    receipt, state, results, ledgers = [json.loads(files[k]) for k in (
        "preflight.json", "state.json", "results.json", "updates.json")]
    binding = receipt["binding"]
    require(sha256(files["DESIGN.md"]).hexdigest() == binding["design_sha256"] == DESIGN_SHA
            and sha256(files["seed2026.yaml"]).hexdigest() == binding["config_sha256"]
            and sha256(files["preflight.json"]).hexdigest() == state["preflight_sha256"]
            and sha256(files["r3_screen_plots.py"]).hexdigest() == binding["sources"][PLOTTER]
            and all(HEX.fullmatch(d) for d in binding["sources"].values()), "design, receipt or source/config SHA differs")
    candidate = binding["git_identity"]
    require(GIT_OID.fullmatch(binding["head"]) and binding["head"] == candidate["commit"]
            and GIT_OID.fullmatch(candidate["tree"]) and
            candidate["candidate_verified"] is (not binding["synthetic"]),
            "Git identity differs from the bound candidate or execution scope")
    if not binding["synthetic"]:
        blobs = candidate["blobs"]
        oid_length = {"sha1": 40, "sha256": 64}.get(candidate["blob_object_format"])
        require(oid_length == len(candidate["commit"]) == len(candidate["tree"])
                and set(blobs) == set(binding["sources"])
                and all(len(oid) == oid_length and GIT_OID.fullmatch(oid) for oid in blobs.values()),
                "formal candidate Git tree is missing runtime sources")
    require(files["runtime.log"].decode("utf-8").strip(), "run log is empty")
    recreated = summarize(receipt, results, ledgers, state,
                          config_text=files["seed2026.yaml"].decode("utf-8"))
    require(recreated == json.loads(files["analysis.json"]), "packaged analysis differs from independent recomputation")
    for name, expected in evidence_tables(receipt, results, recreated).items():
        require(encode(expected) == files[name], f"{name} differs from independently verified evidence")
    report = json.loads(files["verification.json"])
    require(all(report[k] == v for k, v in _verification(recreated).items())
            and report["semantic_verification"] == "PASS"
            and report["analysis_sha256"] == json_identity(recreated)
            and set(report["checkpoint_bytes"]) == set(results)
            and all(set(report["checkpoint_bytes"][arm]) == set(result["checkpoints"])
                    and all(type(n) is int and n > 0 for n in report["checkpoint_bytes"][arm].values())
                    for arm, result in results.items()), "verification or cost report differs")
    return _verification(recreated)


def verify(path, *, expected_sha):
    require(isinstance(expected_sha, str) and HEX.fullmatch(expected_sha), "expected full lowercase SHA256")
    require(path.stat().st_size <= LIMIT_BYTES, "oversize outer archive")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected_sha, "outer bundle SHA256 mismatch")
    with ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        require(len(members) <= 50 and len(names) == len(set(names)) and
                sum(m.file_size for m in members) <= LIMIT_BYTES, "duplicate or oversized archive members")
        for m in members:
            name = PurePosixPath(m.filename)
            require(not m.is_dir() and len(name.parts) == 1 and name.as_posix() == m.filename
                    and not any(c in m.filename for c in ("\\", ":", "\0")) and m.filename not in (".", "..")
                    and stat.S_IFMT(m.external_attr >> 16) in (0, stat.S_IFREG),
                    f"unsafe archive member: {m.filename}")
        files = {m.filename: archive.read(m) for m in members}
    require({"manifest.json", "SHA256SUMS.txt"} <= files.keys(), "missing archive manifest or SHA256SUMS")
    sums = files.pop("SHA256SUMS.txt")
    require(sums == sha256sums(files), "archive SHA256SUMS differs")
    manifest = json.loads(files.pop("manifest.json"))
    require(manifest == manifest_for(files), "archive member SHA256 or length mismatch")
    return {"status": "PASS", "sha256": expected_sha, **verify_members(files)}
