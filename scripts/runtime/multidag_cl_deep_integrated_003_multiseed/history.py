"""Read-only authentication of the actual DESIGN_003 and Fusion return packages."""

import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

import torch
import yaml

from models.multidag_cl.deep_integrated_003.model import SEEDS as ORIGINAL_STREAMS
from models.multidag_cl.fusion.model import FusionTAV
from models.multidag_cl.ta_v0 import LABEL_VOCAB
from scripts.analysis.models.multidag_cl.deep_integrated_003_analysis import CLASSIFICATION, verify_bundle
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint, _population_digest
from scripts.analysis.models.multidag_cl.export_fusion_final_5seed_bundle import verify_pairing
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_e1_sources, verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS, TASK as ORIGINAL_TASK, load_recipe
from scripts.runtime.multidag_cl_fusion.spec import make_final_config
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from .spec import ARMS, BASE_HEAD, ENDPOINT, FUSION_GROUP, ROOT, SEEDS, STEPS

DESIGN_SHA = "7b14f99c2df24d01af93904734c886ad48ede48c7d207149e9c0ff4245791a76"
DESIGN_PREFLIGHT_SHA = "e7e6b4d536fb5280fa217c3a21c6b226f137578a9fcd8f16b74fb5d3b6e064f3"
DESIGN_BATCH = "design003_seed100_20261130_01"
FUSION_SHA = "0be8cc3329df005fadbbf2e4680d97195eafa44f47834cf1ff29a9f52978c1b1"
FUSION_HEAD = "85590fbf97d0c5aad0c5547142a98fc20e342dc4"
FUSION_BATCH = "fusion_final_5seed_20261123"
FUSION_PROTOCOL = "FUSION_FINAL_PAIRED_5SEED_CONFIRMATION"
METRICS = (*CLASSIFICATION, "loss")
COUNTS = {"train": (100, 4830), "dev": (20, 980)}
CHECKPOINTS = {"best_model.pt", "last_model.pt", "deploy_state_dict.pt"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def members(package):
    index = {}
    for member in package:
        name = member.name.rstrip("/")
        path = PurePosixPath(name)
        require(name and "\\" not in name and ":" not in name and not path.is_absolute()
                and ".." not in path.parts and (member.isfile() or member.isdir()) and name not in index,
                "unsafe, repeated or non-regular historical archive member")
        index[name] = member
    return index


def csv_rows(raw, *, delimiter=","):
    reader = csv.DictReader(StringIO(raw.decode("utf-8")), delimiter=delimiter)
    rows = list(reader)
    require(rows and len(set(reader.fieldnames)) == len(reader.fieldnames)
            and all(None not in row and None not in row.values() for row in rows), "invalid historical table")
    return rows


def prediction(row, *, prediction_id="predicted_label_id"):
    return {"utterance_id": row["utterance_id"], "dialogue_id": row["dialogue_id"],
            "true_label": int(row["true_label_id"]), "predicted_label": int(row[prediction_id]),
            "logits": [float(row[f"logit_{label}"]) for label in LABEL_VOCAB],
            "probabilities": [float(row[f"prob_{label}"]) for label in LABEL_VOCAB],
            **{key: int(row[key]) for key in ("speaker", "position") if key in row}}


def entries(rows):
    return [(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in rows]


def verify_order(pairing, *, reference_population, tape=None, legacy_rng=False):
    require(pairing["population"] == reference_population
            and set(pairing["train"]) == {str(i) for i in range(1, ENDPOINT + 1)},
            "historical population or sampler epoch grid differs")
    for split, records in (("train", pairing["train"]), ("dev", {"1": pairing["dev"]})):
        for epoch, row in records.items():
            hashes = row["batch_sha256"]
            require(len(hashes) == (STEPS if split == "train" else 2)
                    and all(digest(h) for h in hashes) and digest(row["dialogue_order_sha256"])
                    and row["batch_sequence_sha256"] == json_identity(hashes), "historical sampler digest differs")
            if legacy_rng and split == "train":
                require(all(digest(row[k]) for k in ("training_rng_start_sha256", "training_rng_end_sha256")),
                        "historical F0 training RNG evidence is incomplete")
            if tape is not None:
                batches = tape[split][epoch]
                dids = [did for batch in batches for did in batch["dialogue_ids"]]
                count, targets = COUNTS[split]
                require(hashes == [b["sha256"] for b in batches] and len(set(dids)) == len(dids) == count
                        and sum(b["valid_targets"] for b in batches) == targets
                        and [len(b["dialogue_ids"]) for b in batches] ==
                        ([16] * 6 + [4] if split == "train" else [16, 4]),
                        "archived sampler tape differs from the run identity")


def certify_seed100(path):
    path = Path(path)
    require(sha256_file(path) == DESIGN_SHA, "DESIGN_003 seed100 outer SHA256 differs")
    verify_frozen_source()
    verified = verify_bundle(path)
    with tarfile.open(path, "r:gz") as package:
        def raw(name):
            return package.extractfile(name).read()

        def read(name):
            return json.loads(raw(name))

        state, preflight, protocol, ids, tape = map(
            read, ("batch_state.json", "preflight.json", "analysis_protocol.json", "run_identity.json", "sampler_tape.json"))
        identity = state["identity"]
        for record in (identity, state, preflight, protocol):
            validate_hold(record)
        require(verified["mode"] == "formal" and state["task"] == ORIGINAL_TASK
                and state["batch_id"] == preflight["batch_id"] == DESIGN_BATCH
                and state["epochs"] == protocol["epochs"] == ENDPOINT
                and identity["git_head"] == preflight["git_head"] == BASE_HEAD
                and state["identity_sha256"] == preflight["identity_sha256"] == json_identity(identity)
                and sha256(raw("preflight.json")).hexdigest() == DESIGN_PREFLIGHT_SHA
                and preflight["optimizer_updates"] == 0
                and identity["recipe"] == load_recipe()
                and protocol["population"] == {"dev_dialogues": 20, "dev_utterances": 980},
                "historical DESIGN_003 identity, preflight, or recipe differs")
        sources = verify_e1_sources(identity["files_sha256"])
        population = ids[ARMS[0]]["batch_pairing"]["population"]
        require(set(population) == set(COUNTS) and all(
            (population[s]["dialogues"], population[s]["utterances"]) == COUNTS[s]
            and digest(population[s]["sha256"]) for s in COUNTS), "invalid archived DESIGN_003 population")
        require(ids[ARMS[0]]["initialization"] == ids[ARMS[1]]["initialization"]
                and ids[ARMS[0]]["batch_pairing"] == ids[ARMS[1]]["batch_pairing"],
                "seed100 N0/P pairing differs")
        verify_order(ids[ARMS[0]]["batch_pairing"], reference_population=population, tape=tape)
        names = [n.name for n in package.getmembers() if n.name.startswith("tables/")]
        all_tables = {PurePosixPath(n).stem: csv_rows(raw(n)) for n in names}
        tables = {name: [r for r in rows if r["arm"] in ARMS]
                  for name, rows in all_tables.items() if "arm" in rows[0]}
        tables["historical_trajectory"] = all_tables["historical_trajectory"]
        for name in ("r_d_net", "confusion_migrations", "paired_bootstrap"):
            tables[name] = [r for r in tables[name] if r["control"] in ARMS]
        first_rng = None
        stamps = {}
        for arm in ARMS:
            record = ids[arm]
            experiment, initial = record["experiment"], record["initialization"]
            validate_hold(experiment)
            require(state["arms"][arm] == "COMPLETE" and experiment["arm"] == arm
                    and experiment["batch_id"] == DESIGN_BATCH and experiment["task"] == ORIGINAL_TASK
                    and experiment["mode"] == "formal" and experiment["prepared_identity_sha256"] == json_identity(identity)
                    and initial["seeds"] == ORIGINAL_STREAMS and initial == preflight["initialization"][arm]
                    and all(digest(initial[k]) for k in ("all_sha256", "shared_sha256", "graph_sha256"))
                    and set(record["checkpoints"]) == CHECKPOINTS
                    and all(digest(h) for h in record["checkpoints"].values()), f"seed100 {arm} identity differs")
            checkpoints = {r["checkpoint"]: r["sha256"] for r in tables["checkpoint_identity"] if r["arm"] == arm}
            resource, = [r for r in tables["resource_identity"] if r["arm"] == arm]
            require(checkpoints == record["checkpoints"]
                    and (int(resource["parameters"]), int(resource["deployment_parameters"])) == PARAMETERS[arm]
                    and int(resource["optimizer_updates"]) == ENDPOINT * STEPS, f"seed100 {arm} resource identity differs")
            steps = [r for r in tables["optimizer_steps"] if r["arm"] == arm]
            require([int(r["step"]) for r in steps] == list(range(1, ENDPOINT * STEPS + 1))
                    and all(int(r["epoch"]) == (i // STEPS) + 1
                            and isclose(float(r["objective"]), float(r["hard_ce"]) + float(r["weighted_text_ce"])
                                        + float(r["weighted_extra_ce"]), abs_tol=1e-6)
                            and int(r["valid_targets"]) == int(r["hard_ce_denominator"])
                            == int(r["text_ce_denominator"]) == int(r["extra_ce_denominator"])
                            == tape["train"][r["epoch"]][i % STEPS]["valid_targets"]
                            for i, r in enumerate(steps)), f"seed100 {arm} update schedule or objective differs")
            require(first_rng is None or first_rng == steps[0]["rng_before_sha256"],
                    "seed100 N0/P first update RNG differs")
            first_rng = steps[0]["rng_before_sha256"]
            require(first_rng == json_identity(initial["first_update_rng"]), "seed100 first step RNG differs from initialization")
            for name in ("diagnostic_samples", "diagnostic_losses"):
                require([int(r["epoch"]) for r in tables[name] if r["arm"] == arm] == list(range(ENDPOINT + 1)),
                        f"seed100 {arm} diagnostic epochs are incomplete")
            for name, key in (("mechanism", "quantity"), ("gradient_routing", "parameter_group")):
                rows = [(int(r["epoch"]), r[key]) for r in tables[name] if r["arm"] == arm]
                keys = {k for e, k in rows if e == 0}
                require(keys and len(rows) == len(set(rows))
                        and set(rows) == {(e, k) for e in range(ENDPOINT + 1) for k in keys},
                        f"seed100 {arm} diagnostic quantities are incomplete")
            endpoints = {r["endpoint"]: {"epoch": int(r["epoch"]), **{m: float(r[m]) for m in METRICS}}
                         for r in tables["overall_metrics"] if r["arm"] == arm}
            stamps[arm] = {"initialization": initial, "checkpoints": checkpoints, "updates": len(steps),
                           "endpoints": endpoints}
        dev = entries([prediction(r) for r in tables["predictions"]
                       if r["arm"] == ARMS[0] and r["endpoint"] == "Best"])
        require(_population_digest(dev) == protocol["population_sha256"], "seed100 labeled Dev identity differs")
    require(sha256_file(path) == DESIGN_SHA, "DESIGN_003 archive changed during certification")
    certificate = {**verified, "status": "CERTIFIED_ARCHIVE", "head": BASE_HEAD, "sources": sources,
                   "preflight_sha256": DESIGN_PREFLIGHT_SHA, "population_sha256": protocol["population_sha256"],
                   "population": population, "runs": stamps, "sampler_sha256": json_identity(tape),
                   "weight_evidence": "ARCHIVED_HASHES_AND_STRICT_RELOAD_RECORDS"}
    inherited = identity["history_certificate"]
    f0_hashes = inherited["baseline_checkpoints"]
    f0_path = f"{FUSION_GROUP}/runs/tav_track_fusion_final_f0_s100/checkpoints/best_model.pt"
    d0 = [r for r in all_tables["predictions"] if r["arm"] == "F0/D0" and r["endpoint"] == "Best"]
    require(digest(f0_hashes[f0_path]) and len(d0) == 980, "seed100 F0/D0 historical bridge is incomplete")
    return {"certificate": certificate, "tables": tables, "tape": tape, "ids": {a: ids[a] for a in ARMS},
            "entries": dev, "data_identity": identity["data_identity"],
            "b0_descriptive": [r for r in all_tables["overall_metrics"] if r["arm"] == "E1 B0"],
            "environment": inherited["historical_environment"],
            "math_environment": inherited["historical_process_diagnostics"]["math_environment"],
            "f0_bridge": {"best_sha256": f0_hashes[f0_path], "predictions": [prediction(r) for r in d0],
                          "pairing": ids[ARMS[0]]["batch_pairing"]}}


def stripped_pairing(pairing):
    return {**pairing, "train": {epoch: {key: value for key, value in row.items()
                                         if not key.startswith("training_rng_")}
                                for epoch, row in pairing["train"].items()}}


def f0_run(seed, read, analysis, master, seed100, runs_root):
    config = make_final_config("F0", seed)
    run_id = config["experiment_id"]
    prefix = "runs/" + run_id
    manifest = json.loads(read(f"{prefix}/manifests/run_manifest.json"))
    evidence = json.loads(read(f"{prefix}/reports/validation_best_dev_evidence.json"))
    resolved = yaml.safe_load(read(f"{prefix}/resolved_config.yaml"))
    for record in (manifest, evidence):
        validate_hold(record, legacy=True)
    jobs = [job for job in master["training_jobs"] if job["experiment_id"] == run_id]
    arch = {k: config[k] for k in ("architecture_lineage", "frontend_source", "graph_core", "fusion")}
    require(len(jobs) == 1 and manifest == jobs[0]["result"]
            and manifest["run_id"] == run_id and manifest["seed"] == seed
            and manifest["status"] == "completed" and manifest["training_finished"] is True
            and manifest["git_head"] == FUSION_HEAD and manifest["synthetic_only"] is False
            and manifest["architecture_identity"] == json_identity(arch)
            and manifest["training_config"] == config["training"] and manifest["config_sha256"] == json_identity(config)
            and resolved["audit_config"] == config and manifest["parameter_count"] == 1638306
            and manifest["fusion"] == config["fusion"] and manifest["active_modalities"] == "TAV"
            and manifest["context"] == "past_all_causal" and manifest["best_checkpoint_reloaded"] is True
            and manifest["data_identity"] == resolved["data_identity"] == seed100["data_identity"]
            and manifest["last_completed_epoch"] == ENDPOINT and manifest["optimizer_steps"] == ENDPOINT * STEPS,
            f"F0 seed {seed} run/recipe identity differs")
    pairing = manifest["batch_pairing"]
    require(jobs[0]["variant"] == "F0" and jobs[0]["seed"] == seed,
            f"F0 seed {seed} master job key differs")
    verify_pairing(jobs[0], master["pairing_by_seed"][str(seed)], device="cuda")
    verify_order(pairing, reference_population=seed100["certificate"]["population"], legacy_rng=True)
    rows = csv_rows(read(f"{prefix}/logs/epoch_metrics.tsv"), delimiter="\t")
    plotted = csv_rows(analysis(f"epoch_history_F0_seed{seed}.csv"))
    require([int(r["epoch"]) for r in rows] == list(range(1, ENDPOINT + 1)) and len(plotted) == ENDPOINT,
            f"F0 seed {seed} trajectory is incomplete")
    trajectory = []
    for i, (row, plotted_row) in enumerate(zip(rows, plotted), 1):
        require(all(plotted_row[k] == row[k] for k in row if k in plotted_row)
                and plotted_row["variant"] == "F0" and int(plotted_row["seed"]) == seed
                and plotted_row["split"] == "dev" and int(row["optimizer_steps"]) == i * STEPS
                and (int(row["train_dialogues"]), int(row["train_targets"])) == COUNTS["train"],
                f"F0 seed {seed} trajectory identity differs")
        metrics = {key: float(row[f"dev_{key}"]) for key in METRICS}
        require(all(isfinite(v) for v in metrics.values()), "invalid F0 trajectory numeric value")
        trajectory.append({"epoch": i, **metrics, "training_step_loss": float(row["train_loss"]),
                           "optimizer_steps": i * STEPS})
    best = min(trajectory, key=lambda r: (-r["weighted_f1"], r["loss"], r["epoch"]))
    checkpoint_sha = manifest["best_checkpoint_sha256"]
    require(best["epoch"] == manifest["best_epoch"] and digest(checkpoint_sha)
            and evidence["checkpoint_sha256"] == checkpoint_sha and evidence["split"] == "dev"
            and evidence["optimizer_steps_performed"] == 0
            and all(evidence["metrics"][key] == best[key] for key in METRICS)
            and evidence["metrics"] == manifest["best_dev_metrics"], f"F0 seed {seed} Best identity differs")
    predictions = csv_rows(analysis(f"dev_predictions_F0_seed{seed}.csv"))
    require(all(r["variant"] == "F0" and int(r["seed"]) == seed and r["split"] == "dev" for r in predictions),
            f"F0 seed {seed} prediction identity differs")
    predicted = [prediction(row, prediction_id="pred_label_id") for row in predictions]
    require(predicted == evidence["predictions"], f"F0 seed {seed} exported and original predictions differ")
    report, calibration, _, _ = _endpoint(predicted, seed100["entries"], best["loss"])
    require(report["metrics"] == evidence["metrics"], f"F0 seed {seed} recomputed metrics differ")
    status, reason = "REFERENCE_ONLY", "Best checkpoint bytes absent from the lightweight Fusion archive"
    live = runs_root / run_id / "checkpoints/best_model.pt" if runs_root is not None else None
    if live is not None and (live.exists() or live.is_symlink()):
        require(live.is_file() and sha256_file(live) == checkpoint_sha, f"F0 seed {seed} Best checkpoint SHA differs")
        ckpt = load_checkpoint(live, torch.device("cpu"))
        require(ckpt["audit_config"] == config and ckpt["seed"] == seed and ckpt["epoch"] == best["epoch"]
                and ckpt["epoch_complete"] is True and ckpt["optimizer_steps"] == best["optimizer_steps"]
                and ckpt["data_identity"] == manifest["data_identity"] and ckpt["git_head"] == FUSION_HEAD
                and ckpt["best_dev_weighted_f1"] == best["weighted_f1"] and ckpt["best_dev_loss"] == best["loss"],
                f"F0 seed {seed} Best checkpoint metadata differs")
        validate_hold(ckpt, legacy=True)
        with torch.random.fork_rng(devices=[]):
            FusionTAV(config).load_state_dict(ckpt["model_state_dict"], strict=True)
        status, reason = "CERTIFIED", "archived evidence plus byte-verified strict Best checkpoint"
    if seed == 100:
        bridge = seed100["f0_bridge"]
        require(bridge["best_sha256"] == checkpoint_sha and stripped_pairing(pairing) == bridge["pairing"]
                and all(all(r[k] == b[k] for k in ("utterance_id", "dialogue_id", "true_label", "predicted_label"))
                        and all(isclose(x, y, abs_tol=2e-6, rel_tol=2e-6)
                                for key in ("logits", "probabilities") for x, y in zip(r[key], b[key]))
                        for r, b in zip(predicted, bridge["predictions"])), "seed100 historic F0/D0 bridge differs")
        status, reason = "CERTIFIED", "approved DESIGN_003 preflight verified F0/D0 Best state equality and sampler identity"
    return {"seed": seed, "status": status, "reason": reason, "head": FUSION_HEAD,
            "best_sha256": checkpoint_sha, "config_sha256": manifest["config_sha256"],
            "initialization": manifest["shared_initialization"], "pairing": pairing,
            "Best": {**report, "epoch": best["epoch"], "calibration": calibration, "predictions": predicted},
            "trajectory": trajectory}


def certify_fusion(path, seed100, *, runs_root=None):
    if path is None or (not path.exists() and not path.is_symlink()):
        return {seed: {"seed": seed, "status": "ASSET_UNAVAILABLE", "reason": "Fusion return archive unavailable"}
                for seed in SEEDS}
    require(sha256_file(path) == FUSION_SHA, "Fusion outer SHA256 differs")
    subprocess.run(["git", "cat-file", "-e", FUSION_HEAD + "^{commit}"], cwd=ROOT, check=True)
    verify_frozen_source()
    with tarfile.open(path, "r:gz") as package:
        index = members(package)
        suffix = f"/00_raw/{FUSION_GROUP}/"
        prefixes = {name.split(suffix)[0] for name in index if suffix in name}
        require(len(prefixes) == 1, "Fusion historical group is missing or ambiguous")
        root, = prefixes

        def read(name):
            return package.extractfile(index[root + suffix + name]).read()

        git_status, = [n for n in index if n.endswith("/git_identity_and_status.txt")]
        git_evidence = package.extractfile(index[git_status]).read().decode()
        changes = git_evidence.split("===== STATUS SHORT =====", 1)[1].split("===== MODIFIED TRACKED FILES =====", 1)[0]
        require(FUSION_HEAD in git_evidence and {line.strip() for line in changes.splitlines() if line.strip()}
                == {"M docs/research/fusion/HYBRID_DIRECTIONAL_INTERVENTION_20261121.md",
                    "?? third_party/MMGCN_official/", "?? third_party/RUCM3ED_official/", "?? third_party/pretrained/"},
                "historical Fusion source checkout reports unregistered changes")
        master = json.loads(read(f"manifests/batches/{FUSION_BATCH}/fusion_final_5seed_run_manifest.json"))
        analysis_prefix = f"analysis/batches/{FUSION_BATCH}/"
        manifest = json.loads(read(analysis_prefix + "analysis_bundle_manifest.json"))
        validate_hold(master, legacy=True)
        validate_hold(manifest, legacy=True)
        require(master["batch_id"] == manifest["batch_id"] == FUSION_BATCH
                and master["git_head"] == manifest["git_head"] == FUSION_HEAD
                and master["protocol"] == manifest["protocol"] == FUSION_PROTOCOL
                and master["synthetic_only"] is False and manifest["synthetic_only"] is False
                and master["data_identity"] == manifest["data_identity"] == seed100["data_identity"]
                and master["paired_train_dev_batches"] is True and master["paired_shared_initialization"] is True,
                "historical Fusion master identity differs")

        def analysis(name):
            content = read(analysis_prefix + name)
            require(sha256(content).hexdigest() == manifest["files_sha256"][name],
                    f"Fusion analysis member SHA differs: {name}")
            return content

        result = {}
        for seed in SEEDS:
            try:
                result[seed] = f0_run(seed, read, analysis, master, seed100, runs_root)
            except (KeyError, ValueError, TypeError, RuntimeError) as error:
                result[seed] = {"seed": seed, "status": "INVALID", "reason": str(error)}
    require(sha256_file(path) == FUSION_SHA, "Fusion archive changed during certification")
    return result
