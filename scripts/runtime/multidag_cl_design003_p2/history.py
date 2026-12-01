"""Seed-100-only bridge for the frozen A1 references."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
import tarfile

from models.multidag_cl.deep_integrated_003.model import ADDITIVE, PRODUCT
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint, _population_digest
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import E1_SHA256, verify_e1_sources, verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import (
    COUNTS, DESIGN_BATCH, DESIGN_PREFLIGHT_SHA, DESIGN_SHA, FUSION_BATCH, FUSION_HEAD, FUSION_PROTOCOL,
    FUSION_SHA, METRICS, csv_rows, digest, entries, f0_run, members, prediction, require, stripped_pairing, verify_order,
)
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import BASE_HEAD, FUSION_GROUP
from scripts.runtime.multidag_cl_deep_integrated_003.spec import (
    ENDPOINT, PARAMETERS, ROOT, SEED, STEPS, TASK as ORIGINAL_TASK, load_recipe,
)
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file

PAIRED_SHA = "e59344e5e30c88113a078e7c947a4d49d6137a97b20e867948dcb8d1a0938931"
PAIRED_BATCH = "design003_paired5seed_20261130_01"
F0 = "F0/D0"
B0 = "E1 B0"


def optional_asset(path, expected):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return {"status": "ASSET_UNAVAILABLE", "name": path.name}
    require(path.is_file() and sha256_file(path) == expected, f"historical archive SHA differs: {path.name}")
    return {"status": "BYTE_IDENTITY_PASS", "name": path.name, "sha256": expected}


def read_paired(path, *, expected_sha=PAIRED_SHA):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"paired history is unavailable: {path}")
    require(sha256_file(path) == expected_sha, "paired history outer SHA differs")
    frozen = verify_frozen_source()
    with tarfile.open(path, "r:gz") as archive:
        index = members(archive)

        def raw(name):
            return archive.extractfile(index[name]).read()

        manifest = json.loads(raw("analysis_bundle_manifest.json"))
        validate_hold(manifest)
        require(manifest["schema"] == "deep_integrated_003_paired_analysis_v1" and manifest["status"] == "PASS",
                "paired archive manifest schema or state differs")
        inventory = manifest["files"]

        def read(name):
            value = raw(name)
            require(sha256(value).hexdigest() == inventory[name], f"paired archive member SHA differs: {name}")
            return value

        def record(name):
            return json.loads(read(name + ".json"))

        def table(name):
            return [row for row in csv_rows(read("tables/" + name + ".csv")) if row["seed"] == "100"]

        state, preflight, protocol = (record(n) for n in ("batch_state", "preflight", "analysis_protocol"))
        for row in (state, preflight, protocol, state["identity"]):
            validate_hold(row)
        inherited = state["identity"]["seed100_history"]
        require(state["mode"] == protocol["mode"] == "formal" and state["phase"] == "analysis"
                and state["batch_id"] == preflight["batch_id"] == PAIRED_BATCH
                and state["epochs"] == protocol["epochs"] == ENDPOINT and preflight["optimizer_updates"] == 0
                and preflight["status"] == "PASS" and state["identity_sha256"] == preflight["identity_sha256"]
                == json_identity(state["identity"]) and inherited["archive_sha256"] == DESIGN_SHA,
                "paired archive batch provenance differs")
        ids = record("run_identity")
        p, n0 = (ids[f"s100/{arm}"] for arm in (PRODUCT, ADDITIVE))
        for arm, item in ((PRODUCT, p), (ADDITIVE, n0)):
            experiment = item["experiment"]
            validate_hold(experiment)
            require(experiment["arm"] == arm and experiment["task"] == ORIGINAL_TASK
                    and experiment["batch_id"] == inherited["batch_id"] and experiment["mode"] == "formal"
                    and experiment["prepared_identity_sha256"] == inherited["identity_sha256"],
                    f"{arm} recipe identity differs")
            require(state["jobs"][f"s100/{arm}"]["status"] == "CERTIFIED_REUSE"
                    and item["initialization"] == inherited["runs"][arm]["initialization"]
                    and item["checkpoints"] == inherited["runs"][arm]["checkpoints"],
                    f"{arm} reused run identity differs")
        require(p["initialization"] == n0["initialization"] and p["batch_pairing"] == n0["batch_pairing"],
                "seed100 P/N0 pairing differs")
        tape = record("sampler_tapes")["100"]
        require(json_identity(tape) == inherited["sampler_sha256"], "seed100 tape SHA differs")
        pairing = p["batch_pairing"]
        require(pairing["population"] == inherited["population"]
                and all((pairing["population"][k]["dialogues"], pairing["population"][k]["utterances"]) == counts
                        for k, counts in COUNTS.items()), "seed100 population differs")
        verify_order(pairing, reference_population=inherited["population"], tape=tape)
        updates = [r for r in table("optimizer_steps") if r["arm"] == PRODUCT]
        rng = json_identity(p["initialization"]["first_update_rng"])
        require(len(updates) == ENDPOINT * STEPS and all(
            int(row["step"]) == i + 1 and int(row["epoch"]) == i // STEPS + 1
            and row["rng_before_sha256"] == (rng if i == 0 else updates[i-1]["rng_after_sha256"])
            and digest(row["rng_after_sha256"])
            and int(row["valid_targets"]) == tape["train"][row["epoch"]][i % STEPS]["valid_targets"]
            for i, row in enumerate(updates)), "seed100 P update RNG/target tape differs")
        diagnostic = [r for r in table("diagnostic_samples") if r["arm"] == PRODUCT]
        fixed = json.loads(diagnostic[0]["utterance_ids_json"])
        require([int(r["epoch"]) for r in diagnostic] == list(range(ENDPOINT + 1))
                and len(fixed) == 1 and len(fixed[0]) == 39
                and all(json.loads(r["utterance_ids_json"]) == fixed for r in diagnostic),
                "seed100 P fixed diagnostic mismatch")
        predictions = table("predictions")
        dev = entries([prediction(r) for r in predictions if r["arm"] == PRODUCT and r["endpoint"] == "Best"])
        require(len(dev) == len({r[0] for r in dev}) == 980
                and _population_digest(dev) == inherited["population_sha256"] == protocol["population_sha256"],
                "seed100 labeled Dev mismatch")
        references = {}
        f0 = record("f0_identity")["100"]
        require(f0["status"] == "CERTIFIED" and f0["tape_match"] is True
                and digest(f0["best_sha256"]) and stripped_pairing(f0["pairing"]) == pairing,
                "seed100 F0 identity or sampling differs")
        f0_predictions = table("f0_reference_predictions")
        endpoints = table("overall_metrics") + [{**r, "arm": F0} for r in table("f0_reference_metrics")]
        trajectory = table("trajectory") + [{**r, "arm": F0, "population": "Dev"}
                                            for r in table("f0_reference_trajectory")]
        for arm in (PRODUCT, ADDITIVE, F0):
            rows = [{"epoch": int(r["epoch"]), "population": r["population"],
                     **{key: float(r[key]) for key in METRICS}} for r in trajectory if r["arm"] == arm]
            dev_rows = [r for r in rows if r["population"] == "Dev"]
            require([r["epoch"] for r in dev_rows] == list(range(1, ENDPOINT + 1))
                    and all(isfinite(r[key]) for r in rows for key in METRICS), f"{arm}: invalid epoch grid")
            selected = min(dev_rows, key=lambda r: (-r["weighted_f1"], r["loss"], r["epoch"]))["epoch"]
            refs = {"trajectory": rows}
            for label, epoch in (("Best", selected), ("E30", ENDPOINT)):
                records = [r for r in endpoints if r["arm"] == arm and r["endpoint"] == label]
                if arm == F0 and label == "E30" and not records:
                    records = [dev_rows[-1]]
                score, = records
                require(int(score["epoch"]) == epoch and all(
                    float(score[k]) == dev_rows[epoch-1][k] for k in METRICS), f"{arm} {label}: historical selector differs")
                refs[label] = {"epoch": epoch, "metrics": {k: float(score[k]) for k in METRICS}}
                observed = [prediction(r) for r in (f0_predictions if arm == F0 else predictions)
                            if r["arm"] == arm and r["endpoint"] == label]
                if arm != F0 or observed:
                    report, _, _, _ = _endpoint(observed, dev, float(score["loss"]))
                    require(all(report["metrics"][k] == float(score[k]) for k in METRICS),
                            f"{arm} {label}: scores do not reproduce")
                    refs[label].update(report, predictions=observed)
            references[arm] = refs
        b0 = table("b0_descriptive")
        require({r["endpoint"] for r in b0} == {"Best", "E30"}, "descriptive B0 endpoints missing")
        resources = [r for r in table("resource_identity") if r["arm"] == PRODUCT]
        require(len(resources) == 1 and (int(resources[0]["parameters"]), int(resources[0]["deployment_parameters"]))
                == PARAMETERS[PRODUCT] and int(resources[0]["optimizer_updates"]) == ENDPOINT * STEPS,
                "seed100 P parameter or update identity differs")
    require(sha256_file(path) == expected_sha, "paired archive changed while reading")
    receipt = {"status": "CERTIFIED_SEED100_PAIRED_MEMBERS", "archive_sha256": expected_sha,
               "source_policy": frozen, "sampler_sha256": json_identity(tape), "first_training_rng_sha256": rng,
               "dev_population_sha256": _population_digest(dev), "fixed_ids_sha256": json_identity(fixed),
               "p_initialization_sha256": p["initialization"]["all_sha256"], "f0_best_sha256": f0["best_sha256"],
               "f0_e30_predictions": "UNAVAILABLE" if "predictions" not in references[F0]["E30"] else "PRESENT"}
    return {"receipt": receipt, "dev": dev, "pairing": pairing, "tape": tape, "p": p, "fixed": fixed,
            "references": references, "b0": b0, "data_identity": state["identity"]["data_identity"],
            "projection": state["identity"]["projection"], "inherited": inherited,
            "rng_chain": [[r["rng_before_sha256"], r["rng_after_sha256"], json.loads(r["dropout_json"])] for r in updates]}


def certify_original(path, paired):
    """Use the original seed100 source, preflight, order and F0 literal bridge."""
    path = Path(path)
    require(sha256_file(path) == DESIGN_SHA, "original seed100 SHA differs")
    with tarfile.open(path, "r:gz") as archive:
        index = members(archive)

        def raw(n):
            return archive.extractfile(index[n]).read()

        state, preflight, protocol, ids, tape = map(lambda n: json.loads(raw(n + ".json")),
            ("batch_state", "preflight", "analysis_protocol", "run_identity", "sampler_tape"))
        identity = state["identity"]
        for record in (identity, state, preflight, protocol):
            validate_hold(record)
        inherited = paired["inherited"]
        require(state["mode"] == "formal" and state["task"] == ORIGINAL_TASK
                and state["batch_id"] == preflight["batch_id"] == DESIGN_BATCH
                and state["epochs"] == protocol["epochs"] == ENDPOINT
                and identity["git_head"] == preflight["git_head"] == BASE_HEAD
                and state["identity_sha256"] == preflight["identity_sha256"] == json_identity(identity)
                == inherited["identity_sha256"] and sha256(raw("preflight.json")).hexdigest() == DESIGN_PREFLIGHT_SHA
                and preflight["status"] == "PASS" and preflight["optimizer_updates"] == 0
                and identity["recipe"] == load_recipe() and identity["data_identity"] == paired["data_identity"]
                and ids[PRODUCT] == paired["p"] and ids[PRODUCT]["initialization"] == preflight["initialization"][PRODUCT]
                and tape == paired["tape"] and protocol["population_sha256"] == _population_digest(paired["dev"]),
                "original P recipe, preflight, population, initialization or order differs")
        require(verify_e1_sources(identity["files_sha256"]) == inherited["sources"],
                "original P source closure differs")
        d0 = [prediction(r) for r in csv_rows(raw("tables/predictions.csv"))
              if r["arm"] == F0 and r["endpoint"] == "Best"]
        require(entries(d0) == paired["dev"], "original F0 bridge population differs")
        certificate = identity["history_certificate"]
        best_path = f"{FUSION_GROUP}/runs/tav_track_fusion_final_f0_s100/checkpoints/best_model.pt"
        require(certificate["baseline_checkpoints"][best_path] == paired["receipt"]["f0_best_sha256"],
                "original F0 bridge checkpoint differs")
    require(sha256_file(path) == DESIGN_SHA, "original seed100 archive changed while reading")
    return {"certificate": inherited, "entries": paired["dev"], "data_identity": paired["data_identity"],
            "environment": certificate["historical_environment"],
            "math_environment": certificate["historical_process_diagnostics"]["math_environment"],
            "f0_bridge": {"predictions": d0, "best_sha256": paired["receipt"]["f0_best_sha256"],
                          "pairing": paired["pairing"]}}


def certify_f0_seed100(path, original, *, runs_root):
    """Call the frozen per-run Fusion verifier for the one reused seed."""
    require(sha256_file(path) == FUSION_SHA, "Fusion outer SHA differs")
    subprocess.run(["git", "cat-file", "-e", FUSION_HEAD + "^{commit}"], cwd=ROOT, check=True)
    with tarfile.open(path, "r:gz") as archive:
        index = members(archive)
        suffix = f"/00_raw/{FUSION_GROUP}/"
        root, = {name.split(suffix)[0] for name in index if suffix in name}

        def read(name):
            return archive.extractfile(index[root + suffix + name]).read()

        master = json.loads(read(f"manifests/batches/{FUSION_BATCH}/fusion_final_5seed_run_manifest.json"))
        analysis_prefix = f"analysis/batches/{FUSION_BATCH}/"
        manifest = json.loads(read(analysis_prefix + "analysis_bundle_manifest.json"))
        for record in (master, manifest):
            validate_hold(record, legacy=True)
        require(master["batch_id"] == manifest["batch_id"] == FUSION_BATCH
                and master["git_head"] == manifest["git_head"] == FUSION_HEAD
                and master["protocol"] == manifest["protocol"] == FUSION_PROTOCOL
                and master["synthetic_only"] is False and manifest["synthetic_only"] is False
                and master["data_identity"] == manifest["data_identity"] == original["data_identity"]
                and master["paired_train_dev_batches"] is True and master["paired_shared_initialization"] is True,
                "historical Fusion master provenance differs")

        def analysis(name):
            raw = read(analysis_prefix + name)
            require(sha256(raw).hexdigest() == manifest["files_sha256"][name], f"Fusion member SHA differs: {name}")
            return raw

        result = f0_run(SEED, read, analysis, master, original, runs_root)
    require(sha256_file(path) == FUSION_SHA, "Fusion archive changed while reading")
    return result
