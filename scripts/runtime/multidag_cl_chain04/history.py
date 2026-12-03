"""Read the two registered DESIGN_003 archives and the approved Dev projection."""

import csv
from collections import defaultdict
import json
from math import ulp
from pathlib import Path
import tarfile
from types import SimpleNamespace

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.deep_integrated_003_multiseed_analysis import verify as verify_paired
from scripts.analysis.models.multidag_cl.e1_analysis import _endpoint
from scripts.analysis.models.multidag_cl.post_ph.internal_protocol import metadata as turn_metadata
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import (
    ASSET, MODEL_MANIFEST, PROJECTION_MANIFEST, SPLITS, load_projected_train_dev,
    validate_hold, validate_population,
)
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import (
    certify_seed100, csv_rows, entries, members, prediction, verify_order,
)
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_e1_sources
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import (
    BATCH_ID, SEEDS, SEED100_ARCHIVE, job_key, recipe,
)
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import ValidationCheckpointSelector
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file

from .checks import certify_weights, load_verified, new_model


ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs/research/merc_chain04"
PAIRED_ARCHIVE = f"outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/{BATCH_ID}.tar.gz"
PROJECTION = ROOT.parent / "data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1"
ARCHIVES = {
    SEED100_ARCHIVE: "7b14f99c2df24d01af93904734c886ad48ede48c7d207149e9c0ff4245791a76",
    PAIRED_ARCHIVE: "e59344e5e30c88113a078e7c947a4d49d6137a97b20e867948dcb8d1a0938931",
}
PROJECTION_HASHES = {
    ASSET: "a9f23d0fb2b59abf156222a93e29896a203cf4948908ec3bbbb99cf37744c466",
    MODEL_MANIFEST: "9a474e94539154ba4ed72a17b6815c07b9e7b5c12605d71a5e63900744366c43",
}
ORDER = "d0956463425ee8c455291b17f0ab2ca6a1d2d5000cc4941dbfef7cc685e05ae5"
FILENAMES = ("best_model.pt", "deploy_state_dict.pt", "last_model.pt")


def require(value, message):
    if not value:
        raise ValueError(message)


def ledger():
    indexed = {s: {} for s in SEEDS}
    with (DOCS / "HISTORICAL_WEIGHTS.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            seed, name = int(row["seed"]), row["filename"]
            path, digest = Path(row["path"]), row["sha256"]
            require(seed in SEEDS and name in FILENAMES and name not in indexed[seed]
                    and path.parts[0] == "outputs" and not path.is_absolute()
                    and ".." not in path.parts and path.name == name and len(digest) == 64,
                    "invalid historical weights ledger")
            indexed[seed][name] = row
    require(all(set(rows) == set(FILENAMES) for rows in indexed.values()), "historical weights ledger incomplete")
    return indexed


def _checked(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"registered asset unavailable: {path}")
    received = sha256_file(path)
    require(received == expected, f"registered asset SHA256 differs: {path}")
    return {"sha256": received, "bytes": path.stat().st_size}


def _paired_diagnostic(path, tables):
    try:
        return verify_paired(path)
    except ValueError as exc:
        if str(exc) != "archive endpoint metrics fail recomputation":
            raise
        # The frozen verifier has already checked the complete member inventory,
        # selector grid, run bindings and tapes. Audit its platform-sensitive equality.
        grouped = defaultdict(list)
        for row in tables["predictions"]:
            grouped[row["seed"], row["arm"], row["endpoint"]].append(prediction(row))
        differences = []
        for row in tables["overall_metrics"]:
            key = row["seed"], row["arm"], row["endpoint"]
            predicted = grouped[key]
            report, extra, *_ = _endpoint(predicted, entries(predicted), float(row["loss"]))
            for name, value in {**report["metrics"], **extra}.items():
                expected = float(row[name])
                if expected != value:
                    differences.append({"endpoint": list(key), "metric": name, "archived": expected,
                                        "recomputed": value, "abs": abs(expected - value)})
        require(len(differences) == 1 and differences[0]["endpoint"] == ["100", PRODUCT, "Best"]
                and differences[0]["metric"] == "brier"
                and differences[0]["abs"] <= ulp(differences[0]["archived"]),
                f"unexplained differences in archived endpoint table: {differences}")
        return {"status": "ARCHIVAL_BRIER_ONE_ULP", "original_failure": str(exc),
                "differences": differences, "mode": "formal", "batch_id": BATCH_ID}


def archive_evidence(seed100_archive, paired_archive):
    paths = (Path(seed100_archive), Path(paired_archive))
    archive_ids = {name: _checked(path, ARCHIVES[name])
                   for name, path in zip(ARCHIVES, paths)}
    weights = ledger()
    seed100 = certify_seed100(paths[0])
    with tarfile.open(paths[1], "r:gz") as package:
        index = members(package)

        def raw(name):
            return package.extractfile(index[name]).read()

        state = json.loads(raw("batch_state.json"))
        identity = state["identity"]
        identities = json.loads(raw("run_identity.json"))
        tapes = json.loads(raw("sampler_tapes.json"))
        protocol = json.loads(raw("analysis_protocol.json"))
        preflight = json.loads(raw("preflight.json"))
        tables = {name: csv_rows(raw(f"tables/{name}.csv")) for name in
                  ("predictions", "overall_metrics", "trajectory", "checkpoint_identity", "optimizer_steps")}
    paired = _paired_diagnostic(paths[1], tables)
    require(state["mode"] == paired["mode"] == "formal" and state["batch_id"] == paired["batch_id"] == BATCH_ID
            and identity["recipe"] == recipe() and identity["data_identity"] == seed100["data_identity"]
            and identity["seed100_history"] == seed100["certificate"]
            and protocol["population_sha256"] == seed100["certificate"]["population_sha256"]
            and tapes["100"] == seed100["tape"] and identity["projection"]["sha256"] == PROJECTION_HASHES,
            "paired recipe, seed100 reuse, projection or sampler identity differs")
    source = SimpleNamespace(manifest={"data_identity": seed100["data_identity"],
                                      "batch_pairing": seed100["ids"][PRODUCT]["batch_pairing"]},
                             population=tuple(seed100["entries"]))
    population = source.manifest["batch_pairing"]["population"]
    paired_sources = verify_e1_sources(identity["files_sha256"])
    runs = {}
    for seed in SEEDS:
        record = identities[job_key(seed, PRODUCT)]
        original_checksums = {name: row["sha256"] for name, row in weights[seed].items()}
        require(record["checkpoints"] == original_checksums, f"seed {seed} archived checkpoint hashes differ")
        verify_order(record["batch_pairing"], reference_population=population, tape=tapes[str(seed)])

        def rows(name, **scope):
            return [r for r in tables[name] if r["seed"] == str(seed) and r["arm"] == PRODUCT
                    and all(r[k] == str(v) for k, v in scope.items())]

        require({r["checkpoint"]: r["sha256"] for r in rows("checkpoint_identity")} == original_checksums,
                f"seed {seed} checkpoint table differs")
        for row in rows("checkpoint_identity"):
            require(row["path"].replace("\\", "/").endswith(weights[seed][row["checkpoint"]]["path"]),
                    f"seed {seed} checkpoint registration path differs")
        best, = rows("overall_metrics", endpoint="Best")
        predicted = [prediction(row) for row in rows("predictions", endpoint="Best")]
        require([(r["utterance_id"], r["dialogue_id"], r["true_label"]) for r in predicted] == seed100["entries"],
                f"seed {seed} Best prediction population differs")
        if seed == 100:
            originals = [prediction(r) for r in seed100["tables"]["predictions"]
                         if r["arm"] == PRODUCT and r["endpoint"] == "Best"]
            require(record == seed100["ids"][PRODUCT] and predicted == originals,
                    "seed100 original and paired reuse are different")
        runs[seed] = {"identity": record, "best": best, "predictions": predicted,
                      "curve": rows("trajectory"), "weights": weights[seed],
                      "tape_sha256": json_identity(tapes[str(seed)]),
                      "archived_update_rows_sha256": json_identity(rows("optimizer_steps")),
                      "git_head": seed100["certificate"]["head"] if seed == 100 else identity["git_head"]}
    for expected_name, path in zip(ARCHIVES, paths):
        _checked(path, ARCHIVES[expected_name])
    return source, tapes, runs, {
        "archives": archive_ids, "archived_population": population, "paired_verifier": paired,
        "seed100_reuse": True, "paired_source_identity": paired_sources,
        "seed100_source_identity": seed100["certificate"]["sources"],
        "historical_environment": {"100": seed100["environment"], "paired": identity["environment"]},
        "paired_preflight_identity_sha256": preflight["identity_sha256"],
        "history_sources": {"100": SEED100_ARCHIVE, "paired": PAIRED_ARCHIVE,
                            "predictions": "tables/predictions.csv", "curves": "tables/trajectory.csv"},
    }


def protocol_a_actor_overlap(datasets):
    """Authenticate actual turn speakers, not the dialogue filename's F/M prefix."""
    require(set(datasets) == set(SPLITS), "expected Train/Dev actor views only")
    actors = {}
    for split, dataset in datasets.items():
        actors[split] = set()
        for row in dataset.rows.values():
            if row["split"] != split:
                continue
            turn = turn_metadata(row["utterance_id"], row["dialogue_id"])
            require(turn["speaker"] == row["speaker"], "Protocol A turn speaker differs")
            actors[split].add(turn["speaker_id"])
    expected = {"Ses04F", "Ses04M"}
    overlap = actors["train"] & actors["dev"]
    require(actors["dev"] == expected and overlap == expected,
            f"Protocol A actor overlap differs: train={sorted(actors['train'])}, "
            f"dev={sorted(actors['dev'])}, overlap={sorted(overlap)}")
    return sorted(overlap)


def historical_inputs(seed100_archive, paired_archive, projection):
    projection = Path(projection)
    require(projection.resolve() == PROJECTION.resolve(), "expected the registered Train/Dev projection")
    source, tapes, runs, report = archive_evidence(seed100_archive, paired_archive)
    for run in runs.values():
        for row in run["weights"].values():
            row.update(_checked(ROOT / row["path"], row["sha256"]))
    for name, digest in PROJECTION_HASHES.items():
        _checked(projection / name, digest)
    provenance = projection / PROJECTION_MANIFEST
    before = sha256_file(provenance)
    metadata = json.loads(provenance.read_text(encoding="utf-8"))
    require(metadata["sha256"] == PROJECTION_HASHES and metadata["row_order_identity_sha256"] == ORDER,
            "projection digest or row order differs")
    datasets, data_identity = load_projected_train_dev(projection, source)
    population = validate_population(datasets, source, splits=SPLITS)
    overlap = protocol_a_actor_overlap(datasets)
    report.update(projection=data_identity, population=population, actor_overlap=overlap,
                  projection_provenance=_checked(provenance, before))
    return datasets["dev"], tapes, runs, report


def reload_best(seed, run, device):
    weights = run["weights"]
    best, deploy = [load_verified(ROOT / weights[name]["path"], weights[name]["sha256"])
                    for name in FILENAMES[:2]]
    validate_hold(best)
    epoch = int(run["best"]["epoch"])
    previous = run["identity"]
    pairing = previous["batch_pairing"]
    checkpoint_pairing = {**pairing, "train": {key: row for key, row in pairing["train"].items()
                                              if int(key) <= epoch}}
    require(best["epoch_complete"] is True and best["epoch"] == epoch
            and best["git_head"] == run["git_head"] and best["initialization"] == previous["initialization"]
            and best["experiment"] == previous["experiment"] and best["synthetic_only"] is False
            and best["model_identity"] == new_model(seed).get_extra_state()
            and best["batch_pairing"] == checkpoint_pairing
            and set(best["rng_state"]).issuperset({"python", "numpy", "torch", "cuda"})
            and isinstance(best["rng_state"]["torch"], torch.Tensor)
            and best["global_step"] == best["optimizer_steps"] == 7 * epoch,
            f"seed {seed} Best identity, sampler, RNG or update position differs")
    selector = ValidationCheckpointSelector()
    for row in best["history"]:
        selector.update(epoch=row["epoch"], val_weighted_f1=row["dev"]["weighted_f1"],
                        val_loss=row["dev"]["loss"], global_step=row["epoch"] * 7)
    require([r["epoch"] for r in best["history"]] == list(range(1, epoch + 1))
            and selector.state_dict() == best["selector"] and selector.best.epoch == epoch
            and selector.best.val_weighted_f1 == float(run["best"]["weighted_f1"])
            and selector.best.val_loss == float(run["best"]["loss"]),
            f"seed {seed} registered Best selection differs")
    dense, adapter, certificate = certify_weights(seed, best, deploy, device)
    return dense, adapter, {**certificate, "files": weights, "best_epoch": epoch,
                            "selector": best["selector"], "tape_sha256": run["tape_sha256"]}
