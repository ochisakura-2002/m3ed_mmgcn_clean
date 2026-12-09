"""Reuse the frozen original and paired seed100 archive validators."""

from dataclasses import dataclass
from pathlib import Path
import tarfile

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_design003_p2.history import (
    DESIGN_SHA, PAIRED_SHA, certify_original, optional_asset, read_paired,
)
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members, prediction
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.run_merc_design005_cie import P_DIGESTS, P_TAPE

from .spec import UPDATES


class ReferenceError(ValueError):
    status = "IDENTITY_MISMATCH"


class UnsupportedReference(ReferenceError):
    status = "UNSUPPORTED_SCHEMA"


@dataclass(frozen=True)
class Reference:
    receipt: dict
    paired: dict
    original: dict


def load_reference(paired_path, original_path):
    """Return an availability receipt or a fully checked P reference. Never fit V1."""
    try:
        assets = {key: optional_asset(Path(path), digest) for key, path, digest in (
            ("paired", paired_path, PAIRED_SHA), ("original", original_path, DESIGN_SHA))}
    except ValueError as error:
        raise ReferenceError(str(error)) from error
    if any(asset["status"] == "ASSET_UNAVAILABLE" for asset in assets.values()):
        return {"status": "ASSET_UNAVAILABLE", "assets": assets}, None
    try:
        paired = read_paired(paired_path)
        original = certify_original(original_path, paired)
        initialization = paired["p"]["initialization"]
        best = paired["references"][PRODUCT]["Best"]
        if (any(initialization[key] != expected for key, expected in P_DIGESTS.items())
                or paired["receipt"]["sampler_sha256"] != P_TAPE or len(paired["rng_chain"]) != UPDATES
                or best["epoch"] != 11 or len(best["predictions"]) != 980
                or sum(row["true_label"] == row["predicted_label"] for row in best["predictions"]) != 695):
            raise ReferenceError("frozen P seed100 initialization, tape, budget or Best differs")
        with tarfile.open(original_path, "r:gz") as archive:
            index = members(archive)
            rows = csv_rows(archive.extractfile(index["tables/predictions.csv"]).read())
            for endpoint in ("Best", "E30"):
                recorded = [prediction(row) for row in rows if row["arm"] == PRODUCT and row["endpoint"] == endpoint]
                if recorded != paired["references"][PRODUCT][endpoint]["predictions"]:
                    raise ReferenceError(f"original and reused P {endpoint} predictions differ")
        if sha256_file(original_path) != DESIGN_SHA:
            raise ReferenceError("original P archive changed while comparing prediction rows")
    except (KeyError, TypeError, tarfile.ReadError) as error:
        raise UnsupportedReference(f"unsupported V1 archive structure: {error}") from error
    except ValueError as error:
        raise ReferenceError(str(error)) from error
    receipt = {"status": "CERTIFIED", "assets": assets, "seed": 100, "best_epoch": best["epoch"],
               "best_metrics": best["metrics"], "prediction_count": len(best["predictions"]),
               "identity": paired["receipt"]}
    return receipt, Reference(receipt, paired, original)
