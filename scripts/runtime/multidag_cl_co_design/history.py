"""Read the approved Astra evidence and authenticate its link to native history."""

import re
from zipfile import ZipFile

import numpy as np

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import vector
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, exact

INPUT_SHA = "5d36c7735b03f641b039d95b5d81958427b1b0680a741955abec330647cdcb86"
SEEDS = {"42", "100", "2024", "2026", "3407"}
ARCHIVES = {
    "7b14f99c2df24d01af93904734c886ad48ede48c7d207149e9c0ff4245791a76",
    "e59344e5e30c88113a078e7c947a4d49d6137a97b20e867948dcb8d1a0938931",
}


def validate_certificate(certificate):
    def digest(value):
        return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None

    for name in ("tapes", "rng_chains", "weight_certificates"):
        items = certificate[name]
        if type(items) is not dict or any(type(k) is not str for k in items) or set(items) != SEEDS:
            raise ValueError(f"invalid five-string-seed certificate field {name}")
        if name != "weight_certificates" and not all(digest(value) for value in items.values()):
            raise ValueError(f"invalid {name} digest")
    for seed, item in certificate["weight_certificates"].items():
        if (str(item["seed"]) != seed or item["tape_sha256"] != certificate["tapes"][seed]
                or set(item["files"]) != {"best_model.pt", "last_model.pt", "deploy_state_dict.pt"}
                or any(row["seed"] != seed or row["filename"] != name or not digest(row["sha256"])
                       for name, row in item["files"].items())):
            raise ValueError(f"invalid historical weight certificate for {seed}")
    if {row["sha256"] for row in certificate["archives"].values()} != ARCHIVES:
        raise ValueError("historical archive SHA set differs")
    return {k: json_identity(certificate[k]) for k in ("tapes", "rng_chains", "weight_certificates")}


def load_evidence(path, *, native=None):
    exact(sha256_file(path), INPUT_SHA)
    with ZipFile(path) as package:
        def read(name):
            if package.namelist().count(name) != 1:
                raise ValueError(f"missing or duplicate Astra evidence {name}")
            return decode(package.read(name))

        descriptor = read("08_BAL/descriptor.json")
        reference = read("06_AHR/reference/v1_reference.json")
        views = read("06_AHR/F1/F1_VIEWS.json")
        view_receipt = read("06_AHR/F1/F1_SUMMARY.json")
    exact(sha256_file(path), INPUT_SHA)
    validate_hold(descriptor)
    validate_hold(view_receipt)
    certificate = descriptor["certificate"]
    digests = validate_certificate(certificate)
    exact(view_receipt["V1_best_sha"], certificate["weight_certificates"]["100"]["files"]["best_model.pt"]["sha256"])
    for endpoint in ("Best", "E30"):
        ids, labels, picked, full, _, _ = vector(reference[endpoint]["predictions"])
        if len(ids) != 980:
            raise ValueError("V1 evidence has the wrong Dev population")
        if native is not None:
            other_ids, _, other_picked, other_z, _, _ = vector(native[endpoint]["predictions"])
            if ids != other_ids or not np.array_equal(picked, other_picked) or not np.array_equal(full, other_z):
                raise ValueError("Astra and native V1 endpoint evidence differs")
        if endpoint == "Best":
            ordered = [(did, uid, speaker, pos, label) for did, uid, speaker, pos, label in ids]
            attached = {(did, uid, speaker, pos, label): row["V1"]
                        for row in views for uid, did, pos, speaker, label in (row["identity"],)}
            if len(views) != len(attached) or set(attached) != set(ordered):
                raise ValueError("historical 00/11 population or label identity differs")
            local = np.asarray([attached[key]["00"] for key in ordered])
            full11 = np.asarray([attached[key]["11"] for key in ordered])
            if (local.shape != full.shape or not np.isfinite(local).all() or not np.isfinite(full11).all()
                    or not np.array_equal(full11.argmax(1), picked)
                    or int((local.argmax(1) == labels).sum()) != 664
                    or int((picked == labels).sum()) != 695):
                raise ValueError("historical view evidence does not reproduce the certified V1 decision")
            reference["Best"]["local_logits"] = local.tolist()
    return reference, certificate, digests
