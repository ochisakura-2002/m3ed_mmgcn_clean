"""A006 R1. External anchors plus fresh native certification, never a substitute Astra ZIP."""

from io import BytesIO
from pathlib import Path
import tarfile
from zipfile import ZipFile, ZipInfo

import numpy as np

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_protocol_a import encode, vector
from scripts.runtime.multidag_cl_chain04.history import ARCHIVES, ledger
from scripts.runtime.multidag_cl_co_design.history import INPUT_SHA, SEEDS, validate_certificate
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import csv_rows, members
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import ROOT
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import historical_inputs
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest, exact, members as zip_members
from scripts.runtime.multidag_cl_v2_r01_r.spec import PROJECTION, PROJECTION_HASHES
from scripts.workflows.benchmarks.run_merc_co_design import check_archive_maps

PARENT = "91ca6c503a89762d80287b6f96f0edbaf18572a8"
TREE = "e4bf27e853123d9240552fd06a58d5051d6856ca"
FIX = "bca8fb1e9776a5e6b148230672ee9b9fd327735573ed0af136f122a15d4767cc"
DUAL = "0c6a6a99b4e6c6fdcf9d1812c517bfc08a54492d02c28c47f101a62041865ee1"
PREFLIGHT = {
    "A006-A": "b722d69afd70da00d2e7c4d997b3423c61785b094aeaaf4b83acfe0a5de3046d",
    "A006-B": "83eaf4e2b428d7f8b9cf9bc2233ffe27dd966be4045074032f5aacbc267f8498",
    "C004": "e3f7dc30a310dd42d82c177a47e2cfdf3cc6e2b245966880469e56ea14afa915",
    "C005": "6e1e30c7856ef40f8ad704df58b4ad3e26e30f296bf2e77152a1c72309d315eb",
}
BASELINE = "bca6abd98e8edf734da9ff002a6e29a515d8d0dd95fc871d142b97fb3e09dd67"
REFERENCE = "53065569e51369b039a0520ae5f9315291137e82695d8cd9a2cac5ef8d22b385"
TAPE = "06ae2513a530d48bd94f5bd55bf17a1ebfaa979bac604bb5fec0b8be6b9039d8"
MAPS = {
    "tapes": "c4e3bf7925e4a8f037fe37c42e1c1cebffd5a20d47ffb5054d280ac3f81a621c",
    "rng_chains": "4fc765c1cf1dec1e55c15b70cb79aab9e38404ea104139bd65b303c3acf2f25c",
    "weight_certificates": "3dfa8762aca5a336b3a0790978c4775213f3f3284a54d6a5110a9e370019e1a9",
}
R1 = Path("evidence/merc_history/MERC-A006-HISTORICAL-EVIDENCE-R1.zip")
NAMES = {"FIX01_INPUT.zip", "baseline.json", "certificate.json", "receipt.json", "SHA256SUMS"}


def compare(label, actual, expected):
    """Keep native JSON semantics, report differing paths without dumping predictions."""
    if json_identity(actual) == json_identity(expected):
        return
    paths = []

    def walk(key, left, right):
        if len(paths) >= 32 or json_identity(left) == json_identity(right):
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for k in sorted(left.keys() | right.keys(), key=str):
                if k in left and k in right:
                    walk(f"{key}.{k}", left[k], right[k])
                elif len(paths) < 32:
                    paths.append(f"{key}.{k} missing on one side")
        elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if len(left) != len(right):
                paths.append(f"{key}.length {len(left)} != {len(right)}")
            for i, (a, b) in enumerate(zip(left, right)):
                walk(f"{key}[{i}]", a, b)
        else:
            paths.append(f"{key} {json_identity(left)} != {json_identity(right)}")
    walk(label, actual, expected)
    raise ValueError(f"{label} mismatch (first 32 paths): {paths}")


def inventory(files, manifest, count):
    lines = files[manifest].decode("utf-8-sig").splitlines()
    checks = {}
    for line in lines:
        value, name = line.split(maxsplit=1)
        checks[name.lstrip("*")] = value
    if len(lines) != count or len(checks) != count or len(files) != count + 1:
        raise ValueError("incomplete or repeated source inventory")
    compare(manifest, {n: digest(b) for n, b in files.items() if n != manifest}, checks)


def check_anchor(name, pre, state, baseline):
    exact(digest(pre), PREFLIGHT[name])
    exact(digest(baseline), BASELINE)
    q, s = decode(pre), decode(state)
    validate_hold(s)
    validate_hold(q)
    if (q["status"] != "PASS" or q["scope"] != "formal" or q["optimizer_updates"] != 0
            or q["baseline_sha256"] != BASELINE or s["preflight_sha256"] != PREFLIGHT[name]
            or s["arm"] != q["arm"] or s["batch_id"] != q["batch_id"]):
        raise ValueError(f"{name} qualification is not bound to the original state")
    h = q["history"]
    compare(name + ".maps", h["evidence_digests"], MAPS)
    exact(json_identity(h["weight_certificates"]), MAPS["weight_certificates"])
    exact(h["v1_analysis_reference_sha256"], REFERENCE)
    exact(json_identity(q["tape"]), TAPE)
    compare("projection", h["structure"]["projection_sha256"], PROJECTION_HASHES)
    if name.startswith("A006"):
        if (q["arm"] != name or q["head"] != PARENT or q["tree"] != TREE or q["synthetic_only"] is not False
                or not q["batch_id"].endswith("_01") or s["status"] != "PREFLIGHT_PASS"
                or q["training_authorized"] is not False or "V100" not in h["environment"]["gpu"]):
            raise ValueError("wrong A006 historical identity")
        exact(h["astra_input_sha256"], INPUT_SHA)
    elif s["status"] != "ANALYZED" or s["optimizer_updates"] != 210:
        raise ValueError("wrong historical endpoint")
    return q


def anchors(raw):
    exact(digest(raw), FIX)
    with ZipFile(BytesIO(raw)) as z:
        files = {name: z.read(name) for name in z.namelist()}
    inventory(files, "SHA256SUMS", 22)
    dual = files["evidence/MERC-A006-DUAL-PREFLIGHT_20261216_FINAL.fBOJAp.tar.gz"]
    exact(digest(dual), DUAL)
    with tarfile.open(fileobj=BytesIO(dual), mode="r:gz") as t:
        data = {n: t.extractfile(m).read() for n, m in members(t).items()}
    manifest, = [n for n in data if n.endswith("/SHA256SUMS")]
    inventory(data, manifest, 15)
    records = {}
    index = decode(files["evidence/EVIDENCE_INDEX.json"])
    for name in PREFLIGHT:
        if name.startswith("A006"):
            arm = name[-1].lower()
            prefix = (f"outputs/20261216/merc_a006_{arm}_sol_001/manifests/batches/"
                      f"a006_{arm}_sol_001_seed100_01/")
            part = {n[len(prefix):]: v for n, v in data.items() if n.startswith(prefix)}
            state = part["state.json"]
        else:
            part = {}
            for key, row in index[name]["excerpts"].items():
                part[key] = files[row["path"]]
                exact(digest(part[key]), row["sha256"])
            state = part["TASK_STATE.json"]
            checks = {line[66:]: line[:64] for line in part["SHA256SUMS"].decode().splitlines()}
            for key in ("preflight.json", "baseline.json", "TASK_STATE.json"):
                exact(digest(part[key]), checks[key])
        records[name] = check_anchor(name, part["preflight.json"], state, part["baseline.json"])
    compare("A/B.history", records["A006-A"]["history"], records["A006-B"]["history"])
    return records, decode(part["baseline.json"]), index


def rebuild_baseline(native, anchored):
    # The two training archives never supplied the F1 00 view. Preserve its exact
    # independently authenticated bytes. Rebuild every other field from DESIGN_003.
    exact(digest(encode(anchored)), BASELINE)
    local = anchored["Best"]["local_logits"]
    reference = dict(anchored, Best={k: v for k, v in anchored["Best"].items() if k != "local_logits"})
    compare("V1.reference", native, reference)
    exact(json_identity(native), REFERENCE)
    ids, labels, picked, full, _, _ = vector(native["Best"]["predictions"])
    view = np.asarray(local)
    if (len(ids) != 980 or vector(native["E30"]["predictions"])[0] != ids or view.shape != full.shape
            or not np.isfinite(view).all() or int((view.argmax(1) == labels).sum()) != 664
            or int((picked == labels).sum()) != 695):
        raise ValueError("V1 Best local/full or ordered population differs")
    rebuilt = dict(native, Best=dict(native["Best"], local_logits=local))
    exact(digest(encode(rebuilt)), BASELINE)
    return rebuilt


def archive_maps(path, ref):
    with tarfile.open(path, "r:gz") as t:
        index = members(t)
        tapes = decode(t.extractfile(index["sampler_tapes.json"]).read())
        updates = csv_rows(t.extractfile(index["tables/optimizer_steps.csv"]).read())
    if set(tapes) != SEEDS:
        raise ValueError("wrong tape seed population")
    chains = {}
    for seed in sorted(SEEDS):
        rows = [r for r in updates if r["seed"] == seed and r["arm"] == PRODUCT]
        chain = [[r["rng_before_sha256"], r["rng_after_sha256"], decode(r["dropout_json"])] for r in rows]
        if ([int(r["step"]) for r in rows] != list(range(1, 211))
                or any(a[1] != b[0] for a, b in zip(chain, chain[1:]))):
            raise ValueError(f"RNG chronology differs for {seed}")
        chains[seed] = json_identity(chain)
    compare("seed100.tape", tapes["100"], ref.paired["tape"])
    exact(chains["100"], json_identity(ref.paired["rng_chain"]))
    return {k: json_identity(v) for k, v in tapes.items()}, chains


def verify_assets(args, history):
    if (args.projection_dir.resolve() != PROJECTION.resolve()
            or [args.original_archive.as_posix(), args.paired_archive.as_posix()] != list(ARCHIVES)):
        raise ValueError("unregistered historical asset paths")
    registered = {str(s): rows for s, rows in ledger().items()}
    expected = {s: c["files"] for s, c in history["weight_certificates"].items()}
    compare("weights.ledger", registered, expected)
    assets = {**ARCHIVES, **{str(PROJECTION / n): h for n, h in PROJECTION_HASHES.items()},
              **{r["path"]: r["sha256"] for rows in expected.values() for r in rows.values()}}
    for name, value in assets.items():
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(f"BLOCKED: missing certified asset {path}")
        compare(name, sha256_file(path), value)


def validate_live(live, old, tapes, chains):
    for key in ("projection", "population", "structure", "history", "v1_analysis_reference_sha256",
                "five_seed_archive", "weight_certificates"):
        compare("history." + key, live[key], old[key])
    certificate = {"archives": live["five_seed_archive"]["archives"], "tapes": tapes, "rng_chains": chains,
                   "weight_certificates": live["weight_certificates"]}
    compare("evidence_digests", validate_certificate(certificate), MAPS)
    return certificate


def envelope(parts):
    out = BytesIO()
    sums = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(parts.items())).encode()
    with ZipFile(out, "w") as z:
        for name, raw in sorted(dict(parts, SHA256SUMS=sums).items()):
            z.writestr(ZipInfo(name), raw)
    return out.getvalue()


def unpack(raw, trusted):
    files = zip_members(raw, trusted, NAMES)
    inventory(files, "SHA256SUMS", 4)
    exact(digest(files["FIX01_INPUT.zip"]), FIX)
    exact(digest(files["baseline.json"]), BASELINE)
    return files


def certify(args, source, checkpoint):
    """Recompute the entire deterministic package on build, preflight AND bind."""
    build = args.action == "rebuild-history"
    if build:
        original = args.fix_input.read_bytes()
    else:
        raw = args.historical_evidence.read_bytes()
        original = unpack(raw, args.evidence_sha256)["FIX01_INPUT.zip"]
    records, anchored, index = anchors(original)
    old = records["A006-A"]["history"]
    verify_assets(args, old)
    checkpoint("external_anchors_and_asset_bytes")
    # Native False omits weights. R1 always requires the stronger call, also on bind.
    data, ref, live = historical_inputs(args, verify_weights=True)
    checkpoint("historical_inputs_true")
    baseline = rebuild_baseline(ref.paired["references"][PRODUCT], anchored)
    cert = validate_live(live, old, *archive_maps(args.paired_archive, ref))
    check_archive_maps(args.paired_archive, cert)
    verify_assets(args, old)
    checkpoint("archive_maps_and_weights")
    receipt = {**HOLD, "schema": "merc_a006_r1", "kind": "reconstructed historical evidence",
               "origin_missing": True, "original_astra_sha256_provenance_only": INPUT_SHA,
               "unrecovered": ["original container, inventory and CRC", "08_BAL/descriptor.json",
                               "06_AHR/reference/v1_reference.json", "06_AHR/F1/F1_VIEWS.json",
                               "06_AHR/F1/F1_SUMMARY.json", "other unknown members"],
               "generator": Path(__file__).resolve().relative_to(ROOT).as_posix(),
               "generator_sha256": sha256_file(Path(__file__)), "head": source["head"], "tree": source["tree"],
               "fix01_sha256": FIX, "sources": index, "preflights": PREFLIGHT,
               "baseline": BASELINE, "Best.local_logits_source": "four identical baseline.json anchors",
               "maps": MAPS, "reference": REFERENCE, "projection": PROJECTION_HASHES,
               "native_verifier": live["five_seed_archive"]["paired_verifier"], "optimizer_updates": 0}
    expected = envelope({"FIX01_INPUT.zip": original, "baseline.json": encode(baseline),
                         "certificate.json": encode(cert), "receipt.json": encode(receipt)})
    if not build:
        if raw != expected:
            for key in ("baseline.json", "certificate.json", "receipt.json"):
                compare(key, decode(unpack(raw, args.evidence_sha256)[key]),
                        decode(unpack(expected, digest(expected))[key]))
            raise ValueError("R1 bytes differ from native reconstruction")
        exact(sha256_file(args.historical_evidence), args.evidence_sha256)
    live.update(evidence_digests=MAPS, historical_evidence_sha256=digest(expected),
                origin_missing=True, historical_schema="merc_a006_r1")
    return data, ref, live, baseline, records, expected


def publish(raw):
    """Only called after live certification and the final source check. Never replace evidence."""
    sha = digest(raw)
    receipt = decode(unpack(raw, sha)["receipt.json"])
    R1.parent.mkdir(parents=True, exist_ok=True)
    with R1.open("xb") as out:
        out.write(raw)
    exact(sha256_file(R1), sha)
    R1.chmod(0o444)
    with R1.with_suffix(".sha256").open("x", encoding="ascii") as out:
        out.write(f"{sha}  {R1.as_posix()}\n")
    return {"path": R1.as_posix(), "sha256": sha, "receipt": receipt, "training_authorized": False}


def compare_preflight(receipt, previous):
    fields = ("arm", "task", "group", "scope", "seed", "config_sha256", "parameters", "initialization",
              "parameter_sha256_after", "first_shape_signature", "tape", "tape_sha256",
              "baseline_sha256", "threads", "optimizer_updates")
    for k in fields:
        compare(k, receipt[k], previous[k])
    changed = {"head", "tree", "source_sha256", "batch_id", "run_id", "experiment_date"}
    compare("recipe", *[{k: v for k, v in r["configuration"].items() if k not in changed}
                        for r in (receipt, previous)])
    for key in ("first", "largest_padded"):
        for k in ("shape", "targets", "signature", "denominators"):
            compare(f"{key}.{k}", receipt["probes"][key][k], previous["probes"][key][k])
    for key in ("evidence_digests", "structure", "population", "projection", "weight_certificates"):
        compare(key, receipt["history"][key], previous["history"][key])
    if any(receipt[k] == previous[k] for k in ("head", "tree", "batch_id", "run_id")):
        raise ValueError("R1 requires a fresh commit, tree and batch")
