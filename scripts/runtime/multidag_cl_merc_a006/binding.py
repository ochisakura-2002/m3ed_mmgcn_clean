"""Stateless integrity checks for native A006 evidence. No arm imports or training state."""

import hashlib
import json
from math import isclose, isfinite
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH as NATIVE_CONFIG
from scripts.runtime.multidag_cl_e1.runtime import _state_identity
from scripts.runtime.multidag_cl_fusion.runtime import state_digest
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import ROOT
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_merc_c004.runtime import signature
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_v2_ahr.reference import MANIFEST, decode, digest, exact, freeze
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape
from scripts.workflows.benchmarks.run_merc_c004 import (
    CHARTS, CHECKPOINTS, FOLDS, GUARD, RECORDS, RUN_RECORDS, TABLES, git,
)
from scripts.workflows.benchmarks.run_merc_c005 import validate_approval


def verify_parameter_binding(named, groups, *, device, native=()):
    """Require ordered, unaliased FP32 trainable parameters, disjoint from the V1 factory."""
    expected = [id(p) for _, p in named]
    actual = [id(p) for group in groups for p in group["params"]]
    storage = {p.untyped_storage().data_ptr() for _, p in named}
    if (len(groups) != 1 or actual != expected or len(storage) != len(expected)
            or storage.intersection(p.untyped_storage().data_ptr() for p in native)
            or any(not p.requires_grad or p.device != device or p.dtype != torch.float32 for _, p in named)):
        raise ValueError("missing, repeated, borrowed or invalid optimizer parameter")


def verify_adam(named, optimizer, *, expected_groups, steps, device):
    """Check parameter IDs, order, hyperparameters and per-tensor AdamW progress."""
    groups = optimizer["param_groups"]
    slots = optimizer["state"]
    if (set(optimizer) != {"param_groups", "state"} or json_identity(groups) != json_identity(expected_groups)
            or groups[0]["params"] != list(range(len(named)))
            or any(type(k) is not int for k in slots)
            or set(slots) != (set(range(len(named))) if steps else set())):
        raise ValueError("AdamW parameter numbering, state or hyperparameters differ")
    finite = []
    for index, (name, value) in enumerate(named):
        if value.dtype != torch.float32 or value.device != device:
            raise ValueError(f"invalid FP32 parameter {name}")
        finite.append(torch.isfinite(value.detach()).all())
        if not steps:
            continue
        slot = slots[index]
        step = slot["step"]
        if (set(slot) != {"step", "exp_avg", "exp_avg_sq"} or not isinstance(step, torch.Tensor)
                or step.shape != () or step.dtype != torch.float32 or step.device.type != "cpu"
                or step.item() != steps):
            raise ValueError(f"AdamW step mismatch for {name}")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = slot[key]
            if moment.device != device or moment.dtype != value.dtype or moment.shape != value.shape:
                raise ValueError(f"invalid AdamW {key} for {name}")
            finite.append(torch.isfinite(moment).all())
        finite.append((slot["exp_avg_sq"] >= 0).all())
    if not torch.stack(finite).all():
        raise ValueError("nonfinite parameters, nonfinite AdamW state or negative second moment")


def rng_digest(rng, *, cuda):
    """Rebuild the native training_rng_identity digest without restoring any generator."""
    if set(rng) != ({"python", "numpy", "torch", "cuda"} if cuda else {"python", "numpy", "torch"}):
        raise ValueError("wrong checkpoint RNG devices")
    name, words, position, has_gauss, cached = rng["numpy"]
    identity = {"python": json_identity(rng["python"]),
                "numpy": json_identity([name, words.tolist(), position, has_gauss, cached]),
                "torch_cpu": state_digest({"rng": rng["torch"]})}
    if cuda:
        identity["torch_cuda"] = state_digest(dict(enumerate(rng["cuda"])))
    return json_identity(identity)


def snapshot_digest(checkpoint, *, cuda):
    """Bind the immutable state of an epoch, including optimizer moments and generator bytes."""
    optimizer = checkpoint["optimizer_state_dict"]
    moments = {f"{index}.{key}": tensor for index, slot in optimizer["state"].items()
               for key, tensor in slot.items()}
    metadata = {key: value for key, value in checkpoint.items() if key not in (
        "model_state_dict", "optimizer_state_dict", "rng_state", "snapshot_sha256", "best_checkpoint")}
    return json_identity([metadata, _state_identity(checkpoint["model_state_dict"]),
                          optimizer["param_groups"], state_digest(moments),
                          rng_digest(checkpoint["rng_state"], cuda=cuda)])


def verify_l0(history, *, first_rng, reference_rng, clip, gradient_keys):
    previous = json_identity(first_rng)
    for epoch in history:
        for row in epoch["steps"]:
            before, after, dropout = signature(row)
            n = row["valid_targets"]
            groups = row["gradient_groups"]
            expected = row["hard_ce"] + row["weighted_text_ce"] + row["weighted_extra_ce"]
            shape = dropout[0]["shape"]
            if (type(row["step"]) is not int or type(n) is not int or n < 1 or before != previous
                    or len(shape) != 3 or shape[2] != 300 or shape[0] * shape[1] < n
                    or dropout != [{"shape": shape, "training": True}]
                    or reference_rng is not None and signature(row) != reference_rng[row["step"] - 1]
                    or json_identity(row["denominators"]) != json_identity(dict.fromkeys(
                        ("hard_ce", "text_ce", "extra_ce"), n))
                    or any(not isclose(row["weighted_" + k], 0.1 * row[k], rel_tol=1e-6)
                           for k in ("text_ce", "extra_ce"))
                    or not isclose(row["objective"], expected, rel_tol=1e-6)
                    or set(groups) != gradient_keys or row["gradient_none"] != []
                    or any(not isfinite(v) or v < 0 for v in groups.values())
                    or not isclose(sum(v*v for v in groups.values()) ** .5, row["gradient_norm"], rel_tol=2e-5)
                    or row["clipped"] is not (row["gradient_norm"] > clip)):
                raise ValueError("invalid L0, dropout, gradient or RNG evidence")
            previous = after
    return previous


def verify_snapshot(checkpoint, *, identity, initialization, expected_groups, gradient_keys,
                    reference_rng, clip, cuda):
    """Extend native 003 checks with schema, RNG payload and optimizer state validation."""
    selected = checkpoint["selector"]["best"]
    params = initialization["parameters"]
    state = checkpoint["model_state_dict"]
    named = [(key, value) for key, value in state.items() if key != "_extra_state"]
    if (checkpoint.get("epoch_complete") is not True
            or type(checkpoint["optimizer_steps"]) is not int or type(checkpoint["global_step"]) is not int
            or json_identity({k: checkpoint[k] for k in identity}) != json_identity(identity)
            or json_identity(checkpoint["initialization"]) != json_identity(initialization)
            or json_identity(state["_extra_state"]) != json_identity(identity["model_identity"])
            or [(name, list(value.shape)) for name, value in named] != [(r["name"], r["shape"]) for r in params]
            or selected["val_loss"] != checkpoint["best_dev_loss"]
            or selected["val_weighted_f1"] != checkpoint["best_dev_weighted_f1"]):
        raise ValueError("checkpoint identity, train schema or Best selection differs")
    verify_adam(named, checkpoint["optimizer_state_dict"], expected_groups=expected_groups,
                steps=checkpoint["optimizer_steps"], device=torch.device("cpu"))
    last_rng = verify_l0(checkpoint["history"], first_rng=initialization["first_update_rng"],
                         reference_rng=reference_rng, clip=clip, gradient_keys=gradient_keys)
    if (rng_digest(checkpoint["rng_state"], cuda=cuda) != last_rng
            or snapshot_digest(checkpoint, cuda=cuda) != checkpoint["snapshot_sha256"]):
        raise ValueError("checkpoint payload or saved RNG differs from committed update")


def verify_embedded_best(last, best):
    epoch = last["selector"]["best"]["epoch"]
    if ("best_checkpoint" in best or best["epoch"] != epoch
            or best["selector"] != last["selector"] or best["history"] != last["history"][:epoch]
            or (epoch == last["epoch"] and last["snapshot_sha256"] != best["snapshot_sha256"])
            or (epoch != last["epoch"] and last["previous_best_sha256"] != best["snapshot_sha256"])):
        raise ValueError("Last does not contain its committed Best")


def verify_completed(result, run_identity, directory, *, identity, epochs, steps_per_epoch, parameters):
    validate_hold(result)
    files = ("last_model.pt", "best_model.pt", "deploy_state_dict.pt")
    if (json_identity(run_identity) != json_identity(identity)
            or json_identity(result["experiment"]) != json_identity(identity["runtime"]["experiment"])
            or json_identity(result["initialization"]) != json_identity(identity["initialization"])
            or result["synthetic_only"] is not identity["runtime"]["synthetic_only"]
            or result["curriculum_membership_sha256"] != identity["runtime"]["curriculum_membership_sha256"]
            or type(result["endpoint_epoch"]) is not int or result["endpoint_epoch"] != epochs
            or type(result["optimizer_steps"]) is not int or result["optimizer_steps"] != epochs * steps_per_epoch
            or (result["parameter_count"], result["deployment_parameter_count"]) != parameters
            or result["checkpoints"] != {name: sha256_file(directory / name) for name in files}
            or result["checkpoint_paths"] != {name: (directory / name).as_posix() for name in files}):
        raise ValueError("completed result, run identity or checkpoint inventory differs")
    return files


def verify_endpoints(last, best, result):
    selected = last["selector"]["best"]["epoch"]
    if (last["epoch"] != result["endpoint_epoch"] or best["epoch"] != result["best_epoch"]
            or selected != best["epoch"] or best["snapshot_sha256"] != last["best_checkpoint"]["snapshot_sha256"]
            or json_identity(last["history"]) != json_identity(result["history"])
            or json_identity(last["batch_pairing"]) != json_identity(result["batch_pairing"])):
        raise ValueError("completed result differs from the committed checkpoint transaction")
    for key, epoch in (("Best", selected), ("E30", last["epoch"])):
        row = last["history"][epoch - 1]
        if row["dev"] != result[key]["metrics"] or row["fit"] != result[key]["fit_metrics"]:
            raise ValueError("endpoint metrics differ from committed Fit/Dev trajectory")


def check_paths(*roots):
    """Resolve from the registered worktree. Reject redirects and link aliases."""
    if Path.cwd().resolve() != ROOT:
        raise ValueError("launch the module from the registered worktree root")
    for root in roots:
        if root.is_absolute() or ".." in root.parts:
            raise ValueError("invalid output root")
        pending = list(reversed(root.parents)) + [root]
        while pending:
            path = pending.pop()
            if path.is_symlink() or path.resolve() != ROOT / path:
                raise ValueError(f"redirected output path: {path}")
            if path.is_file() and path.stat().st_nlink != 1:
                raise ValueError(f"shared output file: {path}")
            if path.is_dir() and (path == root or root in path.parents):
                pending.extend(path.iterdir())


def bound_files(config, *, required):
    files = source_hashes(ROOT, (config, NATIVE_CONFIG, ROOT / MANIFEST, GUARD, FOLDS))
    if {p for p in files if "merc_a006" in p} != set(required):
        raise ValueError("missing arm dependency or unexpected sibling, test or wrapper in source closure")
    return files


def check_scratch():
    # No cache relocation or path exclusion. Fail before any lazy optimizer imports.
    for key in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME"):
        if os.environ.get(key) and Path(os.environ[key]).resolve().is_relative_to(ROOT):
            raise ValueError(f"{key} resolves inside the bound repository")
    if Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT):
        raise ValueError("Python temporary directory resolves inside the bound repository")


def closure_guard(config, required, source, *, diagnostic=False):
    """Record actual loaded module names at both ends. Never filter the native file set."""
    expected = source["files_sha256"]
    temp = Path(tempfile.gettempdir()).resolve()

    def modules():
        local, scratch = {}, {}
        for name, mod in tuple(sys.modules.items()):
            file = getattr(mod, "__file__", None)
            if not file or not file.endswith(".py") or not Path(file).is_absolute():
                continue
            path = Path(file).resolve()
            if path.is_relative_to(ROOT):
                local.setdefault(path.relative_to(ROOT).as_posix(), []).append(name)
            if path.is_relative_to(temp) and path.is_file():
                scratch[name] = [str(path), sha256_file(path)]
        return local, scratch

    initial, _ = modules()

    def check(stage):
        current = source_hashes(ROOT, (config, NATIVE_CONFIG, ROOT / MANIFEST, GUARD, FOLDS))
        if diagnostic or current != expected:
            loaded, scratch = modules()
            diff = {k: {"before": expected.get(k), "after": current.get(k),
                        "modules_before": initial.get(k, []), "modules_after": loaded.get(k, [])}
                    for k in sorted(expected.keys() | current.keys()) if expected.get(k) != current.get(k)}
            record = {"stage": stage, "files": len(current), "identity": json_identity(current),
                      "delta": diff, "temporary_modules": scratch}
            if stage == "sources":
                record.update(modules=initial, files_sha256=expected, temp=str(temp),
                              threads=torch.get_num_threads(), torch=torch.__version__,
                              environment={k: os.getenv(k) for k in (
                                  "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES",
                                  "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                  "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
            print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)
            if diff:
                raise ValueError(f"preparation changed the bound source closure at {stage}: {sorted(diff)}")
    if diagnostic:
        check("sources")
    return check


def cpu_candidate(formal, head):
    """Explicit Windows synthetic snapshot only. No Git writes, no dirty wildcard."""
    pin = os.environ.get("MERC_A006_CPU_SNAPSHOT_SHA256")
    if pin is None:
        return {}
    if formal or os.name != "nt" or head != "91ca6c503a89762d80287b6f96f0edbaf18572a8":
        raise ValueError("CPU candidate snapshot forbidden for this source or scope")
    names = ("scripts/runtime/multidag_cl_merc_a006/binding.py",
             "scripts/runtime/multidag_cl_merc_a006/evidence.py",
             "scripts/workflows/benchmarks/run_merc_a006_a.py",
             "scripts/workflows/benchmarks/run_merc_a006_b.py")
    candidate = {name: sha256_file(ROOT / name) for name in names}
    exact(json_identity(candidate), pin)
    return candidate


def source_evidence(config, *, required, formal, approved_head):
    head = git("rev-parse", "HEAD")
    if approved_head is not None and approved_head != head:
        raise ValueError("approved HEAD differs")
    files = bound_files(config, required=required)
    paths = sorted(files)
    entries = subprocess.check_output(["git", "--no-optional-locks", "ls-tree", "-rz", head, "--", *paths],
                                      cwd=ROOT).split(b"\0")
    blobs = {}
    for entry in filter(None, entries):
        header, name = entry.split(b"\t", 1)
        blobs[name.decode()] = header.split()[2].decode()
    if (set(files) - set(blobs)) - (set() if formal else set(required)):
        raise ValueError("untracked dependency in native closure")
    if formal and (set(git("ls-files", "--", *paths).splitlines()) != set(files)
                   or git("diff", "--name-only", "HEAD", "--", *paths)):
        raise ValueError("formal closure must be tracked and match HEAD")
    candidate = cpu_candidate(formal, head)
    converted, modified = [], []
    for name in candidate.keys() & files.keys():
        exact(files[name], candidate[name])
    for name, oid in blobs.items():
        raw = (ROOT / name).read_bytes()
        if digest(raw) != files[name]:
            raise ValueError("file changed during source audit")
        def blob(data):
            return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if blob(raw) != oid:
            if name in candidate and name in required:
                modified.append(name)
                continue
            if formal or os.name != "nt" or blob(raw.replace(b"\r\n", b"\n")) != oid:
                raise ValueError(f"source bytes differ from HEAD: {name}")
            converted.append(name)
    return {"head": head, "tree": git("rev-parse", "HEAD^{tree}"), "files_sha256": files,
            "tracked_closure_required": formal, "windows_crlf_only": sorted(converted),
            **({"cpu_snapshot_sha256": json_identity(candidate)} if candidate else {}),
            "uncommitted_sources": sorted((set(files) - set(blobs)) | set(modified)), "frozen_f0": verify_frozen_source(),
            "historical_inventory": freeze(synthetic=not formal)}


def verify_context(record, expected):
    validate_hold(record)
    if json_identity({k: record.get(k) for k in expected}) != json_identity(expected):
        raise ValueError("arm, run, scope or source identity differs")


def verify_receipt(receipt, *, identity, experiment, parameters):
    verify_context(receipt, identity)
    source = receipt["source"]
    if (receipt["status"] != "PASS" or type(receipt["optimizer_updates"]) is not int
            or receipt["optimizer_updates"] != 0 or receipt["parameters"] != list(parameters)
            or receipt["synthetic_only"] is not (identity["scope"] == "synthetic")
            or receipt["training_authorized"] is not False
            or json_identity(receipt["configuration"]) != json_identity(experiment)
            or json_identity(source) != experiment["source_sha256"]
            or source["head"] != identity["head"] or source["tree"] != identity["tree"]
            or receipt["parameter_sha256_after"] != receipt["initialization"]["all_sha256"]
            or receipt["tape_sha256"] != json_identity(receipt["tape"])
            or set(receipt["probes"]) != {"first", "largest_padded"}
            or receipt["probes"]["first"]["signature"] != receipt["first_shape_signature"]):
        raise ValueError("invalid zero-update receipt, parameters, tape or first dropout")
    for probe in receipt["probes"].values():
        targets = probe["targets"]
        if (type(targets) is not int or targets <= 0 or not isfinite(probe["gradient_norm"])
                or json_identity(probe["denominators"]) != json_identity(
                    dict.fromkeys(("hard_ce", "text_ce", "extra_ce"), targets))
                or probe["signature"][2] != [{"shape": [*probe["shape"], 300], "training": True}]):
            raise ValueError("probe counters differ")
    if identity["scope"] == "formal":
        if (not source["historical_inventory"]["raw_pass"] or not source["tracked_closure_required"]
                or source["uncommitted_sources"] or source["windows_crlf_only"]):
            raise ValueError("formal source identity is incomplete")
        exact(receipt["tape_sha256"], "06ae2513a530d48bd94f5bd55bf17a1ebfaa979bac604bb5fec0b8be6b9039d8")
        exact(json_identity(receipt["tape"]["train"]),
              "e29b675f748c0f52baf8fcae9b3d3e2a81f3d1cc7e38eed36093c5991d2bc4fb")


def verify_state(state, *, identity, directory, run_dir, analysis, archive, experiment, parameters):
    """Verify committed stages. A broken ledger may still be archived as partial evidence."""
    verify_context(state, identity)
    stages = ("PREFLIGHT_PASS", "RUNNING", "RESUMING", "INTERRUPTED", "TRAINING_COMPLETE",
              "ANALYZED", "COLLECTED", "VERIFIED")
    level = stages.index(state["status"])
    raw = (directory / "preflight.json").read_bytes()
    exact(digest(raw), state["preflight_sha256"])
    receipt = decode(raw)
    verify_receipt(receipt, identity=identity, experiment=experiment, parameters=parameters)
    exact(sha256_file(directory / "baseline.json"), receipt["baseline_sha256"])
    if not level and any(k in state for k in ("approval_sha256", "optimizer_updates")):
        raise ValueError("premature run qualification")
    if level < 5 and any(k in state for k in ("analysis_sha256", "artifact_sha256", "scientific")):
        raise ValueError("premature analysis qualification")
    if level < 6 and "archive_sha256" in state:
        raise ValueError("premature archive identity")
    if level:
        raw = (directory / "approval.json").read_bytes()
        exact(digest(raw), state["approval_sha256"])
        approved = validate_approval(raw, receipt, state["preflight_sha256"])
        if level >= 4:
            if type(state["optimizer_updates"]) is not int or state["optimizer_updates"] != approved["max_updates"]:
                raise ValueError("state has invalid optimizer progression")
            for name in RUN_RECORDS:
                exact(sha256_file(run_dir / name), state["run_sha256"][name])
            for name in CHECKPOINTS:
                exact(sha256_file(run_dir / "checkpoints" / name), state["checkpoints"][name])
    if level >= 5:
        exact(sha256_file(analysis / "analysis.json"), state["analysis_sha256"])
        for name in (*TABLES, *CHARTS):
            exact(sha256_file(analysis / name), state["artifact_sha256"][name])
        if decode((analysis / "analysis.json").read_bytes())["gate"]["decision"] != state["scientific"]:
            raise ValueError("state decision differs")
    if level >= 6:
        exact(sha256_file(archive), state["archive_sha256"])
    if level == 7:
        if state["archive_verification"] != "PASS" or state["plot_ready"] is not True:
            raise ValueError("invalid final verification")
    elif "archive_verification" in state or "plot_ready" in state:
        raise ValueError("premature archive qualification")
    return state


def verify_package(path, sha, *, identity, experiment, parameters, partial, artifacts, external, run_dir):
    """Rebuild tables from the sealed result. Never import an arm or load archived weights."""
    exact(sha256_file(path), sha)
    common = {"TASK_STATE.json", "checkpoint_inventory.json", "SHA256SUMS", "preflight.json", "baseline.json"}
    possible = common | set(RECORDS) | {"run/" + name for name in RUN_RECORDS}
    complete = {"analysis.json", *TABLES, *CHARTS}
    with ZipFile(path) as package:
        names = package.namelist()
        if (len(set(names)) != len(names) or not common <= set(names) <= (possible if partial else possible | complete)
                or any(i.is_dir() or i.flag_bits & 1 or (i.external_attr >> 28) not in (0, 8)
                       for i in package.infolist())):
            raise ValueError("unexpected or duplicate archive member")
        files = {name: package.read(name) for name in names if name != "SHA256SUMS"}
        expected = "".join(f"{digest(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
        if package.read("SHA256SUMS") != expected:
            raise ValueError("archive inventory or member SHA differs")
    state, receipt = (decode(files[name]) for name in ("TASK_STATE.json", "preflight.json"))
    verify_context(state, identity)
    verify_receipt(receipt, identity=identity, experiment=experiment, parameters=parameters)
    exact(digest(files["preflight.json"]), state["preflight_sha256"])
    exact(digest(files["baseline.json"]), receipt["baseline_sha256"])
    if state.get("approval_sha256"):
        exact(digest(files["approval.json"]), state["approval_sha256"])
        validate_approval(files["approval.json"], receipt, state["preflight_sha256"])
    if state["preflight_sha256"] != external["preflight_sha256"]:
        raise ValueError("unbound preflight evidence")
    if partial:
        checkpoints = {name: sha256_file(run_dir / "checkpoints" / name)
                       for name in CHECKPOINTS if (run_dir / "checkpoints" / name).is_file()}
        if (decode(files["checkpoint_inventory.json"]) != checkpoints
                or ("approval.json" in files) != bool(state.get("approval_sha256"))):
            raise ValueError("partial checkpoint or approval inventory differs")
        for name in RUN_RECORDS:
            disk = run_dir / name
            if (("run/" + name in files) != disk.is_file()
                    or disk.is_file() and digest(files["run/" + name]) != sha256_file(disk)):
                raise ValueError("partial run evidence differs")
        if (state["status"] not in ("PREFLIGHT_PASS", "RUNNING", "RESUMING", "INTERRUPTED", "TRAINING_COMPLETE")
                or json_identity(state) != json_identity(external)):
            raise ValueError("partial archive requires its original unfinished status")
    else:
        if not ((possible - {"failure.json"}) | complete) <= set(names) or state["status"] != "ANALYZED":
            raise ValueError("archive is missing committed analysis evidence")
        committed = {k: v for k, v in external.items()
                     if k not in ("archive_sha256", "archive_verification", "plot_ready")}
        if json_identity(state) != json_identity(dict(committed, status="ANALYZED")):
            raise ValueError("archive and external state differ")
        result, run = (decode(files[f"run/{name}.json"]) for name in ("result", "run_identity"))
        validate_hold(result)
        inventory = decode(files["checkpoint_inventory.json"])
        if (set(inventory) != set(CHECKPOINTS) or inventory != result["checkpoints"] or inventory != state["checkpoints"]
                or json_identity(run["runtime"]["experiment"]) != json_identity(experiment)
                or json_identity(result["experiment"]) != json_identity(experiment)
                or json_identity(result["initialization"]) != json_identity(receipt["initialization"])
                or json_identity(run["initialization"]) != json_identity(receipt["initialization"])
                or run["git_head"] != identity["head"] or state["optimizer_updates"] != result["optimizer_steps"]
                or json_identity(decode(files["run/last_possible_update.json"])) != json_identity(
                    {"recipe": json_identity(experiment), "step": result["optimizer_steps"]})):
            raise ValueError("checkpoint, update or identity differs")
        validate_tape(result, receipt["tape"])
        report, tables = artifacts(dict(result, disk_bytes=state["disk_bytes"], run_seconds=state["run_seconds"]),
                                   decode(files["baseline.json"]), synthetic=identity["scope"] == "synthetic")
        if (json_identity(decode(files["analysis.json"])) != json_identity(report)
                or set(tables) != set(TABLES) or any(files[k] != raw for k, raw in tables.items())
                or any(not files[k] for k in CHARTS)):
            raise ValueError("archive analysis or CSV reconstruction differs")
        exact(digest(files["analysis.json"]), state["analysis_sha256"])
        for name in RUN_RECORDS:
            exact(digest(files["run/" + name]), state["run_sha256"][name])
        for name in (*TABLES, *CHARTS):
            exact(digest(files[name]), state["artifact_sha256"][name])
    exact(sha256_file(path), sha)
