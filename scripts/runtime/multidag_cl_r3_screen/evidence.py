"""Frozen inputs, seed-specific pairing and the durable optimizer ledger."""

from dataclasses import dataclass
from hashlib import new as digest
from math import isclose
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import torch
import yaml

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.dev.check_workstream import WORKSTREAMS
from scripts.runtime.multidag_cl_chain04 import history as chain
from scripts.runtime.multidag_cl_chain04.checks import load_verified
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
from scripts.runtime.multidag_cl_deep_integrated_003.spec import CONFIG_PATH, TRAINING
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import CONFIG as PAIRED_CONFIG
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import PROTOCOL, ROOT
from scripts.runtime.multidag_cl_group_isolated.protocol import CONFIG_DIR, read_json
from scripts.runtime.multidag_cl_group_isolated.provenance import source_hashes
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_protocol_b.diagnostics import ATOL, RTOL, reference_history
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity, sha256_file
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy
from scripts.runtime.multidag_cl_tav_full_audit_v1.spec import SOURCE as F0_CONFIG
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import historical_inputs
from scripts.runtime.multidag_cl_v2_ahr.runtime import synthetic, validate_tape
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION, PROJECTION_HASHES
from scripts.runtime.multidag_cl_v2_r02_cs.probe import deployment_probe
from scripts.runtime.multidag_cl_v2_r03.objective import representations
from scripts.runtime.multidag_cl_v2_r03.preflight import first_update_signature, static_support
from scripts.runtime.multidag_cl_v2_r03.runtime import step_rng
from scripts.runtime.multidag_cl_v2_r03_bce.qualification import gradient_check, independent_support, mathematical_check
from scripts.runtime.multidag_cl_v2_r03_bce.runtime import add_objective

from .runtime import ALPHA, ARMS, SCHEMA, SEED, WEIGHT, Runtime, add_full, rng_digest, saved_rng_digest

TASK = "MERC_R3_SCREEN_001"
DESIGN_SHA = "6028abccd45f0b0a26b36874f2605e674658606f8a4913cc37aae394c5f3a43e"
BASE_HEAD = "f16c9b6bcbe8ccb3317d5ae4bc7b0d57aca1d9b6"
CONFIG = ROOT / "configs/multidag_cl/r3_screen/seed2026.yaml"
GUARD = ROOT / "scripts/dev/check_workstream.py"
ENTRY = ROOT / "scripts/workflows/benchmarks/run_merc_r3_screen.py"
FORMAL_ROOT = Path(WORKSTREAMS["multidag"]["ubuntu"]).parent
EPOCHS, STEPS = 30, 7
COUNTS = {"train": (100, 4830), "dev": (20, 980)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def recipe(config_text=None):
    expected = {"schema": SCHEMA, "task": TASK, "protocol": PROTOCOL, "test_policy": "HOLD",
                "product": "P-Track", "training": {**TRAINING, "seed": SEED},
                "label_smoothing": 0.0, "view_weight": WEIGHT, "ema_half_life": 7,
                "trajectories": [{"id": arm, "view": arm if arm != "l0" else None, "ema": arm == "l0"}
                                 for arm in ARMS],
                "updates": 630, "targets_per_trajectory": 144900}
    raw = CONFIG.read_text(encoding="utf-8") if config_text is None else config_text
    require(json_identity(yaml.safe_load(raw)) == json_identity(expected),
            "seed2026 recipe differs from the frozen matrix")
    return expected


def inside(path, root):
    """Reject traversal through aliases, including symlinked intermediate directories."""
    path = Path(os.path.abspath(path))
    require(path.is_relative_to(root) and path.resolve() == path, f"path escapes scope or uses an alias: {path}")
    return path


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, env=git_env())


def git_env():
    overrides = {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_NAMESPACE",
                 "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG_PARAMETERS",
                 "GIT_CONFIG_COUNT"}
    return {**{name: value for name, value in os.environ.items() if name not in overrides},
            "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_REPLACE_OBJECTS": "1"}


def git_head():
    return git("rev-parse", "--verify", "HEAD").decode("ascii").strip()


def candidate_source_binding(head, sources, *, previous=None):
    """Prove the observed source/config file bytes belong to the pinned HEAD tree."""
    require(head == git_head() and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head),
            "actual HEAD differs from the candidate commit")
    if previous is None:
        tree = git("rev-parse", f"{head}^{{tree}}").decode("ascii").strip()
        object_format = git("rev-parse", "--show-object-format").decode("ascii").strip()
        blobs = {}
        records = git("--literal-pathspecs", "ls-tree", "-r", "-z", head, "--", *sorted(sources)).split(b"\0")
        for record in filter(None, records):
            identity, name = record.decode("utf-8").split("\t", 1)
            mode, kind, oid = identity.split()
            if kind == "blob" and mode in ("100644", "100755"):
                blobs[name] = oid
    else:
        tree, object_format, blobs = (previous[key] for key in ("tree", "blob_object_format", "blobs"))
        require(previous["commit"] == head and previous["candidate_verified"] is True,
                "previous source binding does not belong to candidate HEAD")
    require(set(blobs) == set(sources),
            f"candidate source closure differs, missing/untracked={sorted(set(sources) - set(blobs))}, "
            f"no longer loaded={sorted(set(blobs) - set(sources))}")
    for name, expected in sorted(sources.items()):
        raw = inside(ROOT / name, ROOT).read_bytes()
        require(digest("sha256", raw).hexdigest() == expected, f"source changed during candidate verification: {name}")
        # Git for Windows may materialize CRLF for the same committed text.
        alternatives = (raw, raw.replace(b"\r\n", b"\n")) if os.name == "nt" else (raw,)
        require(any(digest(object_format, b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
                    == blobs[name] for data in alternatives), f"candidate blob differs from working source: {name}")
    require(head == git_head(), "HEAD changed during source verification")
    return {"commit": head, "tree": tree, "blob_object_format": object_format, "blobs": blobs,
            "candidate_verified": True}


def formal_guard(candidate_head=None):
    require(sys.platform.startswith("linux") and ROOT == FORMAL_ROOT / "m3ed_mmgcn_clean"
            and ROOT.resolve() == ROOT, "formal execution requires the registered Linux worktree")
    head = git_head()
    require(candidate_head is None or candidate_head == head, "expected candidate HEAD differs")
    candidate_source_binding(head, {GUARD.relative_to(ROOT).as_posix(): sha256_file(GUARD)})
    guard = subprocess.check_output([sys.executable, "-B", str(GUARD), "multidag"], cwd=ROOT, env=git_env(), text=True)
    require("WORKSTREAM_CHECK=PASS" in guard, "MULTIDAG guard failed")
    subprocess.run(["git", "--no-optional-locks", "merge-base", "--is-ancestor", BASE_HEAD, head],
                   cwd=ROOT, env=git_env(), check=True)
    require(head == git_head(), "HEAD changed during workstream guard")
    return guard


def source_binding(*, formal=False, historical_sources=()):
    files = (CONFIG, GUARD, ENTRY, CONFIG_PATH, PAIRED_CONFIG, ROOT / F0_CONFIG,
             ROOT / CONFIG_DIR / "fold_identities.json", chain.DOCS / "HISTORICAL_WEIGHTS.csv",
             *(inside(ROOT / name, ROOT) for name in historical_sources))
    if formal:
        # The configured pycache prefix and -B keep loaded source independent of stale bytecode.
        require(sys.dont_write_bytecode and sys.pycache_prefix is not None,
                "formal invocation requires -B and a fresh -X pycache_prefix")
        for name, module in tuple(sys.modules.items()):
            fields = getattr(module, "__dict__", {})
            spec = fields.get("__spec__")
            origin = fields.get("__file__")
            locations = getattr(spec, "submodule_search_locations", None)
            project_name = name.split(".", 1)[0] in ("datasets", "models", "scripts", "utils")
            if project_name and locations is not None:
                for location in locations:
                    inside(location, ROOT)
            if not origin:
                require(not project_name or locations is not None, f"missing project module origin: {name}")
                continue
            path = Path(os.path.abspath(origin))
            if project_name or path.is_relative_to(ROOT):
                inside(path, ROOT)
                require(path.suffix == ".py" and path.is_file(), f"non-source project module origin: {name}")
                require(getattr(spec, "origin", None) == origin, f"project module origin disagrees with loader: {name}")
                cache = fields.get("__cached__")
                require(cache is None or not os.path.lexists(cache), f"existing project bytecode cache: {name}")
    inventory = source_hashes(ROOT, files)
    for name, expected in (
        ("models/multidag_cl/deep_integrated_003/model.py",
         "e86c190e43ae17540d4a9a9d6471b405ee414ba2b5f3de2294b014245804290d"),
        ("models/multidag_cl/graph_core_variants/track.py",
         "1e55e5e29f329a4fef8bee9cdd6e51ca016469309f03a9af020394f0df15d95b"),
    ):
        require(inventory.get(name) == expected, f"frozen model SHA differs: {name}")
    return inventory


def check_bound_sources(binding):
    formal = not binding["synthetic"]
    sources = source_binding(formal=formal, historical_sources=binding.get("historical_source_paths", ()))
    require(git_head() == binding["head"] and sources == binding["sources"], "loaded source closure or HEAD changed")
    if formal:
        candidate_source_binding(binding["head"], sources, previous=binding["git_identity"])


def formal_assets():
    args = SimpleNamespace(original_archive=inside(ROOT / HISTORY_ORIGINAL, FORMAL_ROOT),
                           paired_archive=inside(ROOT / HISTORY_PAIRED, FORMAL_ROOT),
                           projection_dir=inside(ROOT / PROJECTION, FORMAL_ROOT))
    for name, digest in PROJECTION_HASHES.items():
        path = inside(args.projection_dir / name, FORMAL_ROOT)
        require(sha256_file(path) == digest, f"registered Train/Dev projection SHA differs: {name}")
    for rows in chain.ledger().values():
        for row in rows.values():
            inside(ROOT / row["path"], FORMAL_ROOT)
    return args


def archive_source_paths(archived):
    """Bind source files explicitly read by the frozen archive certifiers."""
    paths = set()
    for relative, evidence in archived["archives"].items():
        path = inside(ROOT / relative, FORMAL_ROOT)
        require(sha256_file(path) == evidence["sha256"], f"historical archive identity changed: {relative}")
        with tarfile.open(path, "r:gz") as package:
            member = package.extractfile("batch_state.json")
            inventory = json.load(member)["identity"]["files_sha256"]
        require(inventory and all(name == inside(ROOT / name, ROOT).relative_to(ROOT).as_posix()
                                  for name in inventory), "invalid archived source path")
        paths.update(inventory)
    return sorted(paths)


def ordered_turns(dataset):
    return {row["dialogue_id"]: list(zip(row["utterance_ids"], row["speaker_ids_int"].tolist(),
                                         row["labels"].tolist())) for row in dataset}


def paired_chain(seed, initialization, last, tape, support):
    """Bind only the explicitly selected seed; validate Last's native history."""
    validate_hold(last)
    require(type(seed) is int and seed == SEED and last["experiment"]["seed"] == SEED
            and initialization["seeds"]["shared"] == SEED and last["initialization"] == initialization
            and last["epoch_complete"] is True and last["epoch"] == len(tape["train"]),
            "seed2026 Last identity or epoch differs")
    validate_tape(last, tape)
    result = [step_rng(row) for epoch in last["history"] for row in epoch["steps"]]
    validate_chain(initialization, result, support)
    require(saved_rng_digest(last["rng_state"]) == result[-1][1], "historical Last RNG differs from last update")
    return result


def validate_chain(initialization, rows, support):
    before = json_identity(initialization["first_update_rng"])
    require(len(rows) == len(support), "incomplete paired RNG chain")
    for (start, end, calls), batch in zip(rows, support):
        require(start == before and len(end) == 64 and calls == [{
            "shape": [len(batch["dialogue_ids"]), batch["max_length"], 300], "training": True}],
            "paired RNG chain or Dropout shape differs")
        before = end


def synthetic_chain(runtime, support):
    rows = []
    with torch.random.fork_rng(devices=[]):
        for batch in support:
            before = rng_digest(runtime.device)
            shape = [len(batch["dialogue_ids"]), batch["max_length"], 300]
            torch.nn.functional.dropout(torch.ones(shape), p=0.4, training=True)
            rows.append([before, rng_digest(runtime.device), [{"shape": shape, "training": True}]])
    return rows


@dataclass
class Prepared:
    datasets: dict
    binding: dict
    receipt: dict

    def runtime(self, arm, journal=None):
        b = self.binding
        return Runtime(self.datasets, trajectory=arm, binding=json_identity(b), head=b["head"],
                       data_identity=b["data_identity"], synthetic=b["synthetic"], tape=self.receipt["tape"],
                       support=self.receipt["support"]["batches"], rng_chain=self.receipt["rng_chain"], journal=journal)


def prepare(synthetic_only, design, *, probe_at=None, candidate_head=None):
    guard = None if synthetic_only else formal_guard(candidate_head)
    head = git_head()
    if not synthetic_only:
        require(candidate_head is None or candidate_head == head, "expected candidate HEAD differs during preflight")
        candidate_source_binding(head, source_binding(formal=True))
    require(sha256_file(design) == DESIGN_SHA, "DESIGN.md SHA256 differs")
    config = recipe()
    history, historical_init, historical_run = None, None, None
    historical_sources = []
    if synthetic_only:
        datasets = {s: synthetic(s, n) for s, n in (("train", 17), ("dev", 3))}
        data_identity = {"scope": "SYNTHETIC_ONLY"}
        epochs = 2
        tape = None
        environment = {"python": sys.version, "torch": str(torch.__version__), "threads": torch.get_num_threads()}
    else:
        args = formal_assets()
        frozen = verify_frozen_source()
        datasets, ref, public = historical_inputs(args, verify_weights=True)
        _, tapes, runs, archived = chain.archive_evidence(args.original_archive, args.paired_archive)
        historical_sources = archive_source_paths(archived)
        historical_run = runs[SEED]
        tape = tapes[str(SEED)]
        historical_init = historical_run["identity"]["initialization"]
        data_identity, epochs, environment = ref.original["data_identity"], EPOCHS, public["environment"]
        weight = historical_run["weights"]["last_model.pt"]
        last = load_verified(ROOT / weight["path"], weight["sha256"])
        history = {"public": public, "2026": historical_run["identity"], "archives": archived,
                   "weights": historical_run["weights"], "frozen_source": frozen}
    turns = {split: ordered_turns(data) for split, data in datasets.items()}
    counts = {s: (len(rows), sum(map(len, rows.values()))) for s, rows in turns.items()}
    require(synthetic_only or counts == COUNTS, "formal Train/Dev counts differ")
    require(not (turns["train"].keys() & turns["dev"].keys()), "Train/Dev dialogue overlap")
    uids = {s: {uid for rows in pop.values() for uid, _, _ in rows} for s, pop in turns.items()}
    require(not (uids["train"] & uids["dev"]) and all(len(uids[s]) == counts[s][1] for s in counts),
            "Train/Dev utterance overlap or repeated IDs")
    if not synthetic_only:
        history["actor_overlap"] = chain.protocol_a_actor_overlap(datasets)
    bootstrap = Runtime(datasets, trajectory="l0", binding="preflight", head=head, data_identity=data_identity,
                        synthetic=synthetic_only, tape=tape, support=[], rng_chain=[])
    observed = bootstrap.audit_sampler(epochs=epochs)
    require(tape is None or observed == tape, "seed2026 live CL_OFF sampler differs")
    tape = observed
    support = static_support(turns["train"], tape["train"], formal=not synthetic_only)
    initialization = bootstrap.initialization
    require(historical_init is None or initialization == historical_init, "seed2026 initialization differs")
    if historical_run is not None:
        require(historical_run["tape_sha256"] == json_identity(tape)
                and last["batch_pairing"] == historical_run["identity"]["batch_pairing"]
                and last["git_head"] == historical_run["git_head"] and last["optimizer_steps"] == EPOCHS * STEPS,
                "registered seed2026 Last is inconsistent with archive")
        rng = paired_chain(SEED, initialization, last, tape, support["batches"])
        del last
    else:
        rng = synthetic_chain(bootstrap, support["batches"])
    validate_chain(initialization, rng, support["batches"])
    initial_tensors = cpu_snapshot(dict(bootstrap.model.named_parameters()))
    for arm in ARMS[1:]:
        trial = Runtime(datasets, trajectory=arm, binding="preflight", head=head, data_identity=data_identity,
                        synthetic=synthetic_only, tape=tape, support=[], rng_chain=[])
        for name, parameter in trial.model.named_parameters():
            require(torch.equal(initial_tensors[name], parameter.detach().cpu()), f"{arm} initialization differs: {name}")
        del trial
    probe = None if probe_at is None else qualification(bootstrap, support, turns["dev"], rng, probe_at)
    require(rng_digest(bootstrap.device) == rng[0][0], "preflight changed first-update RNG")
    dev = [[did, uid, speaker, pos, gold] for did, rows in turns["dev"].items()
           for pos, (uid, speaker, gold) in enumerate(rows)]
    sources = source_binding(formal=not synthetic_only, historical_sources=historical_sources)
    git_identity = ({"commit": head, "tree": git("rev-parse", f"{head}^{{tree}}").decode("ascii").strip(),
                     "candidate_verified": False} if synthetic_only else candidate_source_binding(head, sources))
    binding = {**HOLD, "task": TASK, "synthetic": synthetic_only, "recipe": config, "head": head,
               "config_sha256": sha256_file(CONFIG), "design_sha256": DESIGN_SHA, "sources": sources,
               "git_identity": git_identity, "historical_source_paths": historical_sources,
               "data_identity": data_identity, "initialization": initialization, "environment": environment,
               "history_sha256": json_identity(history), "tape_sha256": json_identity(tape),
               "support_sha256": json_identity(support), "rng_sha256": json_identity(rng),
               "dev_sha256": json_identity(dev), "train_turns_sha256": json_identity(turns["train"]),
               "epochs": epochs, "steps_per_epoch": bootstrap.steps_per_epoch}
    return Prepared(datasets, binding, {"binding": binding, "guard": guard, "history": history,
                    "tape": tape, "support": support, "rng_chain": rng, "dev": dev,
                    "train_turns": turns["train"], "probe": probe, "optimizer_updates": 0, "real_inferences": 0, **HOLD})


def full_check(model, inputs, labels):
    model.eval()
    output = model(**inputs)
    speakers = inputs["speaker_ids_int"]
    current, same, other = representations(model, output, speakers)
    torch.testing.assert_close((current + other + same)[output.mask], output.h_ta[output.mask], atol=ATOL, rtol=RTOL)
    eligible = independent_support(output, speakers)
    valid = torch.zeros_like(eligible)
    valid[0, 2] = True
    require(eligible[0, 2].item(), "Full gradient probe lacks both predecessor types")
    losses = {"objective": output.logits_ta.sum() * 0}
    n = int(output.mask.sum())
    l0 = losses["objective"]
    require(add_full(losses, model, output, speakers, labels, torch.zeros_like(valid), n) is None
            and losses["objective"] is l0, "empty Full support changed graph")
    view = add_full(losses, model, output, speakers, labels, valid, n)
    reference = reference_history(model, output, speakers)
    rep = torch.cat((output.layer_states[0].double(), *(r[1] + r[2] + r[3] for r in reference)), dim=-1)
    from copy import deepcopy
    classifier = deepcopy(model.classifier).double().eval()
    scores = classifier(rep[valid])
    wanted = (scores.logsumexp(-1) - scores.gather(1, labels[valid].unsqueeze(1)).squeeze(1)).sum() / n
    torch.testing.assert_close(view.logits, scores.float(), atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(losses["reference_ce"], wanted.float(), atol=ATOL, rtol=RTOL)
    shared = (output.layer_states[0], *model.graph_core.readouts.parameters())
    gradients = torch.autograd.grad(losses["objective"], (*shared, *model.classifier.parameters()), retain_graph=True)
    fp64 = torch.autograd.grad(WEIGHT * wanted, (*shared, *classifier.parameters()))
    for actual, expected in zip(gradients, fp64):
        torch.testing.assert_close(actual, expected.to(actual.dtype), atol=ATOL, rtol=RTOL)
    nonzero = gradients[0][0].abs().sum(-1) != 0
    require(nonzero[:3].all().item() and not nonzero[3:].any().item(), "Full gradient source mask differs")
    return {"support": 1, "denominator": n, "fp64_gradient_match": True}


def qualification(runtime, support, dev, rng, directory):
    device, model = runtime.device, runtime.model
    cuda = device.type == "cuda"
    max_length = max(support["max_train_length"], max(map(len, dev.values())))
    with torch.random.fork_rng(devices=[device.index] if cuda else []):
        inputs, labels = fixture(device, lengths=(9, 5, 1))
        math_check = mathematical_check(model, (inputs, labels))
        gradients = gradient_check(model, (inputs, labels))
        full = full_check(model, inputs, labels)
        shapes = {arm: first_update_signature(model, support["batches"][0], rng[0],
                                               add_history_objective=objective)
                  for arm, objective in (("base", add_objective), ("full", add_full))}
        deployment = deployment_probe(model)
        resource = {}
        if cuda:
            # Reserve the persistent moments and EMA footprint while probing backward.
            params = list(model.parameters())
            state_reservation = [torch.zeros_like(p) for p in params for _ in range(2)]
            max_inputs, max_labels = fixture(device, lengths=(max_length,) * 16)
            for arm, objective in (("l0", None), ("full", add_full), ("base", add_objective)):
                torch.cuda.reset_peak_memory_stats(device)
                model.train()
                output = model(**max_inputs)
                ce, n = masked_cross_entropy(output.logits_ta, max_labels, output.mask)
                losses, _ = objectives(output, max_labels, ce)
                if objective:
                    objective(losses, model, output, max_inputs["speaker_ids_int"], max_labels, output.mask, n)
                losses["objective"].backward()
                torch.cuda.synchronize(device)
                resource[arm] = {"allocated": torch.cuda.max_memory_allocated(device),
                                 "reserved": torch.cuda.max_memory_reserved(device)}
                model.zero_grad(set_to_none=True)
                del output, losses, ce
            del state_reservation
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    # Include Last and its embedded Best, standalone Best, EMA endpoints and temporary replacements.
    disk_floor = parameter_bytes * 70 + 100 * (1 << 20)
    free = disk_usage(directory).free
    require(not cuda or free >= disk_floor, f"checkpoint and export space below {disk_floor} bytes")
    require(isclose(ALPHA ** 7, 0.5, abs_tol=1e-15), "incorrect EMA half-life")
    return {"base_math": math_check, "base_gradient": gradients, "full": full, "first_shape": shapes,
            "deployment": deployment, "resource": resource, "max_length": max_length,
            "parameter_bytes": parameter_bytes, "disk_free_bytes": free, "disk_floor_bytes": disk_floor}


def fsync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def durable_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    require(not temporary.is_symlink() and not path.is_symlink(), f"unexpected JSON path alias: {path}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fsync_directory(path.parent)


class BlockedUpdate(ValueError):
    pass


class Journal:
    def __init__(self, path, *, identity, limit, source_check=None):
        self.path, self.limit, self.source_check = Path(path), limit, source_check
        try:
            require(not os.path.lexists(self.path.with_suffix(self.path.suffix + ".tmp")),
                    "incomplete ledger write; update position is uncertain")
            require(not self.path.is_symlink(), "optimizer ledger path uses an alias")
            self.initialized = self.path.exists()
            self.record = (read_json(self.path) if self.initialized else
                           {**identity, "rows": [], "intent": None, "commits": [], "phase": "ZERO"})
            require(all(self.record.get(k) == v for k, v in identity.items()), "optimizer ledger identity changed")
            require(self.record["intent"] is None, f"unsettled optimizer intent: {self.record['intent']}")
            rows, commits = self.rows, self.record["commits"]
            require(isinstance(rows, list) and isinstance(commits, list), "optimizer ledger is not a sequence")
            phase = "ZERO" if not rows else (
                "EPOCH_COMMITTED" if commits and commits[-1]["step"] == len(rows) else "APPLIED")
            require(self.record["phase"] == phase and all(type(row["step"]) is int and row["step"] == i
                                                         for i, row in enumerate(rows, 1))
                    and len(rows) <= limit
                    and all(type(row["step"]) is int and 0 < row["step"] <= len(rows)
                            and re.fullmatch(r"[0-9a-f]{64}", row["last_sha256"]) for row in commits),
                    "invalid optimizer ledger position")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise BlockedUpdate(f"{self.path.name}: {error}") from error

    @property
    def rows(self):
        return self.record["rows"]

    def initialize(self):
        """Publish the zero-update record before the batch owner marks the arm RUNNING."""
        if not self.initialized:
            if os.path.lexists(self.path) or os.path.lexists(self.path.with_suffix(self.path.suffix + ".tmp")):
                raise BlockedUpdate("optimizer ledger appeared after ownership was checked")
            durable_json(self.path, self.record)
            self.initialized = True

    def _check_disk(self):
        try:
            require(self.initialized and not self.path.is_symlink()
                    and not os.path.lexists(self.path.with_suffix(self.path.suffix + ".tmp"))
                    and read_json(self.path) == self.record, "optimizer ledger changed on disk")
        except (OSError, ValueError) as error:
            raise BlockedUpdate(f"{self.path.name}: {error}") from error

    def intent(self, step):
        if self.record["intent"] is not None or step != len(self.rows) + 1 or step > self.limit:
            raise BlockedUpdate("optimizer intent would exceed the registered position")
        if self.source_check is not None:
            self.source_check()
        self.initialize()
        self._check_disk()
        self.record.update(intent=step, phase="INTENT")
        durable_json(self.path, self.record)

    def applied(self, row):
        if self.record["intent"] != row["step"]:
            raise BlockedUpdate("AdamW returned without its registered intent")
        self._check_disk()
        self.rows.append(row)
        self.record.update(intent=None, phase="APPLIED")
        durable_json(self.path, self.record)

    def _matches(self, checkpoint):
        return self.rows == [s for epoch in checkpoint["history"] for s in epoch["steps"]]

    def commit(self, path, checkpoint, *, seconds=None):
        self._check_disk()
        commits = self.record["commits"]
        if (self.record["phase"] != "APPLIED" or self.record["intent"] is not None
                or checkpoint["epoch"] != len(commits) + 1 or checkpoint["optimizer_steps"] != len(self.rows)
                or not self._matches(checkpoint)):
            raise BlockedUpdate("Last does not account for every applied update")
        with path.open("rb") as stream:
            if os.name == "posix":
                os.fsync(stream.fileno())
        fsync_directory(path.parent)
        commits.append({"epoch": checkpoint["epoch"], "step": checkpoint["optimizer_steps"],
                        "last_sha256": sha256_file(path), "seconds": seconds})
        self.record["phase"] = "EPOCH_COMMITTED"
        durable_json(self.path, self.record)

    def reconcile(self, last, runtime):
        if self.initialized:
            self._check_disk()
        if not last.exists():
            if self.rows or self.record["commits"]:
                raise BlockedUpdate("updates were applied without a committed Last")
            return
        if not self.rows:
            raise BlockedUpdate("Last exists without a durable optimizer ledger")
        try:
            checkpoint = load_checkpoint(last, torch.device("cpu"))
            runtime.validate_last(checkpoint)
            require(self._matches(checkpoint), "ledger is ahead of Last or its rows differ")
            commits = self.record["commits"]
            epoch, per_epoch = checkpoint["epoch"], runtime.steps_per_epoch
            require(all(type(r["epoch"]) is int for r in commits)
                    and [r["epoch"] for r in commits] == list(range(1, len(commits) + 1))
                    and all(r["step"] == r["epoch"] * per_epoch for r in commits),
                    "invalid committed epoch sequence")
            if len(commits) == epoch:
                require(commits[-1]["last_sha256"] == sha256_file(last), "committed Last SHA256 differs")
            else:
                require(len(commits) == epoch - 1, "impossible committed epoch position")
                self.commit(last, checkpoint)
        except Exception as error:
            raise BlockedUpdate(f"Last failed reconciliation: {error}") from error
