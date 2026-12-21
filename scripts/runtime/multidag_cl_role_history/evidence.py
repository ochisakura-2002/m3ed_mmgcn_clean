"""Certify only the registered single-seed comparison. No real forward in preflight."""

from hashlib import sha256
import os
from pathlib import Path
from shutil import disk_usage
import sys

import torch
import yaml

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.analysis.models.multidag_cl.role_history import summarize
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import recipe
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, COUNTS, archive_source_paths, candidate_source_binding, formal_assets,
    git_head, inside, ordered_turns, require, source_binding, synthetic_chain, validate_chain,
)
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
from scripts.runtime.multidag_cl_v2_ahr.runtime import synthetic
from scripts.runtime.multidag_cl_v2_bal.runtime import certified_history
from scripts.runtime.multidag_cl_v2_r03.preflight import static_support

from .model import probe
from .runtime import ARMS, Routing, SEED, WEIGHT
from .transition import transition_penalty


CONFIG = "configs/multidag_cl/role_history/seed2026.yaml"
PLAN = {"schema": "role_history_v1", "seed": SEED, "reference": "speaker",
        "train": list(ARMS[1:]), "pair_loss_weight": WEIGHT, "epochs": 30, "steps_per_epoch": 7,
        "test": "HOLD", "minimum_correct": 703, "minimum_weighted_f1": 0.7119825506567467}


def split_generated(sources, root=ROOT):
    """Bind PyTorch's generated helper by content, not its per-process random path."""
    project = dict(sources)
    name = "_remote_module_non_scriptable"
    module = sys.modules.get(name)
    if module is None:
        return project, {}
    path = Path(module.__file__).absolute()
    if not path.is_relative_to(root):
        return project, {}
    inside(path, root)
    owner = sys.modules.get("torch.distributed.nn.jit.instantiator")
    scratch = inside(Path(os.environ.get("TMPDIR", "")), root / "tmp")
    require(scratch.parent == root / "tmp" and scratch.name.startswith("role_history_runtime_")
            and path.parent.parent == scratch and path.name == name + ".py"
            and owner is not None and path.parent == Path(owner.INSTANTIATED_TEMPLATE_DIR_PATH)
            and path.parent == Path(owner._TEMP_DIR.name) and path == Path(module.__spec__.origin),
            "unverified temporary module origin")
    # Recreate the non-scriptable template from the installed torch implementation.
    expected = owner.get_remote_module_template(True).format(
        assign_module_interface_cls="module_interface_cls = None", args="*args", kwargs="**kwargs",
        arg_types="*args, **kwargs", arrow_and_return_type="", arrow_and_future_return_type="",
        jit_script_decorator="").encode("utf-8")
    raw = path.read_bytes()
    key = path.relative_to(root).as_posix()
    require(project.get(key) == sha256(raw).hexdigest()
            and (raw == expected or os.name == "nt" and raw == expected.replace(b"\n", b"\r\n")),
            "generated torch helper changed")
    del project[key]
    return project, {name: sha256(expected).hexdigest()}


def bound_inventory(tiny, paths):
    return split_generated(source_binding(formal=not tiny, historical_sources=paths))


def check_bound_sources(binding):
    project, generated = bound_inventory(binding["synthetic"], binding["historical_source_paths"])
    require(git_head() == binding["head"] and project == binding["sources"]
            and generated == binding["generated_modules"], "project source or generated helper changed")
    if not binding["synthetic"]:
        candidate_source_binding(binding["head"], project, previous=binding["git_identity"])


def changes(turns):
    previous, count = {}, 0
    for _, speaker, label in turns:
        count += speaker in previous and label != previous[speaker]
        previous[speaker] = label
    return count


def predictions(mode, best_epoch, epochs, best, last):
    return [dict(row, arm=mode, endpoint=endpoint, epoch=epoch, seed=SEED)
            for endpoint, epoch, rows in (("Best", best_epoch, best), ("E30", epochs, last))
            for row in rows]


def reference(run, dev):
    rows = predictions("speaker", int(run["best"]["epoch"]), 30, run["predictions"], run["e30_predictions"])
    for index, row in enumerate(rows):
        did, uid, speaker, position, label = dev[index % len(dev)]
        require([row["dialogue_id"], row["utterance_id"], row["true_label"]] == [did, uid, label]
                and row.setdefault("speaker", speaker) == speaker and row.setdefault("position", position) == position,
                "archived predictions do not match the live development set")
    scores = summarize(rows, ["speaker"], [SEED])["endpoints"]
    values = [scores[key]["arms"]["speaker"]["by_seed"][str(SEED)] for key in ("Best", "E30")]
    require([r["correct"] for r in values] == [697, 642] and values[0]["epoch"] == 8
            and abs(values[0]["weighted_f1"] - 0.7069825506567467) < 1e-10,
            "historical reference differs from the independently reproduced endpoint")
    return rows


def qualify(trial, batch, signature, max_length, *, training_loss=None):
    device = trial.device
    cuda = device.type == "cuda"
    with torch.random.fork_rng(devices=[0] if cuda else []):
        shape = (len(batch["dialogue_ids"]), batch["max_length"])
        inputs, labels = fixture(device, lengths=[shape[1]] * shape[0])
        inputs.pop("availability")
        model = trial.model.train()
        before = rng_digest(device)
        with observe_dropout(model.classifier[4]) as calls:
            model(**inputs)
        require([before, rng_digest(device), calls] == signature, "synthetic dropout pairing differs")
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
        inputs, labels = fixture(device, lengths=[max_length] * (16 if cuda else 2))
        inputs.pop("availability")
        if training_loss is not None:
            loss, counts = training_loss(trial, inputs, labels)
        else:
            output = model(**inputs)
            ce, _ = masked_cross_entropy(output.logits_ta, labels, output.mask)
            losses, counts = objectives(output, labels, ce)
            loss = losses["objective"]
            if trial.trajectory == "transition":
                pair, _ = transition_penalty(output.logits_ta, labels, inputs["speaker_ids_int"], output.mask)
                loss = loss + WEIGHT * pair
        loss.backward()
        require(len(set(counts.values())) == 1 and torch.isfinite(loss)
                and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),
                "synthetic backward failed")
        model.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize(device)
            del moments
            peak = torch.cuda.max_memory_reserved(device)
            require(peak <= torch.cuda.get_device_properties(device).total_memory * .8, "memory budget exceeded")
            return peak
        return 0


def prepare(tiny, head, location, *, qualification, synthetic_turns=False):
    require(head == git_head() and json_identity(yaml.safe_load((ROOT / CONFIG).read_bytes())) == json_identity(PLAN),
            "commit or recipe mismatch")
    native = recipe()
    paths = [CONFIG, "scripts/workflows/benchmarks/role_history.sh"]
    if tiny:
        data_sets = {"train": synthetic("train", 17), "dev": synthetic("dev", 3)}
        for ds in data_sets.values():
            for item in ds.items:
                item["speaker_ids_int"] = item["speaker_ids_int"].clone()
                item["speaker_ids_int"][1] = 0
                if synthetic_turns and len(item["speaker_ids_int"]) >= 4:
                    # Only the turn study needs unequal completed runs before a target.
                    item["speaker_ids_int"][2:4] = torch.tensor([1, 0])
        data, tape, runs, rng, cert = {"synthetic": True}, None, {}, {}, {}
        epochs, new = 2, ARMS
        environment = {"python": sys.version, "torch": str(torch.__version__)}
    else:
        candidate_source_binding(head, bound_inventory(False, paths)[0])
        data_sets, (data, tapes, runs, rng), cert = certified_history(formal_assets(), verify_weights=True)
        tape = tapes[str(SEED)]
        paths += archive_source_paths(cert["five_seed_archive"])
        epochs, new = PLAN["epochs"], ARMS[1:]
        environment = cert["environment"]
    turns = {split: ordered_turns(ds) for split, ds in data_sets.items()}
    counts = {s: (len(d), sum(map(len, d.values()))) for s, d in turns.items()}
    require(set(turns) == {"train", "dev"} and (tiny or counts == COUNTS), "unexpected dataset")
    dev = [[did, uid, speaker, i, label] for did, rows in turns["dev"].items()
           for i, (uid, speaker, label) in enumerate(rows)]
    baseline = [] if tiny else reference(runs[SEED], dev)
    common = dict(data=data, head=head, synthetic=tiny)
    anchor = Routing(data_sets, "speaker", **common, binding="preflight", tape=tape)
    observed = anchor.audit_sampler(epochs=epochs)
    require(tiny or (tape == observed and anchor.initialization == runs[SEED]["identity"]["initialization"]
            and json_identity(dev) == "18c4bbed2ea3cb2e293489a0743e813e9df8729681ca79831bdf0550543b3134"
            and json_identity(turns["train"]) == "02759fe3e25baeb57a9c8b35bf9df021b388af11f7a90e013a4fdfece5b50d32"),
            "population, initialization or schedule changed")
    tape = observed
    support = static_support(turns["train"], tape["train"], formal=not tiny)
    batches = support["batches"]
    for b in batches:
        b["changes"] = sum(changes(turns["train"][did]) for did in b["dialogue_ids"])
    signatures = synthetic_chain(anchor, batches) if tiny else rng[SEED]
    validate_chain(anchor.initialization, signatures, batches)
    require(tiny or (len(batches) == 210 and support["targets"] == 144900 and
            json_identity(signatures) == "c067345ce6241a59668e9534389d898b7ce55330eacb08a05cf63dd75ce87693"),
            "update or random stream budget differs")
    checks = {}
    if qualification:
        checks = {"model": probe(SEED, anchor.device), "peak_reserved_bytes": {},
                  "free_disk_bytes": disk_usage(location).free, "real_forward_calls": 0, "updates": 0}
        require(tiny or checks["free_disk_bytes"] > 1 << 30, "insufficient free disk for checkpoints")
        longest = max(len(row) for split in turns.values() for row in split.values())
        for mode in new:
            trial = Routing(data_sets, mode, **common, binding="preflight", tape=tape)
            checks["peak_reserved_bytes"][mode] = qualify(trial, batches[0], signatures[0], longest)
            require(rng_digest(trial.device) == signatures[0][0], "probe advanced training randomness")
            del trial
    sources, generated = bound_inventory(tiny, paths)
    binding = {**common, "sources": sources, "generated_modules": generated,
               "historical_source_paths": paths, "plan": PLAN,
               "git_identity": {} if tiny else candidate_source_binding(head, sources),
               "native_recipe": native, "initialization": anchor.initialization,
               "history_sha256": json_identity(cert), "reference_sha256": json_identity(baseline),
               "counts": counts, "environment": environment, "epochs": epochs, "hold": HOLD,
               "seed": SEED, "arms": list(ARMS), "new": list(new), "steps_per_epoch": anchor.steps_per_epoch,
               "tape": tape, "batches": batches, "signatures": signatures}
    receipt = {**binding, "binding_sha256": json_identity(binding), "checks": checks}
    options = dict(**common, tape=tape, batches=batches, signatures=signatures, binding=receipt["binding_sha256"])
    return data_sets, options, receipt, baseline
