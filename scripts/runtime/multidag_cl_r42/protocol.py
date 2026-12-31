"""R42 session isolation, authenticated input and worktree checks."""
import json
from math import ceil
from pathlib import Path
import subprocess
import sys

from scripts.analysis.models.multidag_cl.post_ph.internal_protocol import metadata
from scripts.dev.check_workstream import EXPECTED_REMOTE
from scripts.runtime.multidag_cl_meld_tuning import evidence as base
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, git, git_env, git_head, inside, require,
)
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, check_bound_sources
from scripts.runtime.multidag_cl_seed_study import evidence as study
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from scripts.runtime.multidag_cl_supplement import inputs, replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import training

CONFIG = "configs/multidag_cl/r42/plan.json"
RUNNER = "scripts/workflows/benchmarks/run_merc_r42.py"
ENTRY = "scripts/workflows/benchmarks/review_r42.sh"
R34 = "441dbf56a36d013ead287539c1c67d0feae26a98"
PLAN_SHA = "73bd4a5caf0985b6400ce9c549ed722679cb98696109c2bf124632368d05b2af"


def guard(head):
    parent = base.PARENT
    require(sys.platform.startswith("linux") and ROOT == parent.with_name("m3ed_mmgcn_meld_r30")
            and ROOT.resolve() == ROOT == Path.cwd() and git_head() == head, "wrong independent checkout")
    require(git("symbolic-ref", "--short", "HEAD").decode().strip() == base.BRANCH
            and git("remote", "get-url", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and Path(git("rev-parse", "--git-common-dir").decode().strip()).resolve() == parent/".git",
            "unexpected branch, remote or shared repository")
    path = "scripts/dev/check_workstream.py"
    require(inside(parent/path, parent).read_bytes() == git("show", base.BASE+":"+path),
            "original workstream guard changed")
    subprocess.run([sys.executable, "-B", path, "multidag"], cwd=parent, env=git_env(), check=True)
    git("merge-base", "--is-ancestor", R34, head)
    additions = git("diff", "--name-status", R34, head).decode().splitlines()
    prefixes = tuple(p + r + "/" for r in ("r42", "r35") for p in
                     ("scripts/runtime/multidag_cl_", "tests/models/multidag_cl/", "configs/multidag_cl/"))
    entries = {ENTRY, RUNNER, "scripts/workflows/benchmarks/text_r35.sh",
               "scripts/workflows/benchmarks/run_merc_r35.py", "scripts/workflows/benchmarks/r42_r35.sh"}
    require(additions and all(line.startswith("A\t") and (line[2:] in entries or line[2:].startswith(prefixes))
                              for line in additions), "unexpected changes from R34")
    require(not git("status", "--porcelain=v1", "--untracked-files=normal") and git_head() == head,
            "independent working tree changed")


def recipe():
    require(sha256_file(ROOT/CONFIG) == PLAN_SHA, "R42 plan changed")
    plan = json.loads((ROOT/CONFIG).read_bytes())
    require(plan["seeds"] == list(SEEDS) and plan["test"] == "HOLD" and not plan["allow_combined_meld"]
            and list(plan["tasks"].values()) == [[d, m] for d, modes in training.MODES.items() for m in modes],
            "R42 registration differs")
    return plan


def inspect_dialogue(row, split):
    did, ids, sp = row["dialogue_id"], row["utterance_ids"], row["speaker_ids_int"].tolist()
    require(row["split"] == split and len(ids) == len(set(ids)) == len(sp) == len(row["labels"]) > 0,
            "IEMOCAP dialogue identity changed")
    actors = set()
    for uid, sid in zip(ids, sp):
        t = metadata(uid, did)
        require(sid in (0, 1) and t["speaker"] == "FM"[sid], "turn speaker differs from feature row")
        actors.add(t["speaker_id"])
    return actors


def restrict(splits, tiny=False):
    """Inspect identity fields only. Never compute normalization from excluded or outer rows."""
    require(set(splits) == {"train", "dev"}, "expected IEMOCAP Train/Dev")
    groups = {key: [] for key in ("train", "excluded", "dev")}
    actors = {key: set() for key in groups}
    seen = set()
    for split in ("train", "dev"):
        for i, row in enumerate(splits[split]):
            did = row["dialogue_id"]
            require(did not in seen, "duplicate dialogue across splits")
            seen.add(did)
            exclude = (i == 0 if tiny else did.startswith("Ses04")) and split == "train"
            kind = "excluded" if exclude else split
            groups[kind].append(row)
            if not tiny:
                actors[kind].update(inspect_dialogue(row, split))
    counts = {k: [len(v), sum(len(r["labels"]) for r in v)] for k, v in groups.items()}
    require(all(v[0] > 0 for v in counts.values()), "empty R42 split")
    if not tiny:
        expected = recipe()["iemocap"]
        require(all(counts[k] == expected[k] for k in groups)
                and actors["excluded"] == actors["dev"] == {"Ses04F", "Ses04M"}
                and actors["train"] == {f"Ses0{n}{s}" for n in (1, 2, 3) for s in "FM"},
                "session membership, counts or actors changed")
    audit = dict(counts=counts, actors={k: len(v) for k, v in actors.items()},
                 actor_overlap=len(actors["train"] & actors["dev"]), dialogue_overlap=0,
                 split_sha256={k: mr.digest([r["dialogue_id"] for r in v]) for k,v in groups.items()})
    return {k: groups[k] for k in ("train", "dev")}, audit


def prepare(root, tiny):
    plan = recipe()
    if tiny:
        rec, data, _, _, _ = study.inputs_for(True, root, False, seeds=(42, 100))
        rec["supplement_inputs"] = dict(stage="meld", meld=dict(status="SYNTHETIC"),
                                        iemocap=dict(status="SYNTHETIC"))
    else:
        path = inside(ROOT / inputs.MELD_PROJECTION / "manifest.json", base.PARENT.parent)
        require(sha256_file(path) == base.PROJECTION_SHA, "unapproved MELD projection")
        frozen = base.stage()
        rec, data, _ = inputs.prepare(False, root, replay.ARCHIVE, dataset="meld")
        require(rec["frozen"] == frozen and rec["supplement_inputs"]["meld"]["manifest_sha256"]
                == base.PROJECTION_SHA, "R16 or input changed")
    data["iemocap"], audit = restrict(data["iemocap"], tiny)
    info = rec["iemocap"]
    info["counts"]["train"] = audit["counts"]["train"]
    info["steps"] = ceil(len(data["iemocap"]["train"]) / info["batch_size"])
    # Only Dev row order is needed. Drop the old full-set sampler and update signatures.
    rec["tape"] = {"dev": {"1": rec["tape"]["dev"]["1"]}}
    rec["streams"] = {str(s): {"signatures": []} for s in rec["seed_list"]}
    rec.pop("signatures", None)
    paths = sorted(set(rec["sources"]) | {CONFIG, ENTRY, RUNNER})
    files, generated = bound_inventory(tiny, paths)
    rec.update(r42=plan, isolation=audit, input_binding=rec.pop("binding_sha256"), historical_source_paths=paths,
               sources=files, generated_modules=generated,
               git_identity={} if tiny else candidate_source_binding(rec["head"], files))
    rec["binding_sha256"] = mr.digest(rec)
    rec = training.bind(rec)
    job = rec["r42_training"]
    require(tiny or (job["max_fits"] == plan["fits"] and job["max_updates"] == plan["updates"]),
            "R42 budget changed")
    check_bound_sources(rec)
    return rec, data
