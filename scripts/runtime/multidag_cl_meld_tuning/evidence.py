"""Bind an isolated MULTIDAG worktree to the unchanged R29 base and R16 evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import torch

from scripts.dev.check_workstream import WORKSTREAMS, EXPECTED_REMOTE
from scripts.runtime.multidag_cl_paper_validation import freeze
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, git, git_env, git_head, inside, require,
)
from scripts.runtime.multidag_cl_role_history.evidence import bound_inventory, check_bound_sources
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from scripts.runtime.multidag_cl_supplement import inputs, replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import r31, r32, r33, r34, r34_ema, training

BASE = "5b5b7f07d5ea78eab8b8db60f73914d4971c1f2c"
BRANCH = "feat/multidag-meld-r30"
PARENT = Path(WORKSTREAMS["multidag"]["ubuntu"])
ENTRY = "scripts/workflows/benchmarks/meld_tuning.sh"
RUNNER = "scripts/workflows/benchmarks/run_merc_meld_tuning.py"
CONFIG = "configs/multidag_cl/meld_tuning/plan.json"
R37_CONFIG = "configs/multidag_cl/r37/plan.yaml"
R37_RUNNER = "scripts/workflows/benchmarks/run_merc_r37.py"
PLAN_SHA = "898694fdef6b768856b6cea9bd880c696094daf15f428ed73108ab989ef1ec86"
PROJECTION_SHA = "984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159"
FROZEN = "0eec4b9538fe144c57d39e294db9406e81706aefda603a2aed0a78b4c75ad4b7"


def guard(head):
    """Check both the original registered checkout and the new R30 sibling."""
    require(sys.platform.startswith("linux") and ROOT == PARENT.with_name("m3ed_mmgcn_meld_r30")
            and ROOT.resolve() == ROOT == Path.cwd() and git_head() == head, "wrong R30 checkout")
    require(git("symbolic-ref", "--short", "HEAD").decode().strip() == BRANCH
            and git("remote", "get-url", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and Path(git("rev-parse", "--git-common-dir").decode().strip()).resolve() == PARENT/".git",
            "unexpected R30 branch, remote or shared repository")
    entries = git("worktree", "list", "--porcelain").decode().split("\n\n")
    require(any("worktree " + str(ROOT) in e.splitlines() and
                "branch refs/heads/" + BRANCH in e.splitlines() for e in entries), "unregistered worktree")
    guard_script = "scripts/dev/check_workstream.py"
    require(inside(PARENT / guard_script, PARENT).read_bytes() == git("show", BASE + ":" + guard_script),
            "original workstream guard changed")
    subprocess.run([sys.executable, "-B", guard_script, "multidag"], cwd=PARENT, env=git_env(), check=True)
    git("merge-base", "--is-ancestor", BASE, head)
    additions = git("diff", "--name-status", BASE, head).decode().splitlines()
    prefixes = ("scripts/runtime/multidag_cl_meld_tuning/", "tests/models/multidag_cl/meld_tuning/")
    prefixes += ("scripts/runtime/multidag_cl_r37/", "tests/models/multidag_cl/r37/")
    allowed = {CONFIG, ENTRY, RUNNER, r31.CONFIG, r31.ENTRY, r32.CONFIG, r32.ENTRY,
               r33.CONFIG, r33.ENTRY, r34.CONFIG, r34.ENTRY, R37_CONFIG, R37_RUNNER}
    require(additions and all(line.startswith("A\t") and (line[2:] in allowed or line[2:].startswith(prefixes))
                              for line in additions), "unexpected changes from baseline")
    require(not git("status", "--porcelain=v1", "--untracked-files=normal") and git_head() == head,
            "R30 working tree changed")


def recipe(tiny, *, local=False, refine=False, expand=False, generalize=False):
    plan = json.loads((ROOT / CONFIG).read_bytes())
    require(mr.digest(plan) == PLAN_SHA and not plan["allow_combined_meld"] and plan["test"] == "HOLD"
            and plan["arms"]["baseline"] == training.BASELINE and
            sorted(plan["screen_seeds"] + plan["confirm_seeds"]) == list(SEEDS), "R30 plan drift")
    require(sum((local, refine, expand, generalize)) <= 1, "choose just one experiment")
    if generalize:
        return r34.recipe(plan, tiny)
    if expand:
        return r33.recipe(plan, tiny)
    if refine:
        return r32.recipe(plan, tiny)
    if local:
        return r31.recipe(plan, tiny)
    if tiny:
        plan.update(screen_seeds=[42], confirm_seeds=[], top_k=1, fits=3, updates=12, epochs=2,
                    updates_per_epoch=2, batch_size=3, synthetic=True)
        plan["arms"] = {k:plan["arms"][k] for k in ("baseline", "lr_low", "drop_low")}
    return plan


def stage_file(source, destination, sha, max_bytes):
    """Copy authenticated bytes to the separate checkout once. No overwrites or symlinks."""
    require(source.resolve() == source and source.is_file() and 0 < source.stat().st_size <= max_bytes
            and sha256_file(source) == sha, "missing or changed reference: " + str(source))
    require(destination.resolve() == destination, "unexpected reference path")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as f:
            part = Path(f.name)
            f.write(source.read_bytes())
            f.flush()
            os.fsync(f.fileno())
        try:
            require(sha256_file(part) == sha, "reference changed during copy")
            os.link(part, destination)
        finally:
            part.unlink()
        destination.chmod(0o400)
    require(destination.is_file() and sha256_file(destination) == sha, "existing R30 reference differs")


def stage():
    """Legacy validators require exact checkout-relative paths for R19 and frozen_r16."""
    source = inside(PARENT / freeze.DEST.relative_to(ROOT), PARENT)
    receipt = inside(source / "receipt.json", source)
    require(receipt.is_file() and receipt.stat().st_size <= 16384, "missing R16 receipt")
    frozen = json.loads(receipt.read_bytes())
    require(mr.digest(frozen) == FROZEN, "R16 receipt drift")
    for name, digest in dict(frozen["files"], **{"receipt.json":sha256_file(receipt)}).items():
        stage_file(source / name, inside(freeze.DEST / name, ROOT), digest, 128 << 20)
    stage_file(inside(PARENT / replay.ARCHIVE.relative_to(ROOT), PARENT),
               inside(replay.ARCHIVE, ROOT), inputs.ARCHIVE_SHA256, 64 << 20)
    require(json.loads((freeze.DEST / "receipt.json").read_bytes()) == frozen, "R16 receipt copy mismatch")
    return frozen


def prepare(tiny, root, projection_sha, *, local=False, refine=False, expand=False, generalize=False):
    plan = recipe(tiny, local=local, refine=refine, expand=expand, generalize=generalize)
    if not tiny:
        manifest = inside(ROOT / inputs.MELD_PROJECTION / "manifest.json", PARENT.parent)
        require(manifest.is_file() and manifest.stat().st_size <= 16384
                and sha256_file(manifest) == projection_sha == PROJECTION_SHA,
                "missing MELD Train/Dev projection or unapproved manifest SHA256")
        frozen = stage()
    rec, data, opts = inputs.prepare(tiny, root, replay.ARCHIVE, dataset="meld")
    if not tiny:
        require(rec["frozen"] == frozen and rec["supplement_inputs"]["meld"]["manifest_sha256"] == projection_sha,
                "R16 or approved projection differs from receipt")
    require(set(data["meld"]) == {"train","dev"} and rec["meld"]["steps"] == plan["updates_per_epoch"]
            and rec["meld"]["epochs"] == plan["epochs"] and rec["meld"]["batch_size"] == plan["batch_size"]
            and rec["seed_list"] == sorted(plan["screen_seeds"] + plan["confirm_seeds"]), "budget mismatch")
    extra = {CONFIG, ENTRY, RUNNER, freeze.CONFIG}
    if refine:
        extra.update((r32.CONFIG, r32.ENTRY))
    if expand:
        extra.update((r32.CONFIG, r33.CONFIG, r33.ENTRY))
    if generalize:
        extra.update((r32.CONFIG, r34.CONFIG, r34.ENTRY))
    if local or refine or expand or generalize:
        extra.update((r31.CONFIG, r31.ENTRY))
        rec["meld_train_counts"] = r31.train_counts(data["meld"]["train"], rec["meld"], tiny)
    rec["r34" if generalize else "r33" if expand else "r32" if refine else "r31" if local else "r30"] = plan
    paths = sorted(set(rec["sources"]) | extra)
    files, generated = bound_inventory(tiny, paths)
    parent = rec.pop("binding_sha256")
    rec.update(input_binding=parent, historical_source_paths=paths, sources=files,
               generated_modules=generated, git_identity={} if tiny else candidate_source_binding(rec["head"], files))
    rec["binding_sha256"] = mr.digest(rec)
    opts["binding"] = rec["binding_sha256"]
    check_bound_sources(rec)
    return rec, data, opts


def probe(rec, data, device):
    """Exercise each registered training loss and head with synthetic values, no updates."""
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    n = max(len(row["labels"]) for row in data["train"])
    b = rec["meld"]["batch_size"]
    with torch.random.fork_rng(devices=[0] if gpu else []):
        torch.manual_seed(2026)
        mask = torch.ones((b,n), device=device, dtype=torch.bool)
        args = dict(mask=mask, speakers=torch.arange(n, device=device)[None].expand(b,n).contiguous() % 9)
        for name, width in inputs.WIDTHS.items():
            args[name] = torch.randn(b,n,width,device=device)
        labels = torch.arange(b*n,device=device).reshape(b,n) % 7
        arms = r31.plan_of(rec)["arms"]
        for mode in sorted(arms):
            model = training.build(rec, mode, rec["seed_list"][0]).train().to(device)
            decay = arms[mode].get("ema")
            ema = r34_ema.EMA(model, decay) if decay else None
            slots = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            loss = training.objective_for(rec, arms[mode], model, args, labels, 0)
            loss.backward()
            grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            require(grads and torch.isfinite(loss) and torch.isfinite(torch.stack(grads)).all(),
                    "synthetic shape probe failed: " + mode)
            if ema is not None:
                # Dry-run the shadow copy and averaging kernels, without any optimizer step.
                ema.update(model)
                ema.update(model)
            del loss, grads, slots, model, ema
    peak = torch.cuda.max_memory_reserved(device) if gpu else 0
    require(rec["synthetic"] or (gpu and peak <= torch.cuda.get_device_properties(device).total_memory * .8),
            "memory budget exceeded")
    return dict(peak_bytes=peak, shape=[b,n], backward=len(arms), updates=0)
