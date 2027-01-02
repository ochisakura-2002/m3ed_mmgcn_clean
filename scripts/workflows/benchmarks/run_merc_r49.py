"""Read-only MULTIDAG supplement. Run the unmodified R37 scorer, then R49 in a fresh batch."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

from scripts.dev.check_workstream import EXPECTED_REMOTE, WORKSTREAMS
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, git, git_env, git_head, inside, require,
)
from scripts.runtime.multidag_cl_r49.collect import collect
from utils.output_paths import resolve_output_paths


PARENT = Path(WORKSTREAMS["multidag"]["ubuntu"])
BASE = "4979f35a0e6e2f6644a5f184cc79349d13269533"
BRANCH = "feat/multidag-meld-r30"
MODULE = "scripts.workflows.benchmarks.run_merc_r49"
CFG = "configs/multidag_cl/r49/plan.json"
RUNTIME = "scripts/runtime/multidag_cl_r49/"
BENCH = "scripts/workflows/benchmarks/"
TEST = "tests/models/multidag_cl/r49/"
SOURCES = (CFG, BENCH+"merc_r49.sh", BENCH+"run_merc_r49.py",
           *(RUNTIME+k for k in ("history_check.py", "inputs49.py", "run49.py", "switch.py",
                                 "collect.py", "tables.py", "reproduce.py", "source_audit.md", "README.md")))
TESTS = tuple(TEST+"test_"+t+".py" for t in ("stats", "history", "switch", "gate", "batch"))
FROZEN = {
    "best_model.pt": "ccad96aa9da413660963b27799c97077735b86e63824829f28f138bfa8642a65",
    "deploy_state_dict.pt": "f3e7ddf42261683970770cfe78f584b04995f5824e670f41d1217242866ff81f",
    "meld_shared_E16.pt": "0b508bf0493c7a8b3a7ca43ff7cc994799cf8bd3afc61904b5ae819ec9120f98",
    "receipt.json": "1ac0a2c25e8ae8093947f0d4311dd66dcfbd72319abf06e1a57656fb44d4e058",
}


def fingerprint(folder):
    """Only digest bytes in the original R16 folder. Never deserialize or write there."""
    seen = {}
    for name in FROZEN:
        path = folder / name
        try:
            if path.resolve() != path or not path.is_file() or not 0 < path.stat().st_size <= 128 << 20:
                seen[name] = "missing_or_unsafe"
            else:
                seen[name] = sha256(path.read_bytes()).hexdigest()
        except OSError:
            seen[name] = "unreadable"
    return seen


def frozen_report(before, after):
    status = "PASS" if before == after == FROZEN else ("CHANGED" if before != after else "UNVERIFIED")
    return dict(status=status, before=before, after=after, expected=FROZEN, deserialized=False)


def additions(diff):
    expected = {"A\t"+k for k in (*SOURCES, *TESTS)}
    require(len(diff) == len(expected) and set(diff) == expected, "expected only the registered R49 additions")


def guard(head):
    """Same registered R30 sibling and origin. All files through R37 must be unchanged."""
    require(sys.platform.startswith("linux") and ROOT == PARENT.with_name("m3ed_mmgcn_meld_r30")
            and ROOT.resolve() == ROOT == Path.cwd() and git_head() == head, "wrong R49 checkout or HEAD")
    require(git("symbolic-ref", "--short", "HEAD").decode().strip() == BRANCH
            and git("remote", "get-url", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and git("remote", "get-url", "--push", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and Path(git("rev-parse", "--git-common-dir").decode().strip()).resolve() == PARENT/".git",
            "wrong R49 branch, remote or shared repository")
    path = "scripts/dev/check_workstream.py"
    require(inside(PARENT/path, PARENT).read_bytes() == git("show", BASE+":"+path), "original guard changed")
    subprocess.run([sys.executable, "-B", path, "multidag"], cwd=PARENT, env=git_env(), check=True)
    git("merge-base", "--is-ancestor", BASE, head)
    additions(git("diff", "--name-status", "--no-renames", BASE, head).decode().splitlines())
    require(not git("status", "--porcelain=v1", "--untracked-files=normal"), "dirty R49 worktree")
    sources = {k: sha256(inside(ROOT/k, ROOT).read_bytes()).hexdigest() for k in SOURCES}
    binding = candidate_source_binding(head, sources)
    return dict(head=head, base=BASE, tree=binding["tree"], sources=sources)


def stage(repo, work, record):
    """Copy only Git-bound executable sources. Historical tables are reconstructed at runtime."""
    require(work.resolve() == work and not work.exists(), "existing kit")
    work.mkdir()
    for rel in SOURCES:
        src = repo / rel
        body = src.read_bytes()
        require(sha256(body).hexdigest() == record["sources"][rel], "R49 source changed")
        with (work / src.name).open("xb") as f:
            f.write(body)
    with (work/"git_receipt.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


def batch_dir(batch):
    require(re.fullmatch(r"r49_[a-zA-Z0-9]{8}", batch), "invalid batch")
    base = inside(ROOT/"outputs", ROOT)
    paths = resolve_output_paths(output_base=base, experiment_date="20270102",
                                 experiment_group="merc_r49", batch_id=batch)
    return inside(paths.analysis_root, base)


def fusion(head, folder):
    import torch
    from scripts.runtime.multidag_cl_r37_meld import protocol
    from scripts.workflows.benchmarks.run_merc_r37_meld import execute
    # Preserve R37's pinned R35 and R36 inputs and original receipt checks.
    # A new analysis directory also works when an earlier R37 ZIP already exists.
    require(not (folder/"r37_meld.zip").exists(), "existing R37 batch")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, paths36, paths35 = protocol.paths_for(inside(ROOT/"outputs", ROOT))
    dest = SimpleNamespace(experiment_root=folder, analysis_root=folder)
    info = execute(dest, paths36, paths35, protocol.receipt(head), protocol.inputs(paths35))
    require(info["forwards"] == info["updates"] == info["fits"] == 0, "R37 budget changed")
    print("R37_MELD_COMPLETE", info["sha256"], flush=True)


def worker(head, batch, folder, record):
    require(folder.is_dir() and not any(folder.iterdir()), "batch must be new and empty")
    frozen = PARENT/"outputs/20261222/merc_paper_validation/frozen_r16"
    before = fingerprint(frozen)
    print("R16_BEFORE", "PASS" if before == FROZEN else "UNVERIFIED", flush=True)
    kit = folder/"kit"
    stage(ROOT, kit, record)
    print("BEGIN 1/2 R37 MELD Dev", flush=True)
    cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    rc37 = subprocess.run([sys.executable, "-B", "-m", MODULE, "fusion", head, batch], env=cpu).returncode
    print("END 1/2 R37 exit", rc37, flush=True)
    require(guard(head) == record, "R49 source drift")
    print("BEGIN 2/2 R49 P0 P1 P2 Dev", flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    rc49 = subprocess.run([sys.executable, "-B", str(kit/"run49.py"),
                           str(folder/"r49_supplement"), "--head", head], env=env).returncode
    print("END 2/2 R49 exit", rc49, flush=True)
    frozen_check = frozen_report(before, fingerprint(frozen))
    print("R16_AFTER", frozen_check["status"], flush=True)
    require(guard(head) == record, "R49 source drift")
    info = collect(folder, folder/"r37_meld.zip", rc37, rc49, frozen_check)
    if not info["complete"]:
        raise SystemExit(3)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("run", "fusion"))
    ap.add_argument("head")
    ap.add_argument("batch")
    args = ap.parse_args()
    require(re.fullmatch("[a-f0-9]{40}", args.head), "invalid revision")
    record = guard(args.head)
    folder = batch_dir(args.batch)
    if args.action == "fusion":
        fusion(args.head, folder)
    else:
        worker(args.head, args.batch, folder, record)


if __name__ == "__main__":
    main()
