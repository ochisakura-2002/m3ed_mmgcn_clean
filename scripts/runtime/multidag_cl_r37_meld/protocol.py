"""R37 operates only on the independent MELD tree and existing private R35/R36 files."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.dev.check_workstream import EXPECTED_REMOTE, WORKSTREAMS
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, git, git_env, git_head, inside, require,
)
from scripts.runtime.multidag_cl_r35 import assets
from scripts.runtime.multidag_cl_r36 import protocol as previous
from scripts.runtime.multidag_cl_r36 import replay
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from utils.output_paths import resolve_output_paths
from . import analysis

CONFIG = "configs/multidag_cl/r37_meld/plan.json"
ENTRY = "scripts/workflows/benchmarks/meld_r37.sh"
RUNNER = "scripts/workflows/benchmarks/run_merc_r37_meld.py"
NEW = (CONFIG, ENTRY, RUNNER, *("scripts/runtime/multidag_cl_r37_meld/" + n + ".py"
                               for n in ("analysis", "protocol", "verify")))
PLAN_SHA = "eb6b77463f6b55ac8432933fdb0983ccd8f17c9aadc328c610292624f7d82059"
R36_HEAD = "ff8a0b065d1667dddaa695598b49215aa50f261d"
R36_SHA = "a0d92d6aff7ab766ce4180647de62c666c6ac69e04dfa6b3cb3bfb1b81c91076"
INPUTS = {k: v for k, v in assets.HASHES.items() if k.startswith("input/")}


def guard(head):
    parent = Path(WORKSTREAMS["multidag"]["ubuntu"])
    require(sys.platform.startswith("linux") and ROOT == parent.with_name("m3ed_mmgcn_meld_r30")
            and ROOT.resolve() == ROOT == Path.cwd() and git_head() == head, "wrong R37 checkout or HEAD")
    require(git("symbolic-ref", "--short", "HEAD").decode().strip() == "feat/multidag-meld-r30"
            and git("remote", "get-url", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and Path(git("rev-parse", "--git-common-dir").decode().strip()).resolve() == parent/".git",
            "wrong R37 branch, remote or shared repository")
    path = "scripts/dev/check_workstream.py"
    require(inside(parent/path, parent).read_bytes() == git("show", R36_HEAD+":"+path),
            "registered workstream guard changed")
    subprocess.run([sys.executable, "-B", path, "multidag"], cwd=parent, env=git_env(), check=True)
    git("merge-base", "--is-ancestor", R36_HEAD, head)
    diff = git("diff", "--name-status", "--no-renames", R36_HEAD, head).decode().splitlines()
    require(set(NEW) <= {line[2:] for line in diff}
            and all(line.startswith("A\t") and (line[2:] in NEW or
                    line[2:].startswith("tests/models/multidag_cl/r37_meld/")) for line in diff),
            "unexpected changes from R36")
    require(not git("status", "--porcelain=v1", "--untracked-files=normal") and git_head() == head,
            "independent working tree changed")


def recipe():
    raw = inside(ROOT/CONFIG, ROOT).read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == PLAN_SHA, "R37 plan changed")
    cfg = json.loads(raw)
    require(cfg["test"] == "HOLD" and cfg["dev"] == list(assets.COUNTS["dev"])
            and cfg["seeds"] == list(assets.SEEDS) and cfg["labels"] == list(assets.LABELS)
            and cfg["r35_head"] == replay.R35_HEAD and cfg["r35_sha256"] == replay.R35_SHA
            and cfg["r36_head"] == R36_HEAD and cfg["r36_sha256"] == R36_SHA
            and cfg["fusion_input_order"] == list(analysis.ORDER)
            and cfg["control_weights_pct"] == analysis.CONTROLS
            and cfg["probability_weights_pct"] == analysis.MIXES
            and cfg["own_recipe"] == analysis.OWN and cfg["endpoints"] == ["best", "last"]
            and cfg["fusion_combinations_both_endpoints"] == 2*len(analysis.MIXES)*len(cfg["seeds"])
            and cfg["control_matrices_both_endpoints"] == 2*len(analysis.CONTROLS)*len(cfg["seeds"])
            and cfg["fits"] == cfg["updates"] == cfg["forwards"] == 0, "R37 recipe drift")
    return cfg


def paths_for(base):
    paths = resolve_output_paths(output_base=base, experiment_date="20270102",
                                 experiment_group="merc_r37_meld", batch_id="r37_meld")
    for p in (paths.experiment_root, paths.analysis_root, paths.manifest_root):
        inside(p, base)
    return paths, *previous.paths_for(base)


def inputs(old):
    # The R35 loader authenticates the Train/Dev CSVs and shared JSON, checks Dev keys,
    # labels and row order, and never touches the tokenizer or checkpoint directory.
    for root in (old.experiment_root/"private", ROOT.parent/assets.NAME):
        if assets._present(root, ("input",)) == set(INPUTS):
            return assets.load(root)
    raise FileNotFoundError("Restore R35 private/input or R21_MELD_only/input on this host")


def source_files():
    return {**previous.source_files(), **{p: sha256_file(inside(ROOT/p, ROOT)) for p in NEW}}


def receipt(head):
    sources = source_files()
    require(candidate_source_binding(head, sources)["candidate_verified"], "unbound R37 code")
    cfg = recipe()
    env = dict(python=sys.version.split()[0], torch=str(torch.__version__), device="cpu",
               threads=torch.get_num_threads(), deterministic=torch.are_deterministic_algorithms_enabled())
    return dict(schema=cfg["schema"], plan=cfg, inputs=INPUTS, head=head, sources=sources,
                environment=env, synthetic=False, hold=HOLD)
