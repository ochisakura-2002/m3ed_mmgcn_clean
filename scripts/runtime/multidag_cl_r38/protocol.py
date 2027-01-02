"""R38 runs on the separate MELD tree. R35 and R36 inputs are read-only."""
from hashlib import sha256
from importlib.metadata import version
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
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.run_merc_r35 import token_digest
from scripts.runtime.multidag_cl_r37_meld import protocol as previous
from utils.output_paths import resolve_output_paths
from . import analysis, fusion, replay, text

CONFIG = "configs/multidag_cl/r38/plan.json"
RUNNER = "scripts/workflows/benchmarks/run_merc_r38.py"
ENTRY = "scripts/workflows/benchmarks/meld_r38.sh"
PLAN_SHA = "363f762db32d16d805d07fc430c2b8286daf6be7146c8e0172e72af5b2c4f28e"
NEW = (CONFIG, ENTRY, RUNNER, *("scripts/runtime/multidag_cl_r38/" + name + ".py"
                               for name in ("analysis", "fusion", "protocol", "replay", "text", "training")))


def guard(head):
    """Only R38 additions may follow the audited joint R37 and R49 commit."""
    parent = Path(WORKSTREAMS["multidag"]["ubuntu"])
    require(sys.platform.startswith("linux") and ROOT == parent.with_name("m3ed_mmgcn_meld_r30")
            and ROOT.resolve() == ROOT == Path.cwd() and git_head() == head, "wrong R38 checkout or HEAD")
    require(git("symbolic-ref", "--short", "HEAD").decode().strip() == "feat/multidag-meld-r30"
            and git("remote", "get-url", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and git("remote", "get-url", "--push", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and Path(git("rev-parse", "--git-common-dir").decode().strip()).resolve() == parent/".git",
            "wrong R38 branch, remote or shared repository")
    path = "scripts/dev/check_workstream.py"
    require(inside(parent/path, parent).read_bytes() == git("show", replay.R37_HEAD+":"+path),
            "registered workstream guard changed")
    subprocess.run([sys.executable, "-B", path, "multidag"], cwd=parent, env=git_env(), check=True)
    git("merge-base", "--is-ancestor", replay.R37_HEAD, head)
    diff = git("diff", "--name-status", "--no-renames", replay.R37_HEAD, head).decode().splitlines()
    tests = {"tests/models/multidag_cl/r38/test_"+name+".py"
             for name in ("analysis38", "fit", "replay", "workflow38", "fusion")}
    require(set(diff) == {"A\t"+p for p in set(NEW) | tests},
            "unexpected changes from R37")
    require(not git("status", "--porcelain=v1", "--untracked-files=normal") and git_head() == head,
            "independent working tree changed")


def recipe():
    raw = inside(ROOT/CONFIG, ROOT).read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == PLAN_SHA, "R38 plan changed")
    p = json.loads(raw)
    ref = previous.recipe()
    require(p["test"] == "HOLD" and p["seeds"] == list(assets.SEEDS)
            and p["train"] == list(assets.COUNTS["train"]) and p["dev"] == list(assets.COUNTS["dev"])
            and p["labels"] == list(assets.LABELS)
            and all(p[k] == ref[k] for k in ("r35_head", "r35_sha256", "r36_head", "r36_sha256", "endpoints"))
            and p["r37_head"] == replay.R37_HEAD and p["r37_sha256"] == replay.R37_SHA
            and p["historical_probability_weights_pct"] == ref["probability_weights_pct"]
            and p["historical_order"] == ref["fusion_input_order"], "R38 lineage drift")
    require(p["modes"] == list(text.MODES) and p["tokens"] == text.LIMITS and text.WIDE_TURNS == 12
            and p["class_power"] == text.FOCUS_POWER and text.SURPRISE == fusion.S == analysis.SURPRISE
            and p["auxiliary_coefficient"] == text.AUX_WEIGHT
            and (p["epochs"], p["batch"], p["micro"], p["encoder_lr"], p["head_lr"], p["warmup"],
                 p["weight_decay"]) == (text.EPOCHS, text.EFFECTIVE_BATCH, text.MICRO_BATCH, text.LR,
                                       text.HEAD_LR, text.WARMUP, text.WEIGHT_DECAY)
            and p["fits"] == len(p["seeds"])*len(p["modes"])
            and p["updates"] == p["epochs"]*p["fits"]*p["updates_per_epoch"], "R38 budget drift")
    require(p["history"] == list(fusion.OLD) and p["zero"] == list(fusion.ZERO)
            and p["enhanced"] == list(fusion.ADDED) and p["primary_candidate"] == fusion.PRIMARY
            and p["controls"] == list(fusion.REFS) == list(analysis.REFS)
            and p["minimum_runner_up_ratio"] == fusion.MIN_RATIO
            and p["objectives_wf1_pct"] == list(analysis.TARGETS)
            and (p["bootstrap"]["seed"], p["bootstrap"]["draws"]) == (analysis.BOOT_SEED, analysis.REPS),
            "R38 analysis drift")
    return p


def paths_for(base):
    paths = resolve_output_paths(output_base=base, experiment_date="20270102",
                                 experiment_group="merc_r38", batch_id="r38_meld")
    for path in (paths.experiment_root, paths.runs_root, paths.manifest_root, paths.analysis_root):
        inside(path, base)
    return paths, *previous.previous.paths_for(base)


def source_files():
    names = (*NEW, "scripts/runtime/multidag_cl_r49/reproduce.py")
    return {**previous.source_files(), **{p: sha256_file(inside(ROOT/p, ROOT)) for p in names}}


def inputs(old):
    return previous.previous.inputs(old)


def receipt(head):
    sources = source_files()
    require(candidate_source_binding(head, sources)["candidate_verified"], "unbound R38 code")
    cfg = recipe()
    env = dict(python=sys.version.split()[0], torch=str(torch.__version__), cuda=torch.version.cuda,
               packages={p:version(p) for p in ("numpy", "transformers", "tokenizers", "safetensors", "huggingface-hub")},
               gpu=torch.cuda.get_device_name(0), threads=torch.get_num_threads(),
               deterministic=torch.are_deterministic_algorithms_enabled())
    require(env["packages"]["transformers"] == "4.49.0" and env["deterministic"], "R35 runtime required")
    return dict(schema=cfg["schema"], plan=cfg, assets=assets.HASHES, environment=env, sources=sources,
                head=head, synthetic=False, hold=HOLD)


def smoke(root, data, proof, device):
    """Bind each input before training and test a full-width synthetic microbatch."""
    tr, dev, yt, yd, _ = data
    require(len(tr) == len(yt) == 9989 and len(dev) == len(yd) == 1109, "MELD coverage changed")
    tok, model, _ = text.build(root/"roberta", 42, device)
    params = sum(p.numel() for p in model.parameters())
    require(params == 124651015, "unexpected text parameter count")
    ids = {mode: [token_digest(text.encode(tok, rows, mode)) for rows in (tr, dev)] for mode in text.MODES}
    require(ids["surprise_aux"] == proof["r36"]["token_digests"]["long192"]
            and ids == recipe()["token_sha256"], "R38 token or alignment mismatch")
    model.train()
    fake = torch.full((text.MICRO_BATCH, text.MAX_TOKENS), 42, dtype=torch.long, device=device)
    loss = model(input_ids=fake, attention_mask=torch.ones_like(fake), labels=torch.arange(len(fake), device=device)).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    require(torch.isfinite(loss), "non-finite R38 GPU probe")
    return dict(parameters=params, token_digests=ids, synthetic_shape=list(fake.shape), backward=1, updates=0)
