"""R36 uses only a pinned R35 return and a verified, read-only MELD text tree."""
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
from utils.output_paths import resolve_output_paths
from . import analysis, replay, text

CONFIG = "configs/multidag_cl/r36/plan.json"
RUNNER = "scripts/workflows/benchmarks/run_merc_r36.py"
ENTRY = "scripts/workflows/benchmarks/meld_r36.sh"
PLAN_SHA = "ffa085d041d54f3b436959b9649c94f6a859e201d9ee477b0afc974a22fc937f"
NEW = (CONFIG, ENTRY, RUNNER, *("scripts/runtime/multidag_cl_r36/" + name + ".py"
                               for name in ("analysis", "protocol", "replay", "text", "training")))


def guard(head):
    """Only R36 additions on the separate MELD branch may follow the audited R35 commit."""
    parent = Path(WORKSTREAMS["multidag"]["ubuntu"])
    require(sys.platform.startswith("linux") and ROOT == parent.with_name("m3ed_mmgcn_meld_r30")
            and ROOT.resolve() == ROOT == Path.cwd() and git_head() == head, "wrong R36 checkout or HEAD")
    require(git("symbolic-ref", "--short", "HEAD").decode().strip() == "feat/multidag-meld-r30"
            and git("remote", "get-url", "--all", "origin").decode().splitlines() == [EXPECTED_REMOTE]
            and Path(git("rev-parse", "--git-common-dir").decode().strip()).resolve() == parent/".git",
            "wrong R36 branch, remote or shared repository")
    path = "scripts/dev/check_workstream.py"
    require(inside(parent/path, parent).read_bytes() == git("show", replay.R35_HEAD+":"+path),
            "registered workstream guard changed")
    subprocess.run([sys.executable, "-B", path, "multidag"], cwd=parent, env=git_env(), check=True)
    git("merge-base", "--is-ancestor", replay.R35_HEAD, head)
    diff = git("diff", "--name-status", "--no-renames", replay.R35_HEAD, head).decode().splitlines()
    require(set(NEW) == {line[2:] for line in diff if line[2:] in NEW}
            and all(line.startswith("A\t") and (line[2:] in NEW or
                    line[2:].startswith("tests/models/multidag_cl/r36/")) for line in diff),
            "unexpected changes from R35")
    require(not git("status", "--porcelain=v1", "--untracked-files=normal") and git_head() == head,
            "independent working tree changed")


def recipe():
    raw = (ROOT/CONFIG).read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == PLAN_SHA, "R36 plan changed")
    p = json.loads(raw)
    require(p["test"] == "HOLD" and p["seeds"] == list(assets.SEEDS)
            and p["r35_head"] == replay.R35_HEAD and p["r35_sha256"] == replay.R35_SHA
            and p["probability_weights_pct"] == analysis.MIXES
            and p["fusion_combinations_both_endpoints"] == 2*len(analysis.MIXES)*len(p["seeds"])
            and p["modes"] == list(text.MODES) == list(analysis.NEW_TEXT)
            and text.LIMITS == {"no_weight": 128, "recent6": 128, "long192": 192}
            and text.FOCUS_POWER == -.15
            and (p["epochs"], p["batch"], p["micro"], p["encoder_lr"], p["head_lr"], p["warmup"],
                 p["weight_decay"]) == (text.EPOCHS, text.EFFECTIVE_BATCH, text.MICRO_BATCH, text.LR,
                                       text.HEAD_LR, text.WARMUP, text.WEIGHT_DECAY)
            and p["fits"] == len(p["seeds"])*len(p["modes"])
            and p["updates"] == p["epochs"]*p["fits"]*p["updates_per_epoch"], "R36 recipe drift")
    return p


def paths_for(base):
    new = resolve_output_paths(output_base=base, experiment_date="20270101",
                               experiment_group="merc_r36", batch_id="r36_meld")
    old = resolve_output_paths(output_base=base, experiment_date="20261231",
                               experiment_group="merc_r35", batch_id="r35_meld")
    for group in (old, new):
        for path in (group.experiment_root, group.runs_root, group.manifest_root, group.analysis_root):
            inside(path, base)
    return new, old


def source_files():
    names = (*NEW, "scripts/dev/check_workstream.py", "scripts/workflows/benchmarks/run_merc_r35.py",
             "scripts/workflows/benchmarks/original_dev_stage_b.py", "utils/output_paths.py",
             "scripts/runtime/multidag_cl_r3_screen/evidence.py", "scripts/runtime/multidag_cl_ta_v0/formal.py",
             "scripts/runtime/multidag_cl_paper_validation/training.py",
             "scripts/runtime/multidag_cl_supplement/bundle.py",
             "scripts/analysis/models/multidag_cl/pairwise_preflight_inputs.py",
             *("scripts/runtime/multidag_cl_r35/" + n + ".py" for n in ("analysis", "assets", "training", "text")))
    return {n:sha256_file(inside(ROOT/n, ROOT)) for n in sorted(names)}


def inputs(old):
    # Neither location may be populated or repaired by R36.
    for root in (old.experiment_root/"private", ROOT.parent/assets.NAME):
        if assets._present(root) == set(assets.HASHES):
            return root, assets.load(root)
    raise FileNotFoundError("ASSET_UNAVAILABLE: retain R35 private/ or the verified R21_MELD_only directory")


def receipt(head):
    sources = source_files()
    require(candidate_source_binding(head, sources)["candidate_verified"], "unbound R36 code")
    cfg = recipe()
    env = dict(python=sys.version.split()[0], torch=str(torch.__version__), cuda=torch.version.cuda,
               packages={p:version(p) for p in ("transformers", "tokenizers", "safetensors", "huggingface-hub")},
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
    # Train/Dev token IDs and masks, independently computed on the pinned R35 inputs.
    require(ids == {
        "no_weight": proof["token_digests"]["focus"],
        "recent6": ["eefd9598f0f3ad65c224e89dc2af3d7420a0e5581f54cc6d07e8785582f1d567",
                    "949569fdcd8e850522e2426063536c6c9f064ea921b98416ac4b1ae3443f9581"],
        "long192": ["d3002fb8cf6f14fa01c1506fe071cf001f16d5c612c0c3e0bd91612adc6b4302",
                    "85bc9e508acbc7caba9ca8c91a858128f78b45ab94986c41484a8d24bbe6040b"],
    }, "R36 token/row identity mismatch")
    model.train()
    fake = torch.full((text.MICRO_BATCH, text.MAX_TOKENS), 42, dtype=torch.long, device=device)
    loss = model(input_ids=fake, attention_mask=torch.ones_like(fake), labels=torch.arange(len(fake), device=device)).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    require(torch.isfinite(loss), "non-finite R36 GPU probe")
    return dict(parameters=params, token_digests=ids, synthetic_shape=list(fake.shape), backward=1, updates=0)
