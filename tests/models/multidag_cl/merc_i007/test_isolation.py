"""Cross-arm identity and dependency isolation through independent CLI processes."""

import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest

from scripts.runtime.multidag_cl_merc_i007 import binding
from scripts.runtime.multidag_cl_v2_ahr.reference import digest
from scripts.workflows.benchmarks.run_merc_c005 import validate_approval

ROOT = Path(__file__).resolve().parents[4]
ARMS = {
    "v1r": "V1-R", "v1n": "V1-N", "v1ls": "V1-LS", "pr": "P-R",
    "an": "A-N", "bn": "B-N", "cn": "C-N",
}
EXPERIMENT_DATE = "20261217"


def invoke(key, *args, success=True):
    completed = subprocess.run(
        [sys.executable, "-B", "-m", f"scripts.workflows.benchmarks.run_merc_i007_{key}", *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if success:
        assert completed.returncode == 0, completed.stderr
    else:
        assert completed.returncode != 0, completed.stdout
    return completed


@pytest.mark.parametrize("key,arm", ARMS.items())
def test_help_plan_status_preserve_native_experiment_partitions(key, arm):
    token = uuid4().hex[:12]
    batch = f"syn_{key}_{token}"
    common = ("--synthetic", "--experiment-date", EXPERIMENT_DATE, "--batch-id", batch)
    help_text = invoke(key, "--help").stdout
    assert "audit-prepare" in help_text and "audit-bind" in help_text
    assert all(option not in help_text for option in ("rebuild-history", "--astra-input", "--fix-input"))
    plan = json.loads(invoke(key, "plan", *common).stdout)
    status = json.loads(invoke(key, "status", *common).stdout)
    assert {k: status[k] for k in ("task", "group", "arm", "scope", "batch_id", "run_id")} == {
        "task": "MERC-ASTRA-007-INTEGRATION", "group": "I007", "arm": arm,
        "scope": "synthetic", "batch_id": batch, "run_id": batch,
    }
    assert status["status"] == "NOT_STARTED"
    assert status["test_policy"] == "HOLD"
    for field, expected in (("run", f"runs/{batch}"), ("preflight", f"manifests/batches/{batch}/preflight.json"),
                            ("archive", f"analysis/batches/{batch}.zip")):
        actual = Path(plan[field])
        assert actual.as_posix() == f"tmp/I007/synthetic/{EXPERIMENT_DATE}/I007/{expected}"
        assert not (ROOT / actual).exists()
    assert not (ROOT / Path(plan["preflight"]).parent).exists()
    assert not status.keys() & {"optimizer_updates", "preflight_sha256", "approval_sha256"}


@pytest.mark.parametrize("key", tuple(ARMS))
def test_source_closure_excludes_siblings_tests_and_joint(key):
    response = invoke(key, "audit-source", "--synthetic", "--experiment-date", EXPERIMENT_DATE,
                      "--batch-id", f"syn_{key}_sources")
    source = json.loads(response.stdout)
    assert source["head"] == source["revision_base_head"] == binding.I007_HEAD
    assert source["tree"] == source["revision_base_tree"] == binding.I007_TREE
    assert source["revision"] == binding.FIX01_LOCAL_REVISION
    assert source["parent_head"] == binding.PARENT and source["parent_tree"] == binding.PARENT_TREE
    assert not source["uncommitted_sources"]
    assert set(source["local_modified_sources"]) <= binding.fix01_whitelist()
    files = source["files_sha256"]
    arm_files = {
        f"configs/multidag_cl/merc_i007_{key}/seed100.yaml",
        f"scripts/workflows/benchmarks/run_merc_i007_{key}.py",
        f"scripts/runtime/multidag_cl_merc_i007_{key}/runtime.py",
        f"scripts/analysis/models/multidag_cl/merc_i007_{key}.py",
        "scripts/runtime/multidag_cl_merc_i007/recipe.py",
        "scripts/runtime/multidag_cl_merc_i007/binding.py",
    }
    if not key.startswith("v1"):
        arm_files.add(f"models/experimental/merc_i007_{key}/model.py")
    assert {path for path in files if "merc_i007" in path} == arm_files
    assert all(files[path] == digest((ROOT / path).read_bytes()) for path in files)


def test_wrong_batch_scope_duplicate_and_abbreviated_options_are_rejected():
    rest = ("--experiment-date", EXPERIMENT_DATE, "--batch-id", "syn_v1n_rejected")
    assert "synthetic scope" in invoke("v1r", "plan", "--synthetic", *rest, success=False).stderr
    assert "duplicate options" in invoke("v1n", "plan", "--synthetic", *rest, "--batch-id=syn_v1n_other",
                                         success=False).stderr
    assert "unrecognized arguments" in invoke("v1n", "plan", "--synthetic", *rest, "--epo=2",
                                              success=False).stderr
    formal = ("--formal", "--experiment-date", EXPERIMENT_DATE, "--approved-head", binding.I007_HEAD)
    for wrong in ("I007-S100-B01__V1-N", f"{binding.FIX01_COHORT}__V1-R"):
        out = invoke("v1n", "plan", *formal, "--batch-id", wrong, success=False)
        assert "exact batch" in out.stderr
    out = invoke("v1n", "plan", *formal, "--batch-id", f"{binding.FIX01_COHORT}__V1-N", success=False)
    assert "exact approved FIX01 HEAD" in out.stderr


def test_native_approval_binds_each_arm_scope_and_batch():
    head = "a" * 40
    preflight = "b" * 64
    receipts = {
        key: {"task": "MERC-ASTRA-007-INTEGRATION", "arm": arm, "scope": "synthetic",
              "batch_id": f"syn_{key}_approval", "experiment_date": EXPERIMENT_DATE,
              "source": {"head": head}, "tape": {"train": {"1": [{"valid_targets": 4}]}}}
        for key, arm in ARMS.items()
    }
    for key, receipt in receipts.items():
        expected = {field: receipt[field] for field in ("task", "arm", "scope", "batch_id", "experiment_date")}
        record = {**expected, "seed": 100, "approved": True, "approved_head": head, "preflight_sha256": preflight,
                  "max_updates": 1, "max_targets": 4, "gpu_budget_seconds": 60, "disk_budget_bytes": 4096}
        raw = json.dumps(record).encode()
        assert validate_approval(raw, receipt, preflight) == record
        for other, other_receipt in receipts.items():
            if other != key:
                with pytest.raises(ValueError, match="approval differs"):
                    validate_approval(raw, other_receipt, preflight)
        with pytest.raises(ValueError, match="approval differs"):
            validate_approval(raw, dict(receipt, scope="formal"), preflight)
        with pytest.raises(ValueError, match="approval differs"):
            validate_approval(raw, receipt, "c" * 64)


def test_original_approval_cannot_bind_same_arm_in_fix01():
    preflight = "b" * 64
    receipt = {"task": "MERC-ASTRA-007-INTEGRATION", "arm": "C-N", "scope": "formal",
               "batch_id": f"{binding.FIX01_COHORT}__C-N", "experiment_date": EXPERIMENT_DATE,
               "source": {"head": "a" * 40}, "tape": {"train": {"1": [{"valid_targets": 4}]}}}
    decision = {key: receipt[key] for key in ("task", "arm", "scope", "batch_id", "experiment_date")}
    decision.update(approved=True, seed=100, approved_head=receipt["source"]["head"],
                    preflight_sha256=preflight, max_updates=1, max_targets=4,
                    gpu_budget_seconds=60, disk_budget_bytes=4096)
    assert validate_approval(json.dumps(decision).encode(), receipt, preflight) == decision
    for stale in ({"batch_id": "I007-S100-B01__C-N"}, {"approved_head": binding.I007_HEAD},
                  {"preflight_sha256": "d" * 64}):
        with pytest.raises(ValueError, match="approval differs"):
            validate_approval(json.dumps({**decision, **stale}).encode(), receipt, preflight)


@pytest.fixture
def candidate_git(monkeypatch):
    """Use actual frozen Git objects and represent the future child's Git responses without a commit."""
    head, tree = "a" * 40, "b" * 40
    inherited = binding._source_git
    paths = sorted(binding.fix01_whitelist())
    header = b":100644 100644 " + b"a" * 40 + b" " + b"b" * 40 + b" M\0"
    responses = {
        ("rev-parse", "HEAD", "HEAD^{tree}"): f"{head}\n{tree}\n".encode(),
        ("cat-file", "commit", head): f"tree {tree}\nparent {binding.I007_HEAD}\n\nFIX01\n".encode(),
        ("diff-tree", "--raw", "--no-abbrev", "--no-renames", "--no-commit-id", "-r", "-z",
         binding.I007_HEAD, head): b"".join(header + path.encode() + b"\0" for path in paths),
        ("diff", "--cached", "--name-only", "-z", "HEAD", "--"): b"",
        ("ls-files", "-v", "-z"): b"H AGENTS.md\0",
        ("diff", "--no-ext-diff", "--no-textconv", "--name-only", "-z", "HEAD", "--"): b"",
    }

    def git(*args):
        return responses[args] if args in responses else inherited(*args)

    monkeypatch.setattr(binding, "_source_git", git)
    return head, tree, responses


def test_reviewed_fix01_revision_is_bound_to_real_frozen_history(candidate_git):
    head, tree, _ = candidate_git
    assert len(binding.whitelist()) == 45
    assert len(binding.fix01_whitelist()) == 20 and binding.fix01_whitelist() <= binding.whitelist()
    assert binding.verify_revision(head, tree, formal=True, approved_head=head) == {
        "revision": binding.FIX01_REVISION, "revision_base_head": binding.I007_HEAD,
        "revision_base_tree": binding.I007_TREE,
    }
    with pytest.raises(ValueError, match="approved FIX01 HEAD"):
        binding.verify_revision(head, tree, formal=True, approved_head="c" * 40)
    with pytest.raises(ValueError, match="actual worktree"):
        binding.verify_revision(head, binding.I007_TREE, formal=True, approved_head=head)
    with pytest.raises(ValueError, match="exact original I007"):
        binding.verify_revision(head, tree, formal=False, approved_head=None)


@pytest.mark.parametrize("mutation,error", [
    ("foreign_parent", "exact sole parent"), ("merge_parent", "exact sole parent"),
    ("original_tree", "commit tree"), ("original_delta", "changed-path whitelist"),
    ("foreign_delta", "changed-path whitelist"), ("missing_path", "changed-path whitelist"),
    ("mode", "mode change"), ("addition", "foreign change type"), ("staged", "empty staged diff"),
    ("dirty", "clean tracked worktree"), ("hidden", "ordinary index entries"),
])
def test_fix01_rejects_foreign_git_revision(candidate_git, mutation, error):
    head, tree, responses = candidate_git
    commit = ("cat-file", "commit", head)
    delta = next(args for args in responses if args[0] == "diff-tree")
    if mutation == "foreign_parent":
        responses[commit] = responses[commit].replace(binding.I007_HEAD.encode(), binding.PARENT.encode())
    elif mutation == "merge_parent":
        responses[commit] = responses[commit].replace(b"\n\n", b"\nparent " + b"c" * 40 + b"\n\n")
    elif mutation == "original_tree":
        responses["cat-file", "commit", binding.I007_HEAD] = responses[commit]
    elif mutation == "original_delta":
        responses[delta[:-2] + (binding.PARENT, binding.I007_HEAD)] = b""
    elif mutation == "foreign_delta":
        first = min(binding.fix01_whitelist()).encode()
        responses[delta] = responses[delta].replace(first, b"AGENTS.md")
    elif mutation == "missing_path":
        responses[delta] = responses[delta].split(b"\0", 2)[2]
    elif mutation == "mode":
        responses[delta] = responses[delta].replace(b"100644 100644", b"100644 100755", 1)
    elif mutation == "addition":
        responses[delta] = responses[delta].replace(b" M\0", b" A\0", 1)
    elif mutation == "staged":
        responses["diff", "--cached", "--name-only", "-z", "HEAD", "--"] = b"AGENTS.md\0"
    elif mutation == "dirty":
        responses["diff", "--no-ext-diff", "--no-textconv", "--name-only", "-z", "HEAD", "--"] = b"AGENTS.md\0"
    elif mutation == "hidden":
        responses["ls-files", "-v", "-z"] = b"S AGENTS.md\0"
    with pytest.raises(ValueError, match=error):
        binding.verify_revision(head, tree, formal=True, approved_head=head)


def test_local_source_rejects_raw_drift_outside_fix01(monkeypatch):
    path = "models/experimental/merc_i007_cn/model.py"
    actual = ROOT / path
    inherited = binding._source_git

    def git(*args):
        raw = inherited(*args)
        if args[0] == "ls-tree":
            entries = raw.split(b"\0")
            index, = (i for i, entry in enumerate(entries) if entry.partition(b"\t")[2] == path.encode())
            header, name = entries[index].split(b"\t")
            mode, kind, _ = header.split()
            entries[index] = b" ".join((mode, kind, b"f" * 40)) + b"\t" + name
            raw = b"\0".join(entries)
        return raw

    monkeypatch.setattr(binding, "_source_git", git)
    monkeypatch.setattr(binding, "bound_files", lambda config, *, required: {path: digest(actual.read_bytes())})
    with pytest.raises(ValueError, match=f"protected source differs from HEAD: {path}"):
        binding.source_evidence(actual, required=(path,), formal=False, approved_head=None)
