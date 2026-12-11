from hashlib import sha256
import shutil
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import pytest

from scripts.runtime.multidag_cl_deep_integrated_003 import history
from scripts.runtime.multidag_cl_v2_r04.spec import CONFIG, ROOT, load_recipe
from scripts.workflows.benchmarks import run_merc_v2_r03 as lifecycle
from scripts.workflows.benchmarks.run_merc_v2_r04 import Batch


OLD = "models/multidag_cl/v2_r04/model.py"
NEW = "models/experimental/v2_r04/model.py"
FIXED_F0 = "utils/metrics.py"


def test_projected_move_preserves_f0_and_frozen_edit_is_refused(monkeypatch):
    git = subprocess.check_output
    git_dir = git(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT).decode().strip()
    names = git(["git", "ls-files", "-z", "--", *history.F0_SCOPE], cwd=ROOT)
    shadow = ROOT / "tmp/r2_implementation_004/test_cases" / uuid4().hex[:12]
    for name in filter(None, names.decode().split("\0")):
        if name != OLD:
            target = shadow / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
    shutil.copyfile(ROOT / ".gitignore", shadow / ".gitignore")
    monkeypatch.setenv("GIT_DIR", git_dir)
    monkeypatch.setenv("GIT_WORK_TREE", str(shadow))
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")

    def projected_index(command, **kwargs):
        assert kwargs["cwd"] == shadow
        result = git(command, **kwargs)
        if command[1:4] == ["ls-files", "-z", "--"]:
            # Simulate removing the old index entry in the user's future commit.
            return result.replace(OLD.encode() + b"\0", b"")
        return result

    monkeypatch.setattr(history.subprocess, "check_output", projected_index)
    assert not (ROOT / OLD).is_file()
    baseline = history.verify_frozen_source(root=shadow)
    assert baseline["audited_ref"] == history.AUDITED_SOURCE
    assert baseline["protected_files"] > 0
    assert set(baseline["isolated"]) == history.CANDIDATE_F0_SCOPE_FILES

    model = shadow / NEW
    model.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / NEW, model)
    assert history.verify_frozen_source(root=shadow) == baseline

    obsolete = shadow / OLD
    obsolete.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, obsolete)
    with pytest.raises(ValueError, match=OLD.replace(".", r"\.")):
        history.verify_frozen_source(root=shadow)
    obsolete.unlink()

    frozen = shadow / FIXED_F0
    with frozen.open("ab") as stream:
        stream.write(b"\n# Simulated mutation of a frozen F0 source.\n")
    with pytest.raises(ValueError, match="frozen F0 source differs from G4.*utils/metrics"):
        history.verify_frozen_source(root=shadow)


def test_r04_source_identity_hashes_the_relocated_model():
    args = SimpleNamespace(config=CONFIG, experiment_date="20261211", batch_id="r04_source_identity")
    identity = lifecycle.source_identity(args, load_recipe(CONFIG), formal=False, batch_type=Batch)
    assert OLD not in identity["files_sha256"]
    assert identity["files_sha256"][NEW] == sha256((ROOT / NEW).read_bytes()).hexdigest()
