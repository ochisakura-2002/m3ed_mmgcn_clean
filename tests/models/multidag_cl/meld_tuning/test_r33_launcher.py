"""MELD R33/R34 launcher integration with synthetic phase outputs and no GPU or data."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


WORKFLOWS = Path(__file__).resolve().parents[4] / "scripts/workflows/benchmarks"
HEAD = "a" * 40
PROJECTION = "984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159"
# Keep these mocks local to child shells in the temporary checkout.
MOCKS = r"""
git() {
    case "$*" in
        'rev-parse HEAD') echo "$FAKE_HEAD" ;;
        'rev-parse --show-toplevel') pwd -P ;;
        'branch --show-current') echo "$FAKE_BRANCH" ;;
        'status --porcelain=v1') echo "$DIRTY" ;;
        *) return 2 ;;
    esac
}
python() {
    [[ $1 == -B && $2 == -X && $3 == "pycache_prefix=$TMPDIR/bytecode" && $4 == -m ]]
    [[ $5 == scripts.workflows.benchmarks.run_merc_meld_tuning && $CUDA_VISIBLE_DEVICES == 0 ]]
    shift 5
    echo "$*" >> phases
    if [[ "$FAIL_PHASE" == "$1" ]]; then return 19; fi
    if [[ $1 == collect ]]; then
        local folder=outputs/20261229/merc_meld_r33/analysis/batches/r33_meld
        mkdir -p "$folder"
        (
            cd "$folder"
            printf 'sealed' > r33_meld.zip
            digest=$(sha256sum r33_meld.zip | cut -d ' ' -f 1)
            printf '%s  r33_meld.zip\n' "$digest" > r33_meld.sha256
            if [[ "$FAIL_PHASE" == checksum ]]; then echo changed >> r33_meld.zip; fi
        )
    fi
}
if ! command -v flock >/dev/null || [[ "$FAIL_PHASE" == busy ]]; then
    flock() { [[ "$*" == "-n 9" && "$FAIL_PHASE" != busy ]]; }
fi
"""


@pytest.fixture(params=["r33", "r34"])
def panel(request):
    return request.param


@pytest.fixture
def launch(tmp_path, panel):
    bash = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).parents[1] / "bin/bash.exe" if git else None
    if not bash or not Path(bash).is_file():
        pytest.skip("requires Bash")
    script = f"meld_{panel}.sh"
    (tmp_path / "mocks.sh").write_bytes(MOCKS.replace("r33", panel).encode())
    (tmp_path / script).write_bytes((WORKFLOWS / script).read_text(encoding="utf8").encode())

    def execute(action, **overrides):
        env = dict(os.environ, BASH_ENV="./mocks.sh", CONDA_DEFAULT_ENV="m3ed_mmgcn",
                   FAKE_HEAD=HEAD, FAKE_BRANCH="feat/multidag-meld-r30", DIRTY="", FAIL_PHASE="")
        env.update(overrides)
        return subprocess.run([str(bash), script, action, HEAD], cwd=tmp_path, env=env,
                              text=True, capture_output=True, timeout=30)

    return execute


def test_stop_resume_and_verify(launch, tmp_path, panel):
    args = f" --candidate-head {HEAD} --{panel}"
    calls = ["preflight" + args + " --projection-sha " + PROJECTION, "resume" + args, "collect" + args]
    failed = launch("batch", FAIL_PHASE="resume")
    assert failed.returncode == 19 and f"{panel.upper()}_STOP exit=19" in failed.stdout
    assert (tmp_path / "phases").read_text().splitlines() == calls[:2]
    success = launch("launch")
    assert success.returncode == 0, success
    assert (tmp_path / "phases").read_text().splitlines() == calls[:2] + calls
    assert f"{panel.upper()}_COMPLETE " in success.stdout and f"{panel}_meld.zip" in success.stdout
    if panel == "r34":
        assert "R34_CHECKSUM " in success.stdout and "r34_meld.sha256" in success.stdout
    assert "PID=" in success.stdout and "LOG=" in success.stdout
    status = launch("status", FAIL_PHASE="busy")
    assert status.returncode == 0 and (tmp_path / "phases").read_text().splitlines()[-1] == "status" + args


@pytest.mark.parametrize("failure", ["preflight", "collect", "checksum"])
def test_fail_closed(launch, tmp_path, failure, panel):
    result = launch("batch", FAIL_PHASE=failure)
    assert result.returncode and f"{panel.upper()}_STOP" in result.stdout
    assert f"{panel.upper()}_COMPLETE" not in result.stdout
    if failure == "preflight":
        assert len((tmp_path / "phases").read_text().splitlines()) == 1


@pytest.mark.parametrize("change", [dict(FAIL_PHASE="busy"), dict(DIRTY=" M file"), dict(FAKE_HEAD="b"*40),
                                    dict(FAKE_BRANCH="feat/multidag-cl-paper-reimplementation")])
def test_no_training_on_unsafe_checkout_or_busy_batch(launch, tmp_path, change, panel):
    result = launch("batch", **change)
    assert result.returncode and not (tmp_path / "phases").exists()
    if "FAIL_PHASE" in change:
        assert f"{panel.upper()}_BUSY" in result.stdout
