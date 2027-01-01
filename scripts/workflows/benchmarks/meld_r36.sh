#!/usr/bin/env bash
# One detached, resumable MELD batch. No installs, network model downloads or writes to R35.
set -euo pipefail
umask 077
[[ $# == 2 && "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
case "$1" in launch|run|preflight|status) ;; *) exit 2 ;; esac
export GIT_NO_REPLACE_OBJECTS=1 GIT_OPTIONAL_LOCKS=0
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 ]]
state=$(git status --porcelain=v1)
[[ -z "$state" ]] || { echo "$state"; exit 1; }
old=outputs/20261231/merc_r35
root=outputs/20270101/merc_r36
logs=$root/logs/launcher/r36_meld
for dir in outputs outputs/20261231 "$old" "$old/venv" "$old/venv/bin" \
           outputs/20270101 "$root" "$root/logs" "$root/logs/launcher" "$logs" tmp; do
    [[ ! -L "$dir" ]] || { echo "Unexpected symlink $dir"; exit 1; }
done
if [[ "$1" == launch ]]; then
    mkdir -p "$logs"
    log=$(mktemp "$logs/r36_XXXXXXXX")
    nohup bash "$0" run "$2" </dev/null >"$log" 2>&1 &
    pid=$!
    printf 'PID=%s\nLOG=%s/%s\n' "$pid" "$PWD" "$log"
    echo 'Following output. Ctrl+C stops the display only.'
    tail --pid="$pid" -n +1 -f "$log"
    wait "$pid"
    exit 0
fi
if [[ "$1" != status ]]; then
    mkdir -p "$logs"
    [[ ! -L "$logs/batch.lock" ]]
    exec 9>>"$logs/batch.lock"
    flock -n 9 || { echo 'R36 is already active. Keep the first log.'; exit 1; }
fi
trap 'rc=$?; if (( rc )); then echo "R36_STOP exit=$rc"; fi' EXIT
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/meld_r36_XXXXXXXX")
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$scratch/hf" USE_TF=0 USE_FLAX=0
py=python
if [[ "$1" != status ]]; then
    echo "R36_BEGIN head=$2 dataset=MELD action=$1 stages=fusion,text"
    check_r35_python() {
        "$1" -B -c 'import torch, transformers
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast
assert transformers.__version__ == "4.49.0" and torch.cuda.is_available()'
    }
    if ! check_r35_python "$py" >/dev/null 2>&1; then
        py="$PWD/$old/venv/bin/python"
        [[ -x "$py" ]] || { echo 'R35 Transformers 4.49.0 or CUDA unavailable'; exit 1; }
        check_r35_python "$py"
    fi
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
    fi
fi
"$py" -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_r36 "$1" --candidate-head "$2"
if [[ "$1" == run ]]; then
    cd "$root/analysis/batches/r36_meld"
    sha256sum -c r36_meld.sha256
    cat r36_meld.sha256
    printf 'R36_COMPLETE\nZIP=%s/r36_meld.zip\nSHA256=%s/r36_meld.sha256\n' "$PWD" "$PWD"
fi
