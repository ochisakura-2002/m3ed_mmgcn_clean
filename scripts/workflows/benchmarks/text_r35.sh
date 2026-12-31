#!/usr/bin/env bash
# Independent, resumable review batch.
set -euo pipefail
umask 077
[[ $# == 2 && "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
case "$1" in preflight|resume|status|collect|launch|batch) ;; *) exit 2 ;; esac
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 && ! -L tmp ]]
if [[ "$1" == launch || "$1" == batch ]]; then
    [[ -z "$(git status --porcelain=v1)" ]]
    root=outputs/20261231/merc_r35
    logs=$root/logs/launcher/r35_meld
    for dir in outputs outputs/20261231 "$root" "$root/logs" "$root/logs/launcher" "$logs"; do
        [[ ! -L "$dir" ]]
    done
    mkdir -p "$logs"
    if [[ "$1" == launch ]]; then
        log=$(mktemp "$logs/text_XXXXXXXX")
        nohup bash "$0" batch "$2" </dev/null >"$log" 2>&1 &
        pid=$!
        printf 'PID=%s\nLOG=%s/%s\n' "$pid" "$PWD" "$log"
        echo 'Following output. Ctrl+C stops the display only.'
        tail --pid="$pid" -n +1 -f "$log"
        wait "$pid"
        exit 0
    fi
    trap 'rc=$?; if (( rc )); then echo "R35_STOP exit=$rc"; fi' EXIT
    echo "R35_BEGIN head=$2 meld_only=1 text_fits=15 arms=current,prefix,focus"
    for action in preflight resume collect; do
        bash "$0" "$action" "$2"
    done
    cd "$root/analysis/batches/r35_meld"
    sha256sum -c r35_meld.sha256
    cat r35_meld.sha256
    echo "R35_COMPLETE $PWD/r35_meld.zip"
    exit 0
fi
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r35_XXXXXXXX")
trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$scratch/hf" USE_TF=0 USE_FLAX=0
py=python
if [[ "$1" != status ]]; then
    if [[ ! -d ../R21_MELD_only && ! -f ../R21_MELD_only.zip && ! -f ../R35_inputs.zip && ! -d outputs/20261231/merc_r35/private ]]; then
        echo 'Upload R35_inputs.zip or R21_MELD_only.zip to /home/zhiyuan/research_lh/ and repeat the same command.'
        exit 1
    fi
    # Prefer the existing interpreter. No pip writes to the research conda environment.
    check_text_env() {
        "$1" -B -c 'import torch, transformers, tokenizers, safetensors
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast
assert transformers.__version__ == "4.49.0"
assert torch.cuda.is_available()'
    }
    python -B -c 'import torch; assert torch.cuda.is_available(), "R35 requires GPU 0"'
    if ! check_text_env "$py" >/dev/null 2>&1; then
        dep=outputs/20261231/merc_r35/venv
        for d in outputs outputs/20261231 outputs/20261231/merc_r35 "$dep" "$dep/bin"; do
            [[ ! -L "$d" ]]
        done
        py="$PWD/$dep/bin/python"
        if [[ ! -x "$py" ]]; then
            [[ "$1" == preflight ]]
            echo 'R35 preparing a private Python environment for Transformers 4.49.0'
            python -m venv --system-site-packages "$dep"
        fi
        if ! check_text_env "$py" >/dev/null 2>&1; then
            [[ "$1" == preflight ]]
            "$py" -B -c 'import sys; assert sys.prefix != sys.base_prefix, "isolated venv required"'
            "$py" -B -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: \
                'transformers==4.49.0' 'tokenizers==0.21.0' 'safetensors==0.5.3' 'huggingface-hub==0.29.3'
            check_text_env "$py"
        fi
    fi
fi
"$py" -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_r35 "$1" --candidate-head "$2"
