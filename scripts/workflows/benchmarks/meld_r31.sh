#!/usr/bin/env bash
# R31 uses the existing MELD linked checkout only. The original worktree stays on its own branch.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]] && [[ "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
case "$1" in preflight|run|resume|status|collect|launch|batch) ;; *) exit 2 ;; esac
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 && ! -L tmp ]]
# Start a single resumable batch. Its three phases use fresh Python processes.
if [[ "$1" == launch || "$1" == batch ]]; then
    [[ $# == 2 && -z "$(git status --porcelain=v1)" ]]
    root=outputs/20261228/merc_meld_local
    logs=$root/logs/launcher/r31_meld
    for dir in outputs outputs/20261228 "$root" "$root/logs" "$root/logs/launcher" "$logs"; do
        [[ ! -L "$dir" ]]
    done
    mkdir -p "$logs"
    if [[ "$1" == launch ]]; then
        log=$(mktemp "$logs/sweep_XXXXXXXX")
        nohup bash "$0" batch "$2" </dev/null >"$log" 2>&1 &
        pid=$!
        printf 'PID=%s\nLOG=%s/%s\n' "$pid" "$PWD" "$log"
        echo 'Following output. Ctrl+C stops the display only.'
        tail --pid="$pid" -n +1 -f "$log"
        wait "$pid"
        exit 0
    fi
    trap 'rc=$?; if (( rc )); then echo "R31_STOP exit=$rc"; fi' EXIT
    echo "R31_BEGIN head=$2 control=lr_low candidates=4 fits=19"
    bash "$0" preflight "$2" 984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159
    bash "$0" resume "$2"
    bash "$0" collect "$2"
    cd "$root/analysis/batches/r31_meld"
    sha256sum -c r31_meld.sha256
    cat r31_meld.sha256
    echo "R31_COMPLETE $PWD/r31_meld.zip"
    exit 0
fi
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r31_XXXXXXXX")
trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
args=("$1" --candidate-head "$2")
if [[ $# == 3 ]]; then
    [[ "$1" == preflight && "$3" =~ ^[0-9a-f]{64}$ ]]
    args+=(--projection-sha "$3")
fi
args+=(--r31)
python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_meld_tuning "${args[@]}"
