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
    root=outputs/20261231/merc_r42
    logs=$root/logs/launcher/r42_supplement
    for dir in outputs outputs/20261231 "$root" "$root/logs" "$root/logs/launcher" "$logs"; do
        [[ ! -L "$dir" ]]
    done
    mkdir -p "$logs"
    if [[ "$1" == launch ]]; then
        log=$(mktemp "$logs/review_XXXXXXXX")
        nohup bash "$0" batch "$2" </dev/null >"$log" 2>&1 &
        pid=$!
        printf 'PID=%s\nLOG=%s/%s\n' "$pid" "$PWD" "$log"
        echo 'Following output. Ctrl+C stops the display only.'
        tail --pid="$pid" -n +1 -f "$log"
        wait "$pid"
        exit 0
    fi
    trap 'rc=$?; if (( rc )); then echo "R42_STOP exit=$rc"; fi' EXIT
    echo "R42_BEGIN head=$2 iemocap_fits=10 meld_fits=15 historical=5"
    for action in preflight resume collect; do
        bash "$0" "$action" "$2"
    done
    cd "$root/analysis/batches/r42_supplement"
    sha256sum -c r42_supplement.sha256
    cat r42_supplement.sha256
    echo "R42_COMPLETE $PWD/r42_supplement.zip"
    exit 0
fi
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r42_XXXXXXXX")
trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_r42 "$1" --candidate-head "$2"
