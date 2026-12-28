#!/usr/bin/env bash
# Serial GPU schedule. The R32 return must verify before R37 may start.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]] && [[ "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
case "$1" in preflight|resume|status|collect|launch|batch|review-preflight|review-resume|review-collect|review-status) ;; *) exit 2 ;; esac
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 && ! -L tmp ]]
# Start a single resumable batch. Its three phases use fresh Python processes.
if [[ "$1" == launch || "$1" == batch ]]; then
    [[ $# == 2 && -z "$(git status --porcelain=v1)" ]]
    root=outputs/20261228/merc_meld_refine
    logs=$root/logs/launcher/r32_meld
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
    trap 'rc=$?; if (( rc )); then echo "R32_R37_STOP exit=$rc"; fi' EXIT
    echo "R32_BEGIN head=$2 control=W30 candidates=12 fits=38"
    bash "$0" preflight "$2" 984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159
    bash "$0" resume "$2"
    bash "$0" collect "$2"
    (
        cd "$root/analysis/batches/r32_meld"
        sha256sum -c r32_meld.sha256
        cat r32_meld.sha256
        echo "R32_COMPLETE $PWD/r32_meld.zip"
    )
    echo "R37_BEGIN head=$2 historical=220 iemocap_max_fits=30 meld_fits=0"
    bash "$0" review-preflight "$2"
    bash "$0" review-resume "$2"
    bash "$0" review-collect "$2"
    cd outputs/20261228/merc_review_np/analysis/batches/r37_supplement
    sha256sum -c r37_supplement.sha256
    cat r37_supplement.sha256
    echo "R37_COMPLETE $PWD/r37_supplement.zip"
    exit 0
fi
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r32_XXXXXXXX")
trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
if [[ "$1" == review-* ]]; then
    [[ $# == 2 ]]
    python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_r37 \
        "${1#review-}" --candidate-head "$2"
    exit 0
fi
args=("$1" --candidate-head "$2")
if [[ $# == 3 ]]; then
    [[ "$1" == preflight && "$3" =~ ^[0-9a-f]{64}$ ]]
    args+=(--projection-sha "$3")
fi
args+=(--r32)
python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_meld_tuning "${args[@]}"
