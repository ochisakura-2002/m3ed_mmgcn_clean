#!/usr/bin/env bash
# R34 MELD only. All writes stay in the isolated checkout.
set -euo pipefail
umask 077
[[ $# == 2 && "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
case "$1" in preflight|resume|status|collect|launch|batch) ;; *) exit 2 ;; esac
head=$2
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$head" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 && ! -L tmp ]]
root=outputs/20261229/merc_meld_r34
logs=$root/logs/launcher/r34_meld
for dir in outputs outputs/20261229 "$root" "$root/logs" "$root/logs/launcher" "$logs"; do
    [[ ! -L "$dir" ]]
done
if [[ "$1" != status ]]; then
    changes=$(git status --porcelain=v1)
    [[ -z "$changes" ]] || { printf '%s\n' "$changes"; exit 1; }
    mkdir -p "$logs"
fi
if [[ "$1" == launch ]]; then
    log=$(mktemp "$logs/sweep_XXXXXXXX")
    nohup bash "$0" batch "$head" </dev/null >"$log" 2>&1 &
    pid=$!
    printf 'PID=%s\nLOG=%s/%s\n' "$pid" "$PWD" "$log"
    echo 'Following output. Ctrl+C stops the display only.'
    tail --pid="$pid" -n +1 -f "$log"
    wait "$pid"
    exit 0
fi
if [[ "$1" != status ]]; then
    # Cover transitions between Python processes as well as individual phases.
    command -v flock >/dev/null || { echo 'R34 requires flock'; exit 1; }
    [[ ! -L "$logs/batch.lock" ]]
    exec 9>>"$logs/batch.lock"
    flock -n 9 || { echo 'R34_BUSY cannot acquire batch lock'; exit 1; }
fi
mkdir -p tmp
run_phase() (
    scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r34_XXXXXXXX")
    trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
    unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
    export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
    export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
    export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
    args=("$1" --candidate-head "$head" --r34)
    if [[ "$1" == preflight ]]; then
        args+=(--projection-sha 984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159)
    fi
    python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_meld_tuning "${args[@]}"
)
if [[ "$1" == batch ]]; then
    trap 'rc=$?; if (( rc )); then echo "R34_STOP exit=$rc"; fi' EXIT
    echo "R34_BEGIN head=$head control=W30"
    run_phase preflight
    run_phase resume
    run_phase collect
    cd "$root/analysis/batches/r34_meld"
    [[ ! -L r34_meld.zip && ! -L r34_meld.sha256 ]]
    [[ $(<r34_meld.sha256) =~ ^[0-9a-f]{64}"  r34_meld.zip"$ ]]
    sha256sum -c r34_meld.sha256
    cat r34_meld.sha256
    echo "R34_CHECKSUM $PWD/r34_meld.sha256"
    echo "R34_COMPLETE $PWD/r34_meld.zip"
else
    run_phase "$1"
fi
