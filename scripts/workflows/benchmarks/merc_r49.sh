#!/usr/bin/env bash
# One immutable batch per invocation. Only the independent MELD worktree is used.
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[0-9a-f]{40}$ ]] || exit 2
rev="$1"
export GIT_OPTIONAL_LOCKS=0 GIT_NO_REPLACE_OBJECTS=1
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$rev" ]]
[[ "$PWD" == "$(pwd -P)" && "$(git rev-parse --show-toplevel)" == "$PWD" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 ]]
[[ "$(basename "$PWD")" == m3ed_mmgcn_meld_r30 ]]
state="$(git status --porcelain=v1)"
[[ -z "$state" ]] || { printf '%s\n' "$state"; exit 1; }
group=outputs/20270102/merc_r49
for d in outputs outputs/20270102 "$group" "$group/analysis" "$group/analysis/batches" "$group/logs" "$group/logs/launcher"; do
    [[ ! -L "$d" ]] || { echo "Unexpected link $d"; exit 1; }
done
mkdir -p "$group/analysis/batches" "$group/logs/launcher"
exec 9<"$group"
flock -n 9 || { echo 'An R49 batch is already active'; exit 1; }
run=$(mktemp -d "$PWD/$group/analysis/batches/r49_XXXXXXXX")
batch=$(basename "$run")
logroot="$PWD/$group/logs/launcher/$batch"
mkdir "$logroot"
log="$logroot/progress.log"
scratch="$logroot/scratch"
mkdir "$scratch"
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
export HF_HOME="$scratch/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 USE_TF=0 USE_FLAX=0
export CUDA_CACHE_DISABLE=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
nohup python -B -m scripts.workflows.benchmarks.run_merc_r49 run "$rev" "$batch" >"$log" 2>&1 </dev/null &
pid=$!
printf 'PID=%s\nLOG=%s\nRETURN=%s/R37_R49_return.zip\n' "$pid" "$log" "$run"
printf 'MONITOR=tail -f %s\n' "$log"
tail --pid="$pid" -n +1 -f "$log"
wait "$pid"
