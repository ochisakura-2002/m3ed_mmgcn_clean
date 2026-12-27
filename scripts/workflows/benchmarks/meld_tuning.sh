#!/usr/bin/env bash
# Operate in the R30 linked checkout only. The original worktree stays on its own branch.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]] && [[ "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
case "$1" in preflight|run|resume|status|collect|check-frozen) ;; *) exit 2 ;; esac
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 && ! -L tmp ]]
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r30_XXXXXXXX")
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
python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_meld_tuning "${args[@]}"
