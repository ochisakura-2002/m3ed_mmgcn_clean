#!/usr/bin/env bash
# Invoked from the registered worktree by the operator. No automatic Git changes.
set -euo pipefail
[[ $# == 3 && "$3" =~ ^[a-f0-9]{40}$ ]] || { echo "Expected action, dataset, full commit." >&2; exit 2; }
case "$1" in preflight|run|resume|status|collect) ;; *) exit 2 ;; esac
case "$2" in iemocap|meld) ;; *) exit 2 ;; esac
[[ "${CONDA_DEFAULT_ENV:-}" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$3" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-cl-paper-reimplementation && ! -L tmp ]]
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/role_history_runtime_r29_XXXXXXXX")
trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" CUDA_CACHE_DISABLE=1
export TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_supplement \
  "$1" --dataset "$2" --candidate-head "$3"
