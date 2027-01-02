#!/usr/bin/env bash
# Run in the foreground so the outer batch can record the exact exit status.
set -euo pipefail
umask 077
[[ $# == 2 && "$1" == run && "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
trap 'rc=$?; if (( rc )); then echo "R37_MELD_STOP exit=$rc"; fi' EXIT
export GIT_NO_REPLACE_OBJECTS=1 GIT_OPTIONAL_LOCKS=0
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == "$(git rev-parse --show-toplevel)" && "$PWD" == "$(pwd -P)" ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 ]]
state=$(git status --porcelain=v1)
[[ -z "$state" ]] || { echo "$state"; exit 1; }
root=outputs/20270102/merc_r37_meld
for dir in outputs outputs/20270102 "$root" tmp; do
    [[ ! -L "$dir" ]] || { echo "Unexpected symlink $dir"; exit 1; }
done
mkdir -p tmp
scratch=$(mktemp -d "$PWD/tmp/meld_r37_XXXXXXXX")
unset OMP_NUM_THREADS MKL_NUM_THREADS MKL_THREADING_LAYER OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS LD_PRELOAD PYTHONPATH
export CUDA_VISIBLE_DEVICES="" CUDA_CACHE_DISABLE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" TORCH_HOME="$scratch" MPLCONFIGDIR="$scratch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$scratch/hf" USE_TF=0 USE_FLAX=0
echo "R37_MELD_BEGIN head=$2 device=CPU fits=0 forwards=0 test=HOLD"
python -B -X "pycache_prefix=$scratch/bytecode" -m scripts.workflows.benchmarks.run_merc_r37_meld run --candidate-head "$2"
cd "$root/analysis/batches/r37_meld"
sha256sum -c r37_meld.sha256
cat r37_meld.sha256
printf 'R37_MELD_COMPLETE\nZIP=%s/r37_meld.zip\nSHA256=%s/r37_meld.sha256\n' "$PWD" "$PWD"
