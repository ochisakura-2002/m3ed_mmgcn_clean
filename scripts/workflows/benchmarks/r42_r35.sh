#!/usr/bin/env bash
# Independent, resumable review batch.
set -euo pipefail
umask 077
[[ $# == 2 && "$2" =~ ^[0-9a-f]{40}$ ]] || exit 2
[[ "$1" == launch || "$1" == batch ]] || exit 2
[[ "$CONDA_DEFAULT_ENV" == m3ed_mmgcn && "$(git rev-parse HEAD)" == "$2" ]]
[[ "$(pwd -P)" == /home/zhiyuan/research_lh/m3ed_mmgcn_meld_r30 ]]
[[ "$(git branch --show-current)" == feat/multidag-meld-r30 && -z "$(git status --porcelain=v1)" ]]
umask 077
for d in outputs outputs/20261231 outputs/20261231/merc_r42 outputs/20261231/merc_r42/logs; do
    [[ ! -L "$d" ]]
done
logs=outputs/20261231/merc_r42/logs
mkdir -p "$logs"
if [[ "$1" == launch ]]; then
    log=$(mktemp "$logs/combined_XXXXXXXX")
    nohup bash "$0" batch "$2" </dev/null >"$log" 2>&1 &
    pid=$!
    printf 'PID=%s\nLOG=%s/%s\n' "$pid" "$PWD" "$log"
    echo 'Following output. Ctrl+C stops the display only.'
    tail --pid="$pid" -n +1 -f "$log"
    wait "$pid"
    exit 0
fi
[[ ! -L "$logs/combined.lock" ]]
exec 9>>"$logs/combined.lock"
flock -n 9 || { echo 'Combined R42/R35 job already active'; exit 1; }
phase=R42
trap 'rc=$?; if (( rc )); then echo "STOP phase=$phase exit=$rc"; fi' EXIT
bash scripts/workflows/benchmarks/review_r42.sh batch "$2"
phase=R35
bash scripts/workflows/benchmarks/text_r35.sh batch "$2"
echo 'R42_R35_COMPLETE'
