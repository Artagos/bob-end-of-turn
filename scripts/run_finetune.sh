#!/usr/bin/env bash
# Fine-tuning experiments of reports/finetune.md, in order (GPU; ~30 min for a full-data run here).
#   CORES=0-3 scripts/run_finetune.sh main_s0 n500_s0 ...     (default: all, in the order below)
# Each run: runs/smartturn_ft/<name>/ + data/preds/smartturn_ft_<name>__*.parquet (AMI val+test,
# 8000-clip Smart Turn test subset clean + Bob-sim). Skips runs whose best.pt exists.
set -euo pipefail
cd "$(dirname "$0")/.."
CORES=${CORES:-0-3}
run() { systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 nice -n 10 taskset -c "$CORES" uv run --no-sync "$@"; }
declare -A ARGS=(
  [main_s0]="--seed 0"                      [main_s1]="--seed 1"
  [n500_s0]="--n-ami 500 --seed 0"          [n500_s1]="--n-ami 500 --seed 1"
  [n1000_s0]="--n-ami 1000 --seed 0"        [n1000_s1]="--n-ami 1000 --seed 1"
  [n2000_s0]="--n-ami 2000 --seed 0"        [n2000_s1]="--n-ami 2000 --seed 1"
  [frozen_s0]="--freeze-encoder --lr 1e-3 --seed 0"
  [amionly_s0]="--st-ratio 0 --seed 0"       [amionly_s1]="--st-ratio 0 --seed 1"
  [whisper_amionly_s0]="--init whisper --st-ratio 0 --seed 0"  [whisper_amionly_s1]="--init whisper --st-ratio 0 --seed 1"
  [whisper_amionly_lr1e4_s0]="--init whisper --st-ratio 0 --lr 1e-4 --seed 0"
)
ORDER=(main_s0 n500_s0 n1000_s0 n2000_s0 frozen_s0 main_s1 amionly_s0 amionly_s1 whisper_amionly_s0 whisper_amionly_s1 whisper_amionly_lr1e4_s0 n500_s1 n1000_s1 n2000_s1)
for name in "${@:-${ORDER[@]}}"; do
  [[ -f runs/smartturn_ft/$name/best.pt ]] && { echo "skip $name"; continue; }
  # shellcheck disable=SC2086
  run python scripts/finetune_smartturn.py train --name "$name" ${ARGS[$name]} 2>&1 \
    | grep --line-buffered -v -i -E "warn|torchvision|cls.__new__" | tee "runs/smartturn_ft/$name.log"
done
