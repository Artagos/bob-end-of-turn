#!/usr/bin/env bash
# Features + classical baselines + evaluation for the given sources.
#   CORES=11-14 scripts/run_baselines.sh ami_headset ami_array smartturn
# - models trained on ami_headset are also scored on ami_array (far-field gap, no retraining);
# - --drop-leak removes clips that already contain the next speaker (AMI; no-op elsewhere);
# - Smart Turn clips get their trailing silence cut to 200 ms (its length differs by class there);
# - every data/preds/*__<source>.parquet is evaluated (the pretrained Smart Turn too, if present);
#   on smartturn its thresholds are not picked on val (val is in its training data).
# Re-evaluate only: EVAL_ONLY=1 scripts/run_baselines.sh ami_array
set -euo pipefail
cd "$(dirname "$0")/.."
CORES=${CORES:-11-14}
BOOT=${BOOT:-1000}
run() { systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c "$CORES" uv run --no-sync "$@"; }

if [[ -z ${EVAL_ONLY:-} ]]; then
  for src in "$@"; do
    extra=()
    [[ $src == ami_headset ]] && extra=(--also-test ami_array --also-test ami_headset_bobsim)
    [[ $src == smartturn ]] && extra=(--trim-silence-ms 200)
    run python scripts/train_classical.py --train "$src" "${extra[@]}" --drop-leak --workers 4
  done
fi

for src in "$@"; do
  preds=()
  for p in data/preds/*__"$src".parquet; do preds+=(--preds "$p"); done
  extra=()
  [[ $src == smartturn ]] && extra=(--ignore-val smartturn_v3 --ignore-val smartturn_v3_fp32 \
                                    --ignore-val smartturn_v3_trim200 --bootstrap 200)
  run python -m turntaking.eval --manifest "data/manifests/$src.parquet" "${preds[@]}" \
    --split test --drop-leak --bootstrap "$BOOT" "${extra[@]}" --out "reports/eval_$src.md" > /dev/null
  if [[ $src == ami_* ]]; then  # Bob's case: one person talking, nobody jumps in
    run python -m turntaking.eval --manifest "data/manifests/$src.parquet" "${preds[@]}" --split test \
      --drop-leak --query "reason != 'floor_taken'" --bootstrap "$BOOT" \
      --out "reports/eval_${src}_no_floor_taken.md" > /dev/null
  fi
  echo "reports/eval_$src.md"
done
