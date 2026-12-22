#!/usr/bin/env bash
# Everything from raw data to the final numbers, in order. Each step skips work already done (cached clips,
# features, transcripts, trained models), so re-running after adding AMI meetings only does the new part.
#   scripts/reproduce.sh                 # all steps
#   STEPS="ami zeroshot classical ft asr fusion analysis" scripts/reproduce.sh
# Needs the GPU for ft and asr (CPU works but takes ~1 day). Logs: runs/reproduce/<step>.log.
#
# Not repeated here (one-off, ~11 GB of downloads, unchanged since phase 1):
#   uv run python scripts/build_smartturn.py download-test
#   uv run python scripts/build_smartturn.py download-train --languages eng,spa --max-gb 6.5
#   uv run python scripts/build_smartturn.py convert --workers 6
#   uv run python scripts/simulate_bob.py --manifest data/manifests/smartturn.parquet --out-source smartturn_bobsim --split test
#   (smartturn_bobsim_train: 4000 train clips, see src/turntaking/finetune_data.py)
#   uv run python scripts/predict_smartturn.py --manifest data/manifests/smartturn.parquet
#   CORES=16-19 scripts/run_baselines.sh smartturn
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:-"ami zeroshot classical ft asr fusion analysis"}
mkdir -p runs/reproduce
W="systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 nice -n 10"
PY="$W uv run --no-sync python"
AMI="ami_array ami_headset ami_headset_bobsim"
FT_RUNS="main_s0 main_s1 n500_s0 n1000_s0 n2000_s0 n500_s1 n1000_s1 n2000_s1 frozen_s0 amionly_s0 amionly_s1 whisper_amionly_s0 whisper_amionly_s1 whisper_amionly_lr1e4_s0"
step() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "== $(date +%T) $*"; }

if step ami; then
  log "AMI: download, pauses + labels + clips, Bob-sim copy, analysis"
  $PY scripts/download_ami.py                                  2>&1 | tee runs/reproduce/download.log
  $PY scripts/build_ami.py --done                              2>&1 | tee runs/reproduce/build_ami.log
  $PY scripts/simulate_bob.py --manifest data/manifests/ami_headset.parquet --out-source ami_headset_bobsim \
      --workers 6 --extend                                     2>&1 | tee runs/reproduce/simulate_bob.log
  $PY scripts/analyze_ami.py                                  2>&1 | tee runs/reproduce/analyze_ami.log
fi

if step zeroshot; then
  log "Smart Turn v3.2 zero-shot on AMI val+test (+ train, for the fusion stacker)"
  for src in $AMI; do
    $PY scripts/predict_smartturn.py --manifest data/manifests/$src.parquet --split val --split test --workers 6
    [[ -f data/fusion/smartturn_v3_train__$src.parquet ]] || \
      $PY scripts/predict_smartturn.py --manifest data/manifests/$src.parquet --split train --workers 6 \
        --out data/fusion/smartturn_v3_train__$src.parquet
  done 2>&1 | tee runs/reproduce/zeroshot.log
fi

if step classical; then
  log "voice features + classic models (+ evaluation reports)"
  { CORES=${CORES:-12-19} scripts/run_baselines.sh ami_headset ami_array
    EVAL_ONLY=1 CORES=${CORES:-12-19} scripts/run_baselines.sh ami_headset_bobsim; } 2>&1 | tee runs/reproduce/classical.log
fi

if step ft; then
  log "fine-tuned Smart Turn: train missing runs, then score every run on the current manifests"
  CORES=${CORES:-0-9} scripts/run_finetune.sh $FT_RUNS 2>&1 | tee runs/reproduce/ft_train.log
  for r in $FT_RUNS; do $PY scripts/finetune_smartturn.py predict --name $r; done 2>&1 | tee runs/reproduce/ft_predict.log
  $PY scripts/report_finetune.py --harness 2>&1 | tee runs/reproduce/ft_report.log
fi

if step asr; then
  log "Bob's speech-to-text on every AMI clip (GPU), WER"
  scripts/run_asr_gpu.sh 2>&1 | tee runs/reproduce/asr.log
fi

if step fusion; then
  log "sound + words: text models on train ASR, fusion, evaluation, Bob's timing"
  FT=smartturn_ft_main_s0 scripts/run_fusion.sh 2>&1 | tee runs/reproduce/fusion.log
  $PY scripts/fallback_tuning.py 2>&1 | tee runs/reproduce/fallback.log
fi

if step analysis; then
  log "error analysis"
  $PY scripts/error_analysis.py --model smartturn_ft_main_s0 --model lgbm 2>&1 | tee runs/reproduce/errors.log
fi
log done
