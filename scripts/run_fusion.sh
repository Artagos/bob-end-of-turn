#!/usr/bin/env bash
# Sound + words with Bob's real ASR: WER, fusion models, evaluation, timing. Reruns everything after
# scripts/run_asr.py has filled data/asr/ (see runs/fusion/asr_driver.sh and data/asr/plan.json).
#   FT=<model>  add the fine-tuned Smart Turn (data/preds/<model>__<source>.parquet) to late fusion
#   STEPS="wer train eval timing"  (default all)
set -eu
cd "$(dirname "$0")/.."
R="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 10-15 uv run --no-sync"
SOURCES="ami_array ami_headset_bobsim ami_headset"
STEPS=${STEPS:-"wer train eval timing"}
FTARG=${FT:+--ft-model $FT}

for src in $SOURCES; do
  if [[ $STEPS == *wer* ]]; then
    $R python scripts/run_asr.py --source $src --wer > /dev/null
  fi
done
for src in $SOURCES; do
  if [[ $STEPS == *train* ]]; then
    $R python scripts/train_fusion.py --source $src --train-asr-from ami_array --workers 6 $FTARG \
      2>&1 | grep -v -i warn | tee runs/fusion/train_$src.log
  fi
done
for src in $SOURCES; do
  if [[ $STEPS == *eval* ]]; then
    P() { for m in "$@"; do f=data/preds/${m}__${src}.parquet; [[ -f $f ]] && echo "--preds $f"; done; }
    main="fu_audio_lr fu_audio_lgbm smartturn_v3 fu_mfull_text_lr fu_manualw_text_lr fu_mfull_text_lr-asrtest
          fu_asr_text_lr fu_asrp_text_lr fu_audio_asrp_lr fu_late_audio_asrp fu_audio_asrp_st_lr
          fu_late_audio_asrp_st ${FT:+$FT fu_late_audio_ft fu_late_audio_asrp_ft fu_late_audio_asrp_st_ft}"
    $R python -m turntaking.eval --manifest data/fusion/manifest_$src.parquet $(P $main) --split test \
      --drop-leak --bootstrap 1000 --bootstrap-by speaker --out reports/eval_fusion_$src.md > /dev/null
    all=$(ls data/preds | sed -n "s/^\(fu_.*\)__$src.parquet$/\1/p")
    $R python -m turntaking.eval --manifest data/fusion/manifest_$src.parquet $(P smartturn_v3 $all ${FT:-}) \
      --split test --drop-leak --bootstrap 1000 --bootstrap-by speaker \
      --out runs/fusion/eval_all_$src.md > /dev/null
  fi
  if [[ $STEPS == *timing* ]]; then
    $R python scripts/eval_fusion_timing.py --source $src --audio fu_audio_lr --audio fu_audio_lgbm \
      --text fu_asrp_text_lr --text fu_audio_asrp_lr --text fu_late_audio_asrp_st \
      ${FT:+--audio $FT --text fu_late_audio_asrp_st_ft} --bootstrap 1000 | tee runs/fusion/timing_$src.md
  fi
done
