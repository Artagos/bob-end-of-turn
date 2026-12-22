#!/usr/bin/env bash
# Phase-2 redo: every clip of the three AMI sources, all splits, on the GPU (same faster-whisper small model and
# decoding options as Bob; 2.8% word difference vs Bob's CPU int8 on a 300-clip check, same WER vs manual).
# The earlier CPU budget run is kept in data/asr/cpu/.
set -u
cd "$(dirname "$0")/.."
NV=$(ls -d "$PWD"/.venv/lib/python3*/site-packages/nvidia/{cublas,cudnn,cuda_runtime,cuda_nvrtc}/lib | tr '\n' ':')
export LD_LIBRARY_PATH=$NV${LD_LIBRARY_PATH:-}
R="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 nice -n 10 taskset -c 10-15 .venv/bin/python"
# (first run only: rm -f data/asr/ami_array.parquet; the CPU copy lives in data/asr/cpu/)
for src in ami_array ami_headset ami_headset_bobsim; do
  $R scripts/run_asr.py --source $src --device cuda --workers 2 --threads 3 --chunk 600
  $R scripts/run_asr.py --source $src --wer
  echo "DONE $src"
done
echo ALLDONE
