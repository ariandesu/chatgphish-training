#!/bin/bash
# A22: fp32 DeBERTa scoring of the A20 round-0 and final sets, each in the stored order and in a seed-22 order.
set -e
cd "$(dirname "$0")/.."
PY="$HOME/venv26/bin/python"
DEVICE="${DEVICE:-cuda}"
LOG="runs/gpu_queue.log"
export PYTORCH_NO_CUDA_MEMORY_CACHING=1 MALLOC_ARENA_MAX=2  # lower memory peak; the computation is unchanged
mkdir -p runs/a22
echo "[$(date '+%F %T')] A22 fp32 DeBERTa scoring (device $DEVICE) start at $(git rev-parse --short HEAD)" >> "$LOG"
# One model load for all six runs: repeated loads ran Windows out of commit memory.
jobs=()
for set in round_00 fusion_final deberta_final; do
  case "$set" in
    round_00) input="runs/evasion/round_00/candidates.parquet" ;;
    fusion_final) input="runs/evasion/fusion/final/candidates.parquet" ;;
    deberta_final) input="runs/evasion/deberta/final/candidates.parquet" ;;
  esac
  jobs+=(--job "$input" "runs/a22/${set}_stored_order.csv" none --job "$input" "runs/a22/${set}_seed22_order.csv" 22)
done
"$PY" baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model "${jobs[@]}" --fp32 --device "$DEVICE"
echo "[$(date '+%F %T')] A22 fp32 DeBERTa scoring end" >> "$LOG"
echo A22_SCORING_DONE
