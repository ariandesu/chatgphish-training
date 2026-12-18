#!/bin/bash
# A22: fp32 DeBERTa scoring of the A20 round-0 and final sets, each in the stored order and in a seed-22 order.
set -e
cd "$(dirname "$0")/.."
PY="$HOME/venv26/bin/python"
DEVICE="${DEVICE:-cuda}"  # A22 ran on cpu: WSL restarted or ran out of memory on the GPU path
LOG="runs/gpu_queue.log"
mkdir -p runs/a22
echo "[$(date '+%F %T')] A22 fp32 DeBERTa scoring (device $DEVICE) start at $(git rev-parse --short HEAD)" >> "$LOG"
for set in round_00 fusion_final deberta_final; do
  case "$set" in
    round_00) input="runs/evasion/round_00/candidates.parquet" ;;
    fusion_final) input="runs/evasion/fusion/final/candidates.parquet" ;;
    deberta_final) input="runs/evasion/deberta/final/candidates.parquet" ;;
  esac
  "$PY" baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input "$input" \
    --out "runs/a22/${set}_stored_order.csv" --fp32 --device "$DEVICE"
  "$PY" baselines_strong/score_saved.py --model-dir runs/deberta_v3_base_seed13_model --input "$input" \
    --out "runs/a22/${set}_seed22_order.csv" --fp32 --order-seed 22 --device "$DEVICE"
done
echo "[$(date '+%F %T')] A22 fp32 DeBERTa scoring end" >> "$LOG"
echo A22_SCORING_DONE
