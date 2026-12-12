#!/bin/bash
# BIPIA cross-benchmark (TRAINING_PLAN VII-D): DeBERTa forward (retrained with the phase-1 settings), then FusionNN/LR-All reverse.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
mkdir -p runs/bipia/deberta
log "start bipia deberta (retrain, phase-1 settings)"
cd "$ROOT/baselines_strong"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
  --out "$ROOT/runs/bipia/deberta" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing \
  --extra-texts "$ROOT/runs/bipia/bipia_rows.parquet" --extra-out "$ROOT/runs/bipia/deberta_scores.csv" > "$ROOT/runs/bipia/deberta.log" 2>&1
log "end bipia deberta rc=$? $(tail -n 2 "$ROOT/runs/bipia/deberta.log" | tr '\n' ' ' | cut -c1-160)"
cd "$ROOT"
log "start bipia reverse"
"$HOME/venv/bin/python" -m fusion.bipia reverse --device cuda > runs/bipia/reverse.log 2>&1
log "end bipia reverse rc=$? BIPIA_GPU_DONE"
