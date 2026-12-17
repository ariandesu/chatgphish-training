#!/bin/bash
# A16: frozen models on BrowseSafe-Bench, then DeBERTa (phase-1 settings, weights saved) on the same pages.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; L="$ROOT/runs/gpu_queue.log"; B="runs/browsesafe"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
if [ ! -f "$B/scores.parquet" ]; then
  log "start browsesafe score"; "$HOME/venv/bin/python" -u -m fusion.browsesafe score --device cuda > $B/score.log 2>&1; rc=$?; log "end browsesafe score rc=$rc"; [ $rc -eq 0 ] || exit $rc
fi
mkdir -p $B/deberta; log "start browsesafe deberta"
cd "$ROOT/baselines_strong"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
  --out "$ROOT/$B/deberta" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing \
  --save-model "$ROOT/runs/deberta_v3_base_seed13_model" \
  --extra-texts "$ROOT/$B/deberta_input.parquet" --extra-out "$ROOT/$B/deberta_scores.csv" > "$ROOT/$B/deberta.log" 2>&1
rc=$?; log "end browsesafe deberta rc=$rc $([ $rc -eq 0 ] && echo BROWSESAFE_DONE)"; exit $rc
