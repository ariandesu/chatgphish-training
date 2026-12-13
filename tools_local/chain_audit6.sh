#!/bin/bash
# A13: seeded random payload assignment (seed 13) - score with frozen models, DeBERTa retrain with phase-1 settings.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"; B="runs/indep_bank_seed13"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
log "start indep seed13 score"
"$PY" -u -m fusion.indep_bank score --bank-dir $B --device cuda > $B/score.log 2>&1
log "end indep seed13 score rc=$?"
mkdir -p $B/deberta
log "start indep seed13 deberta"
cd "$ROOT/baselines_strong"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
  --out "$ROOT/$B/deberta" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing \
  --extra-texts "$ROOT/$B/deberta_input.parquet" --extra-out "$ROOT/$B/deberta_scores.csv" > "$ROOT/$B/deberta.log" 2>&1
log "end indep seed13 deberta rc=$? AUDIT6_DONE"
