#!/bin/bash
# Recommendation follow-ups: single-view FusionNN CV (fp32) and matched-data (train-only) final fit.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
log "start trainonly fusion_P4k1"
"$PY" -u -m fusion.final --config fusion_P4k1 --train-only --device cuda > runs/final_trainonly.log 2>&1
log "end trainonly rc=$?"
for c in abl_sem_only abl_str_only abl_lex_only; do
  log "start fp32 $c (pooling P4k1)"
  "$PY" -u -m fusion.cv --config $c --pooling P4k1 --epochs-max 20 --device cuda > "runs/phase2/$c.log" 2>&1
  log "end fp32 $c rc=$? $(grep -o '"per_seed_mean_auroc": [0-9.]*' runs/phase2/$c/summary.json 2>/dev/null)"
done
log "REC_DONE"
