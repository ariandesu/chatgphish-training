#!/bin/bash
# Audit 5: final fits of the semantic-only and no-structural variants for operating-point comparison.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
for c in abl_sem_only abl_no_str; do
  log "start final $c"
  "$PY" -u -m fusion.final --config $c --device cuda > "runs/final_$c.log" 2>&1
  log "end final $c rc=$?"
done
log "AUDIT5_FINALS_DONE"
