#!/bin/bash
# External audit: page-disjoint CV sensitivity (seeds and roots may cross folds) for P4k1 and LR-All.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
mkdir -p runs/phase2_pagegroup
for c in fusion_P4k1 lr_all; do
  log "start pagecv $c"
  "$PY" -u -m fusion.cv --config $c --pooling P4k1 --epochs-max 20 --device cuda --grouping page > "runs/phase2_pagegroup/$c.log" 2>&1
  log "end pagecv $c rc=$? $(grep -o '"per_seed_mean_auroc": [0-9.]*' runs/phase2_pagegroup/$c/summary.json 2>/dev/null)"
done
log "PAGECV_DONE"
