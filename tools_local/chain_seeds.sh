#!/bin/bash
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT" || exit 1
L="$ROOT/runs/gpu_queue.log"; log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
for s in 52 62 72 82; do
  O="runs/seeds/fusion_s$s"; [ -f "$O/fusion_P4k1/meta.json" ] && continue
  mkdir -p "$O"; log "start seeds fusion $s"
  "$HOME/venv/bin/python" -u -m fusion.final --config fusion_P4k1 --train-only --seed $s --out "$O" --device cuda > "$O/run.log" 2>&1
  rc=$?; log "end seeds fusion $s rc=$rc"; [ $rc -eq 0 ] || exit $rc
done
cd "$ROOT/baselines_strong" || exit 1
for s in 23 33 43 53; do
  O="$ROOT/runs/seeds/deberta_s$s"; [ -f "$O/report.json" ] && continue
  mkdir -p "$O"; log "start seeds deberta $s"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
    "$HOME/venv26/bin/python" -u strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
    --out "$O" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed $s --device cuda --grad-checkpointing \
    --save-model "$ROOT/runs/seeds/deberta_s${s}_model" > "$O/run.log" 2>&1
  rc=$?; log "end seeds deberta $s rc=$rc"; [ $rc -eq 0 ] || exit $rc
done
log "SEEDS_DONE"
