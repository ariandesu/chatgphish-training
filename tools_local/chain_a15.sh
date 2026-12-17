#!/bin/bash
# A15 label-sensitivity retrain: drop the two benign kinds the annotators dispute most on validation items.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; L="$ROOT/runs/gpu_queue.log"; B="runs/label_sensitivity/deberta"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
mkdir -p "$B"; rc=1
for try in 1 2 3; do
  log "start A15 deberta drop-kinds try $try"
  ( cd "$ROOT/baselines_strong"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
    "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
    --out "$ROOT/$B" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing \
    --train-query "not (benign_kind in ['hard_ai_note', 'hard_instruction'])" > "$ROOT/$B/run.log" 2>&1 ); rc=$?
  log "end A15 deberta drop-kinds try $try rc=$rc"
  [ $rc -eq 0 ] && break; sleep 60
done
log "start A15 fusion drop-kinds"
"$HOME/venv/bin/python" -u -m fusion.final --config fusion_P4k1 --train-only --drop-benign-kinds hard_ai_note,hard_instruction --device cuda > runs/label_sensitivity/fusion.log 2>&1
log "end A15 fusion drop-kinds rc=$? (deberta rc=$rc) A15_ALL_DONE"
