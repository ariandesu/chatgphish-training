#!/bin/bash
# A15 label-sensitivity retrains (disputed benign kinds dropped): FusionNN train-only, then DeBERTa (phase-1 settings).
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; L="$ROOT/runs/gpu_queue.log"; B="runs/label_sensitivity/deberta"; F="runs/label_sensitivity/fusion/fusion_P4k1/meta.json"
K="hard_ai_note,hard_instruction"; log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
mkdir -p "$B"
if [ ! -f "$F" ]; then
  log "start A15 fusion drop-kinds"
  "$HOME/venv/bin/python" -u -m fusion.final --config fusion_P4k1 --train-only --drop-benign-kinds $K --device cuda > runs/label_sensitivity/fusion.log 2>&1
  rc=$?; log "end A15 fusion drop-kinds rc=$rc"; [ $rc -eq 0 ] || exit $rc
fi
log "start A15 deberta drop-kinds"
cd "$ROOT/baselines_strong"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
  --out "$ROOT/$B" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing \
  --train-query "not (benign_kind in ['hard_ai_note', 'hard_instruction'])" > "$ROOT/$B/run.log" 2>&1
rc=$?; log "end A15 deberta drop-kinds rc=$rc $([ $rc -eq 0 ] && echo A15_DEBERTA_OK)"; exit $rc
