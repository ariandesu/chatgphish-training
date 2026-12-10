#!/bin/bash
# Detached chain (survives Claude session restarts): DeBERTa fp32 -> phase_rest.sh
ROOT="/mnt/f/Chatgphis training"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
cd "$ROOT/baselines_strong"
if [ ! -f "$ROOT/runs/phase1/deberta_v3_base_seed13/report.json" ]; then
  log "start deberta_v3_base_seed13 (fp32, grad checkpointing, detached)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
    --out "$ROOT/runs/phase1/deberta_v3_base_seed13" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 \
    --device cuda --no-bf16 --grad-checkpointing > "$ROOT/runs/phase1/deberta_v3_base_seed13.log" 2>&1
  log "end deberta_v3_base_seed13 rc=$? $(tail -n 1 "$ROOT/runs/phase1/deberta_v3_base_seed13.log" | cut -c1-140)"
fi
log "DEBERTA_FP32_DONE"
bash "$ROOT/tools_local/phase_rest.sh"
