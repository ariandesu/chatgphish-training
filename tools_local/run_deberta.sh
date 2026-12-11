#!/bin/bash
# DeBERTa-v3 baseline (float32 weights, bf16 autocast, gradient checkpointing). Run detached.
ROOT="/mnt/f/Chatgphis training"; L="$ROOT/runs/gpu_queue.log"
cd "$ROOT/baselines_strong"
echo "[$(date +%H:%M)] start deberta_v3_base_seed13 (float32 weights, bf16, grad ckpt, detached)" >> "$L"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
"$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
  --out "$ROOT/runs/phase1/deberta_v3_base_seed13" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 \
  --device cuda --grad-checkpointing > "$ROOT/runs/phase1/deberta_v3_base_seed13.log" 2>&1
echo "[$(date +%H:%M)] end deberta_v3_base_seed13 rc=$? $(tail -n 1 "$ROOT/runs/phase1/deberta_v3_base_seed13.log" | cut -c1-140)" >> "$L"
