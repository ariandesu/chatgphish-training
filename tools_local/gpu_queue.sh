#!/bin/bash
# Phase 1 GPU queue (run inside WSL). One job at a time; OOM -> retry with gradient checkpointing.
set -u
ROOT="/mnt/f/Chatgphis training"
PY="$HOME/venv/bin/python"
DATA="$ROOT/dataset/chatgphish-dataset-main"
OUT="$ROOT/runs/phase1"
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/baselines_strong" || exit 1

run() {  # name, then command args
  local name="$1"; shift
  if [ -f "$OUT/$name/report.json" ]; then echo "[$(date +%H:%M)] skip $name (done)"; return 0; fi
  echo "[$(date +%H:%M)] start $name"
  "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  if [ $rc -ne 0 ] && grep -qi "out of memory" "$OUT/$name.log"; then
    echo "[$(date +%H:%M)] $name OOM -> retry with --grad-checkpointing"
    "$@" --grad-checkpointing > "$OUT/$name.log" 2>&1; rc=$?
  fi
  echo "[$(date +%H:%M)] end $name rc=$rc $(tail -n 1 "$OUT/$name.log" | cut -c1-160)"
}

embed() {
  if [ -f "$ROOT/fusion/run_embed.py" ]; then
    echo "[$(date +%H:%M)] start embeddings"
    (cd "$ROOT" && "$PY" -m fusion.run_embed --out runs/cache > "$OUT/embeddings.log" 2>&1); echo "[$(date +%H:%M)] end embeddings rc=$?"
  else
    echo "[$(date +%H:%M)] embeddings deferred (run_embed.py not written yet)"; return 1
  fi
}

run protectai "$PY" strong_baselines.py --model protectai --data-root "$DATA" --out "$OUT/protectai" --device cuda
embed; EMB=$?
CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base run deberta_v3_base_seed13 "$PY" strong_baselines.py --model finetune --data-root "$DATA" --out "$OUT/deberta_v3_base_seed13" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda
[ $EMB -ne 0 ] && { embed; EMB=$?; }
CHATGPHISH_FINETUNE_BASE=roberta-base run roberta_base_seed13 "$PY" strong_baselines.py --model finetune --data-root "$DATA" --out "$OUT/roberta_base_seed13" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda
CHATGPHISH_FINETUNE_BASE=answerdotai/ModernBERT-base run modernbert_base_seed13 "$PY" strong_baselines.py --model finetune --data-root "$DATA" --out "$OUT/modernbert_base_seed13" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda
[ $EMB -ne 0 ] && embed
echo "[$(date +%H:%M)] GPU_QUEUE_DONE"
