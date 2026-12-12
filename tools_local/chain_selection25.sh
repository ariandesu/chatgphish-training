#!/bin/bash
# Round-2 audit A4: sentence-selection check on all 25 CV folds (P4k1, fp32 inference).
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
echo "[$(date +%H:%M)] start selection_check 25 folds" >> "$L"
"$PY" -u -m fusion.selection_check --all-folds --epochs 10 --device cuda > runs/phase2/selection_check_25.log 2>&1
echo "[$(date +%H:%M)] end selection_check 25 folds rc=$? SELECTION25_DONE" >> "$L"
