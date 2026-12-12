#!/bin/bash
# A12 part 2: refit ablation finals with their CV pooling, score the independent bank, DeBERTa (phase-1 settings) on the bank.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
until grep -q "LATENCY_DONE" "$L"; do sleep 20; done
for c in abl_sem_only abl_no_str; do
  log "start final (fixed pooling) $c"
  "$PY" -u -m fusion.final --config $c --device cuda > "runs/final_$c.log" 2>&1
  log "end final $c rc=$?"
done
log "start indep score"
"$PY" -u -m fusion.indep_bank score --device cuda > runs/indep_bank/score.log 2>&1
log "end indep score rc=$? $(grep -i 'max.*diff' runs/indep_bank/score.log | tail -2 | tr '\n' ' ' | cut -c1-150)"
mkdir -p runs/indep_bank/deberta
log "start indep deberta (retrain, phase-1 settings)"
cd "$ROOT/baselines_strong"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base \
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$ROOT/dataset/chatgphish-dataset-main" \
  --out "$ROOT/runs/indep_bank/deberta" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing \
  --extra-texts "$ROOT/runs/indep_bank/deberta_input.parquet" --extra-out "$ROOT/runs/indep_bank/deberta_scores.csv" > "$ROOT/runs/indep_bank/deberta.log" 2>&1
log "end indep deberta rc=$? AUDIT5B_DONE"
