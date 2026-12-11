#!/bin/bash
# Amendment A6: re-run FusionNN with fp32 inference (float64 scores). Keeps bf16 outputs under *_bf16.
set -u
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"
PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
keep(){ [ -e "$1" ] && [ ! -e "$1_bf16" ] && mv "$1" "$1_bf16"; }

log "FP32_START (amendment A6)"
keep runs/phase2/fusion_P4k1; keep runs/phase2/fusion_P4k3
[ -e runs/phase2/pooling_choice.json ] && [ ! -e runs/phase2/pooling_choice_bf16.json ] && mv runs/phase2/pooling_choice.json runs/phase2/pooling_choice_bf16.json
keep runs/final/fusion_P4k1; keep runs/phase3/fusion_P4k1

for c in fusion_P4k1 fusion_P4k3; do
  p=${c#fusion_}
  log "start fp32 $c"
  "$PY" -m fusion.cv --config $c --pooling $p --epochs-max 20 --device cuda > "runs/phase2/${c}_fp32.log" 2>&1
  log "end fp32 $c rc=$? $(grep -o '"per_seed_mean_auroc": [0-9.]*' runs/phase2/$c/summary.json 2>/dev/null)"
done

POOL=$("$PY" - <<'EOF'
import json
order=['fusion_P1','fusion_P2','fusion_P3','fusion_P4k1','fusion_P4k3']
m={c:json.load(open(f'runs/phase2/{c}/summary.json'))['per_seed_mean_auroc'] for c in order}
best=max(m.values())
choice=next(c for c in order if m[c] >= best-0.002)
json.dump({'means':m,'best':best,'choice':choice,'rule':'highest mean OOF AUROC; simpler wins within 0.002 (P1<P2<P3<P4k1<P4k3)','note':'A6: P4k1/P4k3 rescored with fp32 inference; P1-P3 bf16-scored'},open('runs/phase2/pooling_choice.json','w'),indent=2)
print(choice.replace('fusion_',''))
EOF
)
log "fp32 pooling choice: $POOL"
if [ "$POOL" != "P4k1" ]; then log "POOLING CHANGED to $POOL; stopping for a decision"; log "FP32_STOPPED"; exit 0; fi

log "start fp32 final fusion_P4k1"
"$PY" -m fusion.final --config fusion_P4k1 --device cuda > runs/final_fusion_P4k1_fp32.log 2>&1; log "end fp32 final rc=$?"
log "start fp32 generalise fusion_P4k1"
"$PY" -m fusion.generalise --config fusion_P4k1 --test all --device cuda > runs/generalise_fusion_P4k1_fp32.log 2>&1; log "end fp32 generalise rc=$?"
log "FP32_DONE"
