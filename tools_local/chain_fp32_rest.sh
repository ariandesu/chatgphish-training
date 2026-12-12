#!/bin/bash
# Re-run P1-P3 and the 8 ablations with fp32 inference (A6 follow-up); bf16 outputs kept under *_bf16.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
keep(){ [ -e "runs/phase2/$1" ] && [ ! -e "runs/phase2/$1_bf16" ] && mv "runs/phase2/$1" "runs/phase2/$1_bf16"; [ -e "runs/phase2/$1.log" ] && [ ! -e "runs/phase2/$1_bf16.log" ] && mv "runs/phase2/$1.log" "runs/phase2/$1_bf16.log"; }
log "FP32REST_START (P1-P3 + 8 ablations)"
run(){ c=$1; p=$2; keep $c; log "start fp32 $c (pooling $p)"
  "$PY" -u -m fusion.cv --config $c --pooling $p --epochs-max 20 --device cuda > "runs/phase2/$c.log" 2>&1
  log "end fp32 $c rc=$? $(grep -o '"per_seed_mean_auroc": [0-9.]*' runs/phase2/$c/summary.json 2>/dev/null)"; }
run fusion_P1 P1; run fusion_P2 P2; run fusion_P3 P3
for c in abl_no_sem abl_no_str abl_no_lex abl_no_attention abl_no_moddrop abl_sent abl_pair abl_fam; do run $c P4k1; done
POOL=$("$PY" - <<'EOF'
import json
order=['fusion_P1','fusion_P2','fusion_P3','fusion_P4k1','fusion_P4k3']
m={c:json.load(open(f'runs/phase2/{c}/summary.json'))['per_seed_mean_auroc'] for c in order}
best=max(m.values())
choice=next(c for c in order if m[c] >= best-0.002)
json.dump({'means':m,'best':best,'choice':choice,'rule':'highest mean OOF AUROC; simpler wins within 0.002 (P1<P2<P3<P4k1<P4k3)','note':'A6/A10: all five variants rescored with fp32 inference (P4k1/P4k3 under A6, P1-P3 under A10); the choice is unchanged. bf16 values in pooling_choice_bf16.json'},open('runs/phase2/pooling_choice.json','w'),indent=2)
print(choice.replace('fusion_',''))
EOF
)
log "pooling choice (fp32, A10): $POOL"
log "FP32REST_DONE"
