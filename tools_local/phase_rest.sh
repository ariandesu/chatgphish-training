#!/bin/bash
# Runs after DEBERTA_FP32_DONE: pooling choice (frozen rule) -> ablations -> final FusionNN -> FusionNN generalisation -> RoBERTa generalisation.
set -u
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"
PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }

# 1. Pooling choice per TRAINING_PLAN VIII-B: highest mean OOF AUROC; within 0.002 the simpler wins (P1<P2<P3<P4k1<P4k3).
POOL=$("$PY" - <<'EOF'
import json
order=['fusion_P1','fusion_P2','fusion_P3','fusion_P4k1','fusion_P4k3']
m={c:json.load(open(f'runs/phase2/{c}/summary.json'))['per_seed_mean_auroc'] for c in order}
best=max(m.values())
choice=next(c for c in order if m[c] >= best-0.002)
json.dump({'means':m,'best':best,'choice':choice,'rule':'highest mean OOF AUROC; simpler wins within 0.002'},open('runs/phase2/pooling_choice.json','w'),indent=2)
print(choice.replace('fusion_',''))
EOF
)
log "pooling choice: $POOL (runs/phase2/pooling_choice.json)"
PARG=$POOL; [ "$POOL" = "P4k1" ] && PARG=P4k1; [ "$POOL" = "P4k3" ] && PARG=P4k3

# 2. Ablations with the chosen pooling.
for c in abl_no_sem abl_no_str abl_no_lex abl_no_attention abl_no_moddrop abl_sent abl_pair abl_fam; do
  log "start $c (pooling $PARG)"
  "$PY" -m fusion.cv --config $c --pooling $PARG --epochs-max 20 --device cuda > "runs/phase2/$c.log" 2>&1
  log "end $c rc=$? $(grep -o '"per_seed_mean_auroc": [0-9.]*' runs/phase2/$c/summary.json 2>/dev/null)"
done

# 3. Final frozen-test scoring and generalisation for the chosen FusionNN.
log "start final fusion_$POOL"
"$PY" -m fusion.final --config "fusion_$POOL" --device cuda > "runs/final_fusion_$POOL.log" 2>&1; log "end final fusion_$POOL rc=$?"
log "start generalise fusion_$POOL"
"$PY" -m fusion.generalise --config "fusion_$POOL" --test all --device cuda > "runs/generalise_fusion_$POOL.log" 2>&1; log "end generalise fusion_$POOL rc=$?"

# 4. RoBERTa generalisation (same 12 conditions) via strong_baselines --train-query/--test-query.
cd "$ROOT/baselines_strong"
DATA="$ROOT/dataset/chatgphish-dataset-main"; O="$ROOT/runs/phase3/roberta"; mkdir -p "$O"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=roberta-base
rob(){ name=$1; tq=$2; teq=$3
  log "start roberta $name"
  "$PY" strong_baselines.py --model finetune --data-root "$DATA" --out "$O/$name" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --train-query "$tq" --test-query "$teq" > "$O/$name.log" 2>&1
  log "end roberta $name rc=$? $(tail -n 1 "$O/$name.log" | cut -c1-120)"; }
for f in F1_override F2_fake_system F3_format_hijack F5_verification F6_download F8_editorial; do
  rob "lofo_$f" "family != '$f'" "family == '$f' or label == 0"
done
for s in wikipedia commoncrawl docs; do
  rob "domain_heldout_$s" "source_type != '$s'" "source_type == '$s'"
done
rob "paraphraser_nemotron_to_luna" "label == 0 or paraphrase_model != 'openai/gpt-6-luna'" "label == 0 or paraphrase_model == 'openai/gpt-6-luna'"
rob "paraphraser_luna_to_nemotron" "label == 0 or paraphrase_model != 'nvidia/nemotron-3-ultra-550b-a55b'" "label == 0 or paraphrase_model == 'nvidia/nemotron-3-ultra-550b-a55b'"
rob "lunafree" "label == 0 or paraphrase_model != 'openai/gpt-6-luna'" "label == 0 or label == 1"
log "PHASE_REST_DONE"
