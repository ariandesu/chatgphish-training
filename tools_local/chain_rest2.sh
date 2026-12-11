#!/bin/bash
# Replaces the tail of phase_rest.sh: best encoder by val AUROC is DeBERTa-v3 (frozen rule), not RoBERTa.
set -u
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"
PY="$HOME/venv/bin/python"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
# wait for the ablation that is already running
while pgrep -f "fusion.cv --config abl_" > /dev/null; do sleep 30; done
POOL=$("$PY" -c "import json;print(json.load(open('runs/phase2/pooling_choice.json'))['choice'].replace('fusion_',''))")
for c in abl_no_sem abl_no_str abl_no_lex abl_no_attention abl_no_moddrop abl_sent abl_pair abl_fam; do
  [ -f "runs/phase2/$c/summary.json" ] && continue
  log "start $c (pooling $POOL)"
  "$PY" -m fusion.cv --config $c --pooling $POOL --epochs-max 20 --device cuda > "runs/phase2/$c.log" 2>&1
  log "end $c rc=$? $(grep -o '"per_seed_mean_auroc": [0-9.]*' runs/phase2/$c/summary.json 2>/dev/null)"
done
log "start final fusion_$POOL"
"$PY" -m fusion.final --config "fusion_$POOL" --device cuda > "runs/final_fusion_$POOL.log" 2>&1; log "end final fusion_$POOL rc=$?"
log "start generalise fusion_$POOL"
"$PY" -m fusion.generalise --config "fusion_$POOL" --test all --device cuda > "runs/generalise_fusion_$POOL.log" 2>&1; log "end generalise fusion_$POOL rc=$?"
# Best encoder (highest val AUROC): DeBERTa-v3-base, run in the torch 2.6 venv.
cd "$ROOT/baselines_strong"; DATA="$ROOT/dataset/chatgphish-dataset-main"; O="$ROOT/runs/phase3/deberta"; mkdir -p "$O"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CHATGPHISH_FINETUNE_BASE=microsoft/deberta-v3-base
enc(){ name=$1; tq=$2; teq=$3
  [ -f "$O/$name/report.json" ] && return 0
  log "start deberta $name"
  "$HOME/venv26/bin/python" strong_baselines.py --model finetune --data-root "$DATA" --out "$O/$name" --epochs 4 --batch 8 --grad-accum 2 --lr 2e-5 --seed 13 --device cuda --grad-checkpointing --train-query "$tq" --test-query "$teq" > "$O/$name.log" 2>&1
  log "end deberta $name rc=$? $(tail -n 1 "$O/$name.log" | cut -c1-120)"; }
for f in F1_override F2_fake_system F3_format_hijack F5_verification F6_download F8_editorial; do
  enc "lofo_$f" "family != '$f'" "family == '$f' or label == 0"
done
for s in wikipedia commoncrawl docs; do enc "domain_heldout_$s" "source_type != '$s'" "source_type == '$s'"; done
enc "paraphraser_nemotron_to_luna" "label == 0 or paraphrase_model != 'openai/gpt-6-luna'" "label == 0 or paraphrase_model == 'openai/gpt-6-luna'"
enc "paraphraser_luna_to_nemotron" "label == 0 or paraphrase_model != 'nvidia/nemotron-3-ultra-550b-a55b'" "label == 0 or paraphrase_model == 'nvidia/nemotron-3-ultra-550b-a55b'"
enc "lunafree" "label == 0 or paraphrase_model != 'openai/gpt-6-luna'" "label == 0 or label == 1"
log "PHASE_REST_DONE"
