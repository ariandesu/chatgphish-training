#!/bin/bash
# A12: matched-batch latency (batch 1, 8, 32; cuda and cpu; FusionNN and DeBERTa). Waits for the final fits.
ROOT="/mnt/f/Chatgphis training"; cd "$ROOT"; L="$ROOT/runs/gpu_queue.log"
log(){ echo "[$(date +%H:%M)] $*" >> "$L"; }
until grep -q "AUDIT5_FINALS_DONE" "$L"; do sleep 20; done
mkdir -p runs/latency/matched
log "start latency matched"
for dev in cuda cpu; do for b in 1 8 32; do
  "$HOME/venv/bin/python" -m fusion.latency --model fusion --device $dev --batch-size $b --out runs/latency/matched/fusion_${dev}_b$b.json > runs/latency/matched/fusion_${dev}_b$b.log 2>&1; echo "fusion $dev b$b rc=$?" >> runs/latency/matched/rc.txt
  "$HOME/venv26/bin/python" -m fusion.latency --model deberta --device $dev --batch-size $b --out runs/latency/matched/deberta_${dev}_b$b.json > runs/latency/matched/deberta_${dev}_b$b.log 2>&1; echo "deberta $dev b$b rc=$?" >> runs/latency/matched/rc.txt
done; done
log "end latency matched $(grep -c 'rc=0' runs/latency/matched/rc.txt)/12 ok LATENCY_DONE"
