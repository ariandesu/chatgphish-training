#!/bin/bash
# Usage: launch_detached.sh <script> : start a script detached from the calling session (survives Claude restarts).
ROOT="/mnt/f/Chatgphis training"
s="$ROOT/tools_local/$1"
sed -i 's/\r$//' "$s"
setsid nohup bash "$s" > "$ROOT/runs/${1%.sh}.out" 2>&1 < /dev/null &
echo "[$(date +%H:%M)] launched $1 detached (pid $!)" >> "$ROOT/runs/gpu_queue.log"
echo "launched $1 pid $!"
