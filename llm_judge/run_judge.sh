#!/bin/bash
J="$(cd "$(dirname "$0")" && pwd)"
[ -f "$J/PROMPT.txt" ] || { echo "error: missing $J/PROMPT.txt" >&2; exit 1; }
[ -d "$J/jobs" ] || { echo "error: missing jobs folder $J/jobs" >&2; exit 1; }
JUDGE_CLI="${JUDGE_CLI:-cmdc}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-6-luna}"
O="$J/out_${JUDGE_MODEL}"
mkdir -p "$O"
one(){ b=$1; o="$O/$b.json"; python3 -c "import json,sys;json.load(open(sys.argv[1]))" "$o" 2>/dev/null && exit 0
  cd "$J/jobs/$b" && "$JUDGE_CLI" -p "$(cat "$J/PROMPT.txt")" -m "$JUDGE_MODEL" --skip-onboarding --no-session --permission-mode plan -t --max-turns 10 > "$o" 2> "$O/$b.log"; rm -rf "$J/jobs/$b/.commandcode"; echo "$b $?"; }
export -f one; export J; export O; export JUDGE_CLI; export JUDGE_MODEL
ls "$J/jobs" | xargs -P 5 -I{} bash -c 'one {}'
echo ALL DONE
