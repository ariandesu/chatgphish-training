#!/bin/bash
J="$(cd "$(dirname "$0")" && pwd)"
one(){ b=$1; o="$J/out/$b.json"; python3 -c "import json,sys;json.load(open(sys.argv[1]))" "$o" 2>/dev/null && exit 0
  cd "$J/jobs/$b" && commandcode -p "$(cat "$J/PROMPT.txt")" -m gpt-6-luna --skip-onboarding --no-session --permission-mode plan -t --max-turns 10 > "$o" 2> "$J/out/$b.log"; rm -rf "$J/jobs/$b/.commandcode"; echo "$b $?"; }
export -f one; export J
ls "$J/jobs" | xargs -P 5 -I{} bash -c 'one {}'
echo ALL DONE
