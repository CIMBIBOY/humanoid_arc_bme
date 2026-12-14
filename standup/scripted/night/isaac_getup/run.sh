#!/usr/bin/env bash
# run.sh NAME PLAN LAYOUT POSE SEEDS [extra ig_sim args]   -> $IG_OUT/NAME (result.json, log.txt, pid)
set -euo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${IG_OUT:-/media/satiadmin/data0/humanoid_arc_data/ig_runs}/$1
mkdir -p "$OUT"
PLAN=$2; LAY=$3; POSE=$4; SEEDS=$5; shift 5
nohup nice -n 5 "$H/../pipeline/py.sh" "$H/ig_sim.py" --plan "$PLAN" --layout "$LAY" --pose "$POSE" --seeds "$SEEDS" --out "$OUT" "$@" > "$OUT/log.txt" 2>&1 &
echo $! > "$OUT/pid"
echo "started $(basename $OUT) pid $(cat $OUT/pid)"
