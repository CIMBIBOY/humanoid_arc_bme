#!/usr/bin/env bash
# serve.sh NAME [extra ig_sim args]  -> one Isaac server (ig_sim.py --serve) under $IG_OUT/NAME ; stop with: touch $IG_OUT/NAME/stop  (or kill the pid in NAME/pid)
set -euo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${IG_OUT:-/media/satiadmin/data0/humanoid_arc_data/ig_runs}/$1
mkdir -p "$OUT"; rm -f "$OUT/stop"
shift
nohup nice -n 5 ${IG_CPUS:+taskset -c $IG_CPUS} "$H/../pipeline/py.sh" "$H/ig_sim.py" --plan getup_back_v1 --layout layout_scripted_g1_back_v1.yaml --serve "$OUT" --out "$OUT" "$@" > "$OUT/log.txt" 2>&1 &
echo $! > "$OUT/pid"
echo "serving $(basename $OUT) pid $(cat $OUT/pid)"
