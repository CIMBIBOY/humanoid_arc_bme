#!/usr/bin/env bash
# One swap-test instance (get-up only + hand-over to the REAL SONIC deploy + stand), headless.
#   run_swap.sh NAME IDX SEED CYCLES [swap_loop.py args]     output: $SWAP_OUT/NAME (default /media/satiadmin/data0/humanoid_arc_data/swap_runs)
set -euo pipefail
NAME=$1; IDX=$2; SEED=$3; CYC=$4; shift 4
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${SWAP_OUT:-/media/satiadmin/data0/humanoid_arc_data/swap_runs}/$NAME
mkdir -p "$OUT"
SCENE=${SCENE:-/media/satiadmin/data0/humanoid_arc_data/datasets/worldgen/scenes/wg0.2.0-house-001124}
export HUMANOID_ARC_DDS_DOMAIN=$((80 + 2 * IDX))
echo "[run_swap] $NAME idx=$IDX seed=$SEED cycles=$CYC domain=$HUMANOID_ARC_DDS_DOMAIN load=$(cut -d' ' -f1-3 /proc/loadavg)" > "$OUT/info.txt"
echo $$ > "$OUT/pid"
exec nice -n 5 "$H/py.sh" "$H/swap_loop.py" --scene "$SCENE" --out "$OUT/result.json" --seed "$SEED" --cycles "$CYC" \
  --getup-only --first-pose back --trip none --no-fg --zmq-out-port0 $((5700 + 30 * IDX)) "$@" > "$OUT/log.txt" 2>&1
