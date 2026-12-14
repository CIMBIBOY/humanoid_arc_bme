#!/usr/bin/env bash
# One pipeline instance (one Isaac Sim process, one robot, several cycles), headless unless STREAM=<port> is set.
#   [SCRIPT=sup_chain.py] run_instance.sh NAME IDX SEED CYCLES [extra args of the script; default pipeline_loop.py]
#   NAME  output folder name under $PIPE_OUT (default /media/satiadmin/data0/humanoid_arc_data/pipe_runs)
#   IDX   instance index 0..9: private DDS domain (70+3*IDX, loopback-only, tagged) and private SONIC debug ports (5700+30*IDX..)
#   SEED  random seed (start pose, friction, mass, PD gains, table layout, push)
# env: SCENE (default wg0.2.0-house-001124), STREAM=35748 (WebRTC, signalling = media port), PUBLIC_IP, NICE (default 5)
set -euo pipefail
NAME=$1; IDX=$2; SEED=$3; CYC=$4; shift 4
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${PIPE_OUT:-/media/satiadmin/data0/humanoid_arc_data/pipe_runs}/$NAME
mkdir -p "$OUT"
SCENE=${SCENE:-/media/satiadmin/data0/humanoid_arc_data/datasets/worldgen/scenes/wg0.2.0-house-001124}
export HUMANOID_ARC_DDS_DOMAIN=$((80 + 2 * IDX))
EXTRA=()
[[ -n ${STREAM:-} ]] && EXTRA+=(--stream "$STREAM")
echo "[run_instance] $NAME idx=$IDX seed=$SEED cycles=$CYC domain=$HUMANOID_ARC_DDS_DOMAIN out=$OUT" >&2
echo $$ > "$OUT/pid"
exec nice -n "${NICE:-5}" "$H/py.sh" "$H/${SCRIPT:-pipeline_loop.py}" --scene "$SCENE" --out "$OUT/result.json" --seed "$SEED" --cycles "$CYC" \
  --zmq-out-port0 $((5700 + 30 * IDX)) "${EXTRA[@]}" "$@" > "$OUT/log.txt" 2>&1
