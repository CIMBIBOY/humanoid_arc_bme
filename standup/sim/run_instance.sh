#!/usr/bin/env bash
# One Isaac chain instance (one Isaac Sim process, one robot, several cycles), headless unless STREAM=<port> is set.
#   [SCRIPT=sup_chain.py] run_instance.sh NAME IDX SEED CYCLES [extra args of the script]
#   NAME  output folder name under $PIPE_OUT (default $ARC_DATA_DIR/pipe_runs)
#   IDX   instance index 0..9: private DDS domain (80+2*IDX, loopback-only, tagged) and private SONIC ports (5700+30*IDX..)
#   SEED  random seed (start pose, push)
# env: SCENE (a worldgen scene folder; default $ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house-001124), DEPLOY / LDP (the patched
#      sim deploy and its library path, see sup_chain.py), STREAM=35748 (WebRTC), NICE (default 5); py.sh's variables (ISAACLAB_DIR, ...)
set -euo pipefail
NAME=$1; IDX=$2; SEED=$3; CYC=$4; shift 4
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z ${PIPE_OUT:-} ]]; then : "${ARC_DATA_DIR:?set PIPE_OUT (output root) or ARC_DATA_DIR (data root)}"; fi
OUT=${PIPE_OUT:-$ARC_DATA_DIR/pipe_runs}/$NAME
if [[ -z ${SCENE:-} ]]; then : "${ARC_DATA_DIR:?set SCENE (scene folder) or ARC_DATA_DIR (data root)}"; fi
SCENE=${SCENE:-$ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house-001124}
[[ -d $SCENE ]] || { echo "run_instance.sh: scene folder $SCENE not found" >&2; exit 1; }
mkdir -p "$OUT"
export HUMANOID_ARC_DDS_DOMAIN=$((80 + 2 * IDX))
EXTRA=()
[[ -n ${STREAM:-} ]] && EXTRA+=(--stream "$STREAM")
echo "[run_instance] $NAME idx=$IDX seed=$SEED cycles=$CYC domain=$HUMANOID_ARC_DDS_DOMAIN out=$OUT" >&2
echo $$ > "$OUT/pid"
exec nice -n "${NICE:-5}" "$H/py.sh" "$H/${SCRIPT:-sup_chain.py}" --scene "$SCENE" --out "$OUT/result.json" --seed "$SEED" --cycles "$CYC" \
  --zmq-out-port0 $((5700 + 30 * IDX)) "${EXTRA[@]}" "$@" > "$OUT/log.txt" 2>&1
