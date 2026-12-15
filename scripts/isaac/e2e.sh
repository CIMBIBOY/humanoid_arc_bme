#!/usr/bin/env bash
# The whole supervised session in one command: Isaac + the onboard stack + the operator web page + the behaviour supervisor that owns SONIC.
# The robot starts lying on its back; the page's behaviour panel (Get up -> hand-over -> SONIC, Stop, Damp, walk / grab) drives the real chain
# and the page's teleop, click-to-go and sentences reach SONIC through the supervisor's gateway (docs/behaviour_chain.md).
#   e2e.sh [NAME] [extra args of scripts/isaac/sim_ui.py]       NAME: output folder (default e2e_<time>); IDX: instance 0..9 (default 0)
# Prints SIM_UI_READY <url with token> when the page is up. Stop with Ctrl-C / SIGTERM: damps the robot, ends the supervisor, then the run.
# env (machine paths never live in the repo):
#   ISAACLAB_DIR   IsaacLab checkout with Isaac Sim 5.1 (py.sh)        ARC_DEPS / HUMANOID_ARC_ASSETS   see standup/sim/py.sh
#   SONIC_ENV      folder whose env.sh sets DEPLOY (the patched sim deploy), LDP (its libraries), HUMANOID_ARC_DDS_PATHS, ARC_DDS_LD
#   ARC_DATA_DIR   data root: outputs go to $ARC_DATA_DIR/pipe_runs/NAME (or PIPE_OUT), default scene below
#   SCENE          a worldgen scene folder (default $ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house-001124)
#   IDX            instance: private DDS domain 80+2*IDX (loopback, tagged), supervised ports 5700+30*IDX.., page port 8780+IDX (UI_PORT)
#   UI_HOST        bind address of the page (default 127.0.0.1; loopback or a Tailscale address only)     NICE   default 5
#   OVERRUN_FACTOR SIM ONLY on a loaded shared PC: the get-up runner's loop-overrun factor (default 4; empty or 0 = the layout as pinned)
#   YOLO           optional YOLO-seg ONNX file for the detector
#   HUMANOID_ARC_SIM_LIDAR=0   REQUIRED on Isaac Sim 5.1: the simulated RTX lidar needs Isaac 6 (isaacsim.sensors.experimental); without it the run is camera-only
set -euo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${1:-e2e_$(date +%Y%m%d_%H%M%S)}; [[ $# -gt 0 ]] && shift
IDX=${IDX:-0}
if [[ -z ${PIPE_OUT:-} ]]; then : "${ARC_DATA_DIR:?set PIPE_OUT (output root) or ARC_DATA_DIR (data root)}"; fi
OUT=${PIPE_OUT:-$ARC_DATA_DIR/pipe_runs}/$NAME
if [[ -z ${SCENE:-} ]]; then : "${ARC_DATA_DIR:?set SCENE (scene folder) or ARC_DATA_DIR (data root)}"; fi
SCENE=${SCENE:-$ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house-001124}
[[ -d $SCENE ]] || { echo "e2e.sh: scene folder $SCENE not found" >&2; exit 1; }
mkdir -p "$OUT"
export HUMANOID_ARC_DDS_DOMAIN=$((80 + 2 * IDX))
ARGS=(--scene "$SCENE" --host "${UI_HOST:-127.0.0.1}" --port "${UI_PORT:-$((8780 + IDX))}" --behaviour --port-base $((5700 + 30 * IDX))
      --run-dir "$OUT" --nav --overrun-factor "${OVERRUN_FACTOR-4}")
[[ -n ${YOLO:-} ]] && ARGS+=(--yolo "$YOLO")
echo "[e2e] $NAME idx=$IDX domain=$HUMANOID_ARC_DDS_DOMAIN out=$OUT (log: $OUT/log.txt)" >&2
echo $$ > "$OUT/pid"
nice -n "${NICE:-5}" "$H/../../standup/sim/py.sh" "$H/sim_ui.py" "${ARGS[@]}" "$@" > "$OUT/log.txt" 2>&1 &
RUN=$!
kids() { local c; for c in $(ps -o pid= --ppid "$1"); do kids "$c"; echo "$c"; done; }
stop() {   # explicit pids: the run's own process tree; SIGTERM lets sim_ui damp the robot and end the supervisor, SIGKILL only after 90 s
  local all="$(kids "$RUN") $RUN" w p alive
  kill $all 2>/dev/null || true
  for w in $(seq 90); do
    alive=0; for p in $all; do kill -0 "$p" 2>/dev/null && alive=1; done
    [[ $alive == 0 ]] && break
    sleep 1
  done
  kill -9 $all 2>/dev/null || true
}
trap 'stop; exit 143' INT TERM
until grep -q -e SIM_UI_READY -e SIM_UI_TRACEBACK "$OUT/log.txt" 2>/dev/null; do
  kill -0 "$RUN" 2>/dev/null || { echo "[e2e] the run ended before the page was up; see $OUT/log.txt" >&2; exit 1; }
  sleep 2
done
grep -h -e SIM_UI_READY -e SIM_UI_TRACEBACK "$OUT/log.txt"
wait "$RUN"
