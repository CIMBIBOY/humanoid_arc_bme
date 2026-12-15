#!/usr/bin/env bash
# The whole supervised session in one command: the operator web page on the real chain, in two Isaac processes so no sensor render can delay rt/lowstate.
#   physics process  scripts/isaac/sim_physics.py --behaviour   world + robot + rt/lowstate + motors, and the behaviour supervisor that owns SONIC
#   render process   scripts/isaac/sim_ui.py --physics-link     sensors + onboard stack + the page; the robot is posed from the physics process
# The robot starts lying on its back; the page's behaviour panel (Get up -> hand-over -> SONIC, Stop, Damp, walk / grab) drives the real chain, and
# the page's teleop, click-to-go and sentences reach SONIC through the supervisor's gateway (docs/behaviour_chain.md, isaac/remote.py).
#   e2e.sh [NAME] [extra args of scripts/isaac/sim_ui.py]       NAME: output folder (default e2e_<time>); IDX: instance 0..9 (default 0)
# Prints SIM_UI_READY <url with token> when the page is up. Stop with Ctrl-C / SIGTERM: damps the robot, ends the supervisor, prints the performance lines.
# env (machine paths never live in the repo):
#   ISAACLAB_DIR   IsaacLab checkout with Isaac Sim 5.1 (py.sh)        ARC_DEPS / HUMANOID_ARC_ASSETS   see standup/sim/py.sh
#   SONIC_ENV      folder whose env.sh sets DEPLOY (the patched sim deploy), LDP (its libraries), HUMANOID_ARC_DDS_PATHS, ARC_DDS_LD
#   ARC_DATA_DIR   data root: outputs go to $ARC_DATA_DIR/pipe_runs/NAME (or PIPE_OUT), default scene below
#   SCENE          a worldgen scene folder (default $ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house-001124)
#   IDX            instance: private DDS domain 80+2*IDX (loopback, tagged), supervised ports 5700+30*IDX.., page port 8780+IDX (UI_PORT)
#   UI_HOST        bind address of the page (default 127.0.0.1; loopback or a Tailscale address only)     NICE   default 5
#   OVERRUN_FACTOR SIM ONLY on a loaded shared PC: the get-up runner's loop-overrun factor (default 4; empty or 0 = the layout as pinned)
#   (SIM ONLY) $OUT/sim_only_push.json is the push trigger of scripts/isaac/showcase.py (isaac/sim_push.py)
#   REPLAY_LOG     default 1: the physics process logs the robot's pose (100 Hz) to $OUT/replay; with --record the page's process adds the scene objects and the panel
#                  stream there (no main-view rendering while the robot runs); then: scripts/isaac/replay_render.py --run $OUT   renders the video offline
#   TRACE=1        physics process writes physics/truth_trace.npz (50 Hz pelvis / feet ground truth) at the end
#   G1_SIM_LIMITS  the limits file of the session (default config/g1_limits_today.yaml, the robot's run profile: vx 0.5 m/s; the shipped
#                  g1_limits.yaml caps forward at 0.2 m/s, below SONIC's 0.3 m/s walking dead band, so the robot would stand)
#   YOLO           optional YOLO-seg ONNX file for the detector
#   G1_SIM_ROBOT_CONFIG  default 1 here: the session's operator runtime and obstacle stage take config/robot_runtime.yaml (turn clearances, walk hold,
#                  deadman inhibit ...) exactly as `serve` does on the robot; 0 = the plain sim defaults. The safety layer is armed during walking and
#                  off only in the grab sub-mode (state.safety.label of the page: "ARMED (camera only, no lidar)" / "OFF (grab)").
# Isaac Sim 5.1 has no RTX lidar (Isaac Sim 6 does): the rig is then camera-only, the camera is the obstacle sensor (isaac/sensors.py, session.py).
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
[[ -z ${HAB_SIM_AUTONOMY_YAML:-} ]] && export HAB_SIM_AUTONOMY_YAML=$(python3 "$H/make_sim_autonomy.py" "$OUT/autonomy_sim.yaml")   # SIM ONLY: the robot's autonomy + lidar overlay + sim nav evidence keys
rm -f "$OUT/link.json"
export HUMANOID_ARC_DDS_DOMAIN=$((80 + 2 * IDX))
export G1_SIM_ROBOT_CONFIG=${G1_SIM_ROBOT_CONFIG:-1}
export G1_SIM_LIMITS=${G1_SIM_LIMITS:-$H/../../config/g1_limits_today.yaml}
PY=$H/../../standup/sim/py.sh
PHYS_ARGS=(--scene "$SCENE" --behaviour --port-base $((5700 + 30 * IDX)) --link-file "$OUT/link.json" --run-dir "$OUT/physics"
           --overrun-factor "${OVERRUN_FACTOR-4}" --seconds 86400 --sim-push-file "$OUT/sim_only_push.json")
[[ ${REPLAY_LOG:-1} == 1 ]] && PHYS_ARGS+=(--state-log "$OUT/replay")   # the robot's state log for the offline video (scripts/isaac/replay_render.py); REPLAY_LOG=0 turns it off
[[ -n ${TRACE:-} ]] && PHYS_ARGS+=(--trace)      # TRACE=1: 50 Hz ground truth of the pelvis and feet in $OUT/physics/truth_trace.npz (next to the supervisor's fire_N.npz)
UI_ARGS=(--scene "$SCENE" --host "${UI_HOST:-127.0.0.1}" --port "${UI_PORT:-$((8780 + IDX))}" --physics-link "$OUT/link.json" --run-dir "$OUT/ui" --nav)
[[ -n ${YOLO:-} ]] && UI_ARGS+=(--yolo "$YOLO")
[[ ${REPLAY_LOG:-1} == 1 ]] && UI_ARGS+=(--replay-dir "$OUT/replay")
echo "[e2e] $NAME idx=$IDX domain=$HUMANOID_ARC_DDS_DOMAIN out=$OUT (logs: $OUT/physics.log, $OUT/log.txt)" >&2
echo $$ > "$OUT/pid"
nice -n "${NICE:-5}" "$PY" "$H/sim_physics.py" "${PHYS_ARGS[@]}" > "$OUT/physics.log" 2>&1 &
PHYS=$!
nice -n "${NICE:-5}" "$PY" "$H/sim_ui.py" "${UI_ARGS[@]}" "$@" > "$OUT/log.txt" 2>&1 &
UI=$!
kids() { local c; for c in $(ps -o pid= --ppid "$1"); do kids "$c"; echo "$c"; done; }
stop() {   # explicit pids: this run's own process trees; SIGTERM lets the page end and the physics process damp the robot and end the supervisor; SIGKILL only after 90 s
  local all="$(kids "$UI") $UI $(kids "$PHYS") $PHYS" w p alive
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
  kill -0 "$UI" 2>/dev/null && kill -0 "$PHYS" 2>/dev/null || { echo "[e2e] a process ended before the page was up; see $OUT/physics.log and $OUT/log.txt" >&2; stop; exit 1; }
  sleep 2
done
grep -h -e SIM_UI_READY -e SIM_UI_TRACEBACK "$OUT/log.txt"
while kill -0 "$UI" 2>/dev/null && kill -0 "$PHYS" 2>/dev/null; do sleep 2; done
stop
