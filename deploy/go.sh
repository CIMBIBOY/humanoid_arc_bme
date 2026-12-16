#!/bin/bash
# ONE command for the sensor stack + web client with the lidar guard on:
#   terminal 1:  the SONIC deploy (as before, keep `O` there)        terminal 2:  ./deploy/go.sh
# Starts the Livox driver + DLIO in the background, waits for the lidar, runs the runtime in the foreground, and stops the SLAM
# container again when the runtime exits (Ctrl-C). Extra arguments go to `serve`. Keep the robot STILL for the first ~5 s.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
docker image inspect g1_slam:latest >/dev/null 2>&1 || { echo "build the image first: deploy/slam/build_image.sh" >&2; exit 1; }
SLAM="${SONIC_SLAM:-1}"
if [ "$SLAM" = 1 ] && ! docker ps --format '{{.Names}}' | grep -qx g1_slam; then
    docker run -d --rm --name g1_slam --network host --ipc host -v "$REPO/deploy/slam/config:/g1_config:ro" \
        g1_slam:latest ros2 launch /g1_config/g1_slam.launch.py >/dev/null
    STARTED=1
fi
cleanup() { [ "${STARTED:-0}" = 1 ] && docker stop g1_slam >/dev/null 2>&1 || true; }
trap cleanup EXIT
if [ "$SLAM" = 1 ]; then
echo "waiting for the lidar (robot still)..."
for i in $(seq 1 60); do
    docker exec g1_slam bash -lc 'source /opt/ros/humble/setup.bash; source /opt/g1_ws/install/setup.bash; timeout 8 ros2 topic hz /livox/lidar 2>&1 | grep -q "average rate"' && { OK=1; break; }
    printf '.'; sleep 1
done
echo
[ "${OK:-0}" = 1 ] || { docker logs g1_slam 2>&1 | grep livox_ros_driver2 | tail -5; echo "no lidar data after ~2 min (a just-powered Livox needs up to ~1 min to spin up): check the lidar power/cable (192.168.123.120). Not starting the runtime (guard would stop the robot anyway)." >&2; exit 1; }
echo "lidar OK."
else echo "SLAM OFF (sonic.yaml ui.slam: false): no lidar, no DLIO, no obstacle guard."; fi
SERVE=(--limits "${SONIC_LIMITS:-g1_limits_today.yaml}" --bind "${SONIC_BIND:-tailscale}")
[ "${SONIC_BIND:-}" = local ] && SERVE+=(--lan-plain-http-ack)     # sonic --uilocal (it asked for the robot's password)
if [ "${G1_FETCH:-0}" = 1 ]; then   # tasks ("bring me the cup"): the task system with the detector, instead of map-and-drive
    [ "${SONIC_GUARD_KIND:-lidar}" = footprint ] || { echo "G1_FETCH needs the depth guard (the camera): not starting."; exit 1; }
    SERVE+=(--autonomy config/autonomy_fetch.yaml)
else
    [ "${SONIC_SENSORS-config/autonomy_lidar.yaml}" != "" ] && SERVE+=(--sensors "${SONIC_SENSORS-config/autonomy_lidar.yaml}")
fi
if [ "${SONIC_GUARD:-1}" = 1 ]; then echo "Obstacle guard: ON"; else echo "!!! OBSTACLE GUARD OFF: nothing stops the robot at an obstacle except YOU !!!"; fi
echo "Starting the runtime."
CAM=()
MODELS=()
[ "${G1_FETCH:-0}" = 1 ] && MODELS=(-v "$HOME/g1_models:/models:ro")
if [ "${SONIC_GUARD_KIND:-lidar}" = footprint ]; then   # the footprint guard reads the depth camera (USB): give the container ONLY the USB / video devices
    CAM=(-v /dev/bus/usb:/dev/bus/usb -v /run/udev:/run/udev:ro --device-cgroup-rule='c 189:* rmw' --device-cgroup-rule='c 81:* rmw')
    for d in /dev/video* /dev/media*; do [ -e "$d" ] && CAM+=(--device "$d"); done    # librealsense opens the V4L2 nodes (2026-12-11: without them "No device connected")
    echo "Footprint guard: the depth camera must be FREE (this script does not stop other programs)."
fi
docker run --rm $([ -t 0 ] && echo -it || echo -i) "${CAM[@]}" "${MODELS[@]}" -e G1_FETCH=${G1_FETCH:-} -e G1_NO_HANDS=${G1_NO_HANDS:-} -e G1_NO_MAP=${G1_NO_MAP:-0} -e G1_GOAL_SPEED=${G1_GOAL_SPEED:-} -e G1_STEER_DELAY=${G1_STEER_DELAY:-} -e G1_MESSAGE_HOLD=${G1_MESSAGE_HOLD:-} -e G1_TURN_LEAD_S=${G1_TURN_LEAD_S:-} -e G1_WALK_START=${G1_WALK_START:-} -e G1_WALK_FLOOR=${G1_WALK_FLOOR:-} -e G1_LEVEL=${G1_LEVEL:-1} -e G1_MAP_KEEP_S=${G1_MAP_KEEP_S:-} -e G1_HEADING_FOLLOW=${G1_HEADING_FOLLOW:-0} -e G1_MESSAGE_CLOCK=${G1_MESSAGE_CLOCK:-} -e G1_MAP_PROCESS=${G1_MAP_PROCESS:-1} -e G1_PLAN_GUARD=${G1_PLAN_GUARD:-} -e G1_PLAN_CLOSEST=${G1_PLAN_CLOSEST:-} -e G1_PLAN_NEAR_UNSEEN=${G1_PLAN_NEAR_UNSEEN:-} -e G1_PLAN_DOOR=${G1_PLAN_DOOR:-} -e G1_WALK2_SLOW=${G1_WALK2_SLOW:-} -e G1_STEADY=${G1_STEADY:-} -e G1_APPROACH=${G1_APPROACH:-} -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --name g1_runtime --network host --ipc host --pid host -v /home/unitree/g1_runs:/root/g1_runs -v /home/unitree/unitree_sdk2_python:/home/unitree/unitree_sdk2_python:ro -v /home/unitree/cyclonedds/install:/home/unitree/cyclonedds/install:ro \
    -e LD_LIBRARY_PATH=/home/unitree/cyclonedds/install/lib -e CYCLONEDDS_HOME=/home/unitree/cyclonedds/install -v "$REPO:/work" -w /work -e PYTHONPATH=/work \
    g1_slam:latest bash -lc '.venv/bin/python -m humanoid_arc_bme.onboard.runtime serve --io unitree --iface enP8p1s0 --camera none --groot \
    "$@"' bash "${SERVE[@]}" "$@"
