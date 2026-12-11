#!/bin/bash
# Start the Livox driver + DLIO in the g1_slam container (host network, no devices, not privileged).
# The lidar is on the robot LAN (192.168.123.120); the driver needs this Jetson at 192.168.123.164 (config/MID360_config.json).
# Keep the robot STILL for ~3 s after start (DLIO calibrates IMU bias and gravity). Stop with Ctrl-C.
#   ./run_slam.sh            launch
#   ./run_slam.sh check      (second terminal) list topics and message rates
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
NAME=g1_slam

if [ "${1:-}" = "check" ]; then
    exec docker exec -it "$NAME" bash -lc 'source /opt/ros/humble/setup.bash; source /opt/g1_ws/install/setup.bash;
        ros2 topic list; for t in /livox/lidar /livox/imu /dlio/odom_node/odom; do echo "== $t"; timeout 6 ros2 topic hz $t 2>&1 | tail -2; done'
fi

docker image inspect g1_slam:latest >/dev/null 2>&1 || { echo "build the image first: ./build_image.sh" >&2; exit 1; }
docker ps --format '{{.Names}}' | grep -qx "$NAME" && { echo "container $NAME is already running" >&2; exit 1; }
exec docker run --rm -it --name "$NAME" --network host --ipc host \
    -v "$DIR/config:/g1_config:ro" \
    g1_slam:latest ros2 launch /g1_config/g1_slam.launch.py
