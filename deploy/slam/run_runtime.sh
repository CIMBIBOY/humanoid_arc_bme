#!/bin/bash
# Open a shell in a g1_slam container that has ROS 2 (rclpy) AND the repo's Python 3.10 venv, to run the onboard runtime:
#   ./run_runtime.sh                      interactive shell
#   inside:  cd /work && .venv/bin/python -m humanoid_arc_bme.onboard.runtime observe --io unitree --iface enP8p1s0 --seconds 10
#
# Host network (DDS to the robot + ZMQ to the deploy + the web UI on the host's ports). The RealSense needs the USB bus and
# the video devices; they are passed through with cgroup rules instead of --privileged.
# Do NOT run while another process holds the camera (e.g. unitree_vision, teleimager, the SONIC camera server).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
docker image inspect g1_slam:latest >/dev/null 2>&1 || { echo "build the image first: ./build_image.sh" >&2; exit 1; }
exec docker run --rm -it --name g1_runtime --network host --ipc host \
    --device-cgroup-rule='c 189:* rmw' --device-cgroup-rule='c 81:* rmw' \
    --pid host -v /dev/bus/usb:/dev/bus/usb -v /dev:/dev \
    -v "$REPO:/work" -w /work \
    -e PYTHONPATH=/work \
    g1_slam:latest bash
