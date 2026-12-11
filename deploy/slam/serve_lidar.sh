#!/bin/bash
# The web runtime WITH the lidar obstacle guard, inside the g1_slam container (rclpy is only there). Needs ./run_slam.sh running in
# another terminal first (Livox driver + DLIO), and the deploy running (Init Done) as before. With the guard on and no fresh lidar scan the
# robot gets NO motion (fail closed), so "no lidar" shows up as a robot that will not move, not as one that drives blind.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
docker ps --format '{{.Names}}' | grep -qx g1_slam || { echo "start ./run_slam.sh first (Livox + DLIO)" >&2; exit 1; }
exec docker run --rm -it --name g1_runtime --network host --ipc host --pid host -v /home/unitree/g1_runs:/root/g1_runs -v /home/unitree/unitree_sdk2_python:/home/unitree/unitree_sdk2_python:ro -v /home/unitree/cyclonedds/install:/home/unitree/cyclonedds/install:ro \
    -e LD_LIBRARY_PATH=/home/unitree/cyclonedds/install/lib -e CYCLONEDDS_HOME=/home/unitree/cyclonedds/install -v "$REPO:/work" -w /work -e PYTHONPATH=/work \
    g1_slam:latest bash -lc '.venv/bin/python -m humanoid_arc_bme.onboard.runtime serve --io unitree --iface enP8p1s0 --camera none --groot \
    --sensors config/autonomy_lidar.yaml --limits g1_limits_operator.yaml --bind tailscale "$@"' bash "$@"
