#!/bin/bash
# Build the g1_slam image (ROS 2 Humble + Livox driver + DLIO) on top of unitree_vision:latest.
# Adds a new image only. Long and CPU-heavy: run it when no robot test is in progress. Log: ~/g1_slam_build.log
set -euo pipefail
cd "$(dirname "$0")"
docker image inspect unitree_vision:latest >/dev/null 2>&1 || { echo "base image unitree_vision:latest not found" >&2; exit 1; }
echo "Building g1_slam:latest (log: ~/g1_slam_build.log) ..."
docker build --network host -t g1_slam:latest . 2>&1 | tee "$HOME/g1_slam_build.log"
echo "built. The commits that were compiled:"
docker run --rm --entrypoint cat g1_slam:latest /opt/g1_ws/BUILD_INFO
