#!/bin/bash
# Operator web client for keyboard driving through the GR00T controller (no sensors, no map). Starts DISARMED.
# Open the printed URL from your PC over Tailscale. Extra arguments are passed on (e.g. --port 8081).
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH=. exec .venv/bin/python -m humanoid_arc_bme.onboard.runtime serve \
    --io unitree --iface enP8p1s0 --camera none --groot \
    --limits g1_limits_operator.yaml --bind tailscale "$@"
