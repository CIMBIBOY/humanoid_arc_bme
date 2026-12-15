#!/usr/bin/env bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
# One command: stream the Isaac Sim replay of the MuJoCo get-up / fall clips over WebRTC (headless, Isaac Sim full streaming experience).
#
#   night/viz/run_stream.sh                     # foreground; Ctrl-C stops it
#   nohup setsid night/viz/run_stream.sh > night/viz/stream.log 2>&1 &     # background (the pid is in night/viz/stream.pid)
#
# Isaac Sim WebRTC Streaming Client: Server = PUBLIC_IP, signal port = SIGNAL_PORT, stream (media) port = MEDIA_PORT, 1920x1080.
# Parameters (environment, all optional):
#   PUBLIC_IP    address the client connects to (default: this host's Tailscale IPv4, else 127.0.0.1)
#   SIGNAL_PORT  TCP signalling port   /app/livestream/port                                   (default 35747)
#   MEDIA_PORT   UDP media port        /app/livestream/fixedHostPort + publicEndpointPort     (default 35747: TCP and UDP can share a number)
#   CLIPS        directory with the *.npz clips from record.py (default: <this dir>/clips)
#   WIDTH/HEIGHT viewport resolution (1920x1080);  ORDER  comma separated clip names (lane order);  REPEAT  1/0 (see isaac_replay.py --help)
#   ARC_REPO     repo with tools/launch.sh (default <repo root>); else ISAACLAB_DIR/isaaclab.sh is used directly
#   ISAACLAB_DIR IsaacLab 2.x checkout with an Isaac Sim 5.1 install (default $ARC_REPO/../IsaacLab-sim51)
# Further arguments are passed to isaac_replay.py (e.g. --lane 3 --pause 2 --speed 0.5).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SIGNAL_PORT="${SIGNAL_PORT:-35747}"
export MEDIA_PORT="${MEDIA_PORT:-35747}"
export WIDTH="${WIDTH:-1920}" HEIGHT="${HEIGHT:-1080}"
export CLIPS="${CLIPS:-$HERE/clips}"
export PUBLIC_IP="${PUBLIC_IP:-$(tailscale ip -4 2>/dev/null | head -1)}"; export PUBLIC_IP="${PUBLIC_IP:-127.0.0.1}"
export ISAACLAB_DIR="${ISAACLAB_DIR:-$ARC_REPO/../IsaacLab-sim51}"
export VIZ_TMP="${VIZ_TMP:-$HERE/.tmp}"; mkdir -p "$VIZ_TMP"
ls "$CLIPS"/*.npz > /dev/null 2>&1 || { echo "[run_stream] no clips in $CLIPS (run record.py first)" >&2; exit 1; }
echo "[run_stream] client: server $PUBLIC_IP  signal port $SIGNAL_PORT  stream port $MEDIA_PORT  ${WIDTH}x${HEIGHT};  clips $CLIPS"
echo $$ > "$HERE/stream.pid"                      # exec below keeps this pid for the Isaac Sim process
if [[ -x "$ARC_REPO/tools/launch.sh" ]]; then
  exec "$ARC_REPO/tools/launch.sh" "$HERE/isaac_replay.py" --stream "$SIGNAL_PORT" "$@"
else
  ASSET_ROOT="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
  exec "$ISAACLAB_DIR/isaaclab.sh" -p "$HERE/isaac_replay.py" --headless --enable_cameras --livestream 1 \
    --experience "$ISAACLAB_DIR/_isaac_sim/apps/isaacsim.exp.full.streaming.kit" \
    "--kit_args=--/app/livestream/port=$SIGNAL_PORT --/persistent/isaac/asset_root/default=$ASSET_ROOT" "$@"
fi
