#!/usr/bin/env bash
# One-time setup. Writes only inside this repo; the Isaac Sim / IsaacLab
# install is never modified. NVIDIA assets are fetched, not committed.
#
#   ./setup.sh [path/to/IsaacLab]      (default: $ISAACLAB_DIR or ../IsaacLab)
#
# 0. assets/web/ three.js for the simulation UI's 3D view, pinned and checksum-verified.
#              Fetched first: it does not need IsaacLab.
# 1. .deps/    numpy<2 overlay + onnxruntime. IsaacLab's pinned pinocchio (Pink IK) is built
#              against numpy 1.x and segfaults under numpy 2.x; onnxruntime 1.19.2 (the newest
#              for numpy 1.x) runs the sim's YOLO-seg detector. scripts/launch.sh and
#              standup/sim/py.sh put this overlay first on PYTHONPATH.
# 2. assets/   local copies of the NVIDIA assets (Isaac Sim 5.1 content): the G1 29-DoF
#              tri-hand USD, the AGILE lower-body policy (Isaac stand-in legs and the
#              IsaacLab envs), and IsaacLab's pretrained G1 flat-walking checkpoint
#              converted to the rsl-rl-lib >= 5 format.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_DIR="${1:-${ISAACLAB_DIR:-$REPO_ROOT/../IsaacLab}}"
BUCKET="https://omniverse-content-production.s3-us-west-2.amazonaws.com"
CDN="$BUCKET/Assets/Isaac/5.1/Isaac"
ASSETS="$REPO_ROOT/assets"

THREE_VERSION="0.170.0"
THREE_DIR="$ASSETS/web/three-$THREE_VERSION"
fetch_pinned() {  # fetch_pinned <sha256> <path inside the three.js package>
  local out="$THREE_DIR/$2"
  echo "$1  $out" | sha256sum -c --status 2>/dev/null && return 0
  mkdir -p "$(dirname "$out")"
  curl -sfL -o "$out.part" "https://cdn.jsdelivr.net/npm/three@$THREE_VERSION/$2" \
    || { rm -f "$out.part"; echo "[ERROR] failed to fetch three.js $2" >&2; return 1; }
  echo "$1  $out.part" | sha256sum -c --status \
    || { rm -f "$out.part"; echo "[ERROR] checksum mismatch for three.js $2" >&2; return 1; }
  mv "$out.part" "$out"
}

echo "[INFO] three.js $THREE_VERSION -> assets/web/"
fetch_pinned ce1fa418de16a19495a9f72495580e3015d7745c296d3ce0485897f902ddedfb build/three.module.js
fetch_pinned 80efaadea4f8a636a65fb0bd08bfef62f3d93a0bb94e2e7500f23176c5c07f4e examples/jsm/controls/OrbitControls.js
fetch_pinned 4c40a1ef62450b857c3b2aaf294936304cd552d965fbcd9d32d4c5bcf4ba4454 LICENSE

if [[ ! -f "$ISAACLAB_DIR/isaaclab.sh" ]]; then
  echo "[ERROR] isaaclab.sh not found under $ISAACLAB_DIR (pass the IsaacLab path as an argument)" >&2
  exit 1
fi

echo "[INFO] numpy<2 overlay -> .deps/"
"$ISAACLAB_DIR/isaaclab.sh" -p -m pip install -q --target "$REPO_ROOT/.deps" --no-deps --upgrade "numpy==1.26.4"
echo "[INFO] onnxruntime (CPU) in the overlay: the YOLO-seg detector of the Isaac sessions (sim_ui.py --yolo / e2e.sh YOLO=)"
"$ISAACLAB_DIR/isaaclab.sh" -p -m pip install -q --target "$REPO_ROOT/.deps" --no-deps --upgrade \
  "onnxruntime==1.19.2" "coloredlogs==15.0.1" "humanfriendly==10.0" "flatbuffers==24.3.25"   # the newest onnxruntime built for numpy 1.x

fetch() {  # fetch <cdn-relative-path> <local-path>
  [[ -s "$2" ]] && return 0
  mkdir -p "$(dirname "$2")"
  curl -sf -o "$2" "$CDN/$1" || { echo "[ERROR] failed to fetch $1" >&2; return 1; }
}

echo "[INFO] G1 29-DoF tri-hand robot -> assets/G1_29dof/ (~150MB)"
curl -sf "$BUCKET/?prefix=Assets/Isaac/5.1/Isaac/Robots/Unitree/G1/" \
  | grep -o '<Key>[^<]*</Key>' | sed 's#<Key>Assets/Isaac/5.1/Isaac/Robots/Unitree/G1/##; s#</Key>##' \
  | grep -vE '\.thumbs|\.png$|\.jpg$|/$' \
  | while read -r rel; do fetch "Robots/Unitree/G1/$rel" "$ASSETS/G1_29dof/$rel"; done

echo "[INFO] AGILE lower-body locomotion policy"
fetch "IsaacLab/Policies/Agile/agile_locomotion.pt" "$ASSETS/policies/agile/agile_locomotion.pt"

echo "[INFO] G1 flat velocity policy (IsaacLab pretrained, converted to rsl-rl-lib 5 format)"
VEL="$ASSETS/policies/g1_velocity_flat/checkpoint.pt"
if [[ ! -s "$VEL" ]]; then
  RAW="$(mktemp --suffix=.pt)"
  rm -f "$RAW"
  fetch "IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt" "$RAW"
  "$ISAACLAB_DIR/isaaclab.sh" -p "$REPO_ROOT/scripts/locomotion/convert_rsl_rl_checkpoint.py" "$RAW" "$VEL" | tail -1
  rm -f "$RAW"
fi

echo "[INFO] verifying numpy, onnxruntime and pinocchio/pink through the overlay"
PYTHONPATH="$REPO_ROOT/.deps" "$ISAACLAB_DIR/isaaclab.sh" -p -c \
  "import numpy, onnxruntime, pinocchio, pink; assert numpy.__version__.startswith('1.'), numpy.__version__; print('[OK] numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__, '| pinocchio', pinocchio.__version__)"

echo "[OK] ready:  ISAACLAB_DIR=$ISAACLAB_DIR scripts/launch.sh scripts/isaac/g1_loco_gate.py --out /tmp/loco.json   (Isaac stand-in check)"
echo "[OK]        ISAACLAB_DIR=$ISAACLAB_DIR scripts/launch.sh scripts/run_table_tour.py --headless --laps 1   (IsaacLab pick-place table tour)"
