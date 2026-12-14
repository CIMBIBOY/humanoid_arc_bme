#!/usr/bin/env bash
# Run a python script under Isaac Sim 5.1 (an IsaacLab checkout) with this repo's humanoid_arc_bme package, the numpy<2 overlay
# and the SONIC deploy environment. Usage: py.sh script.py [args]
#   ISAACLAB_DIR          REQUIRED: IsaacLab checkout set up with Isaac Sim 5.1 (its isaaclab.sh runs the script)
#   ARC_DEPS              numpy<2 overlay (default <repo>/.deps, made by setup.sh)
#   HUMANOID_ARC_ASSETS   asset root (default <repo>/assets, filled by setup.sh)
#   SONIC_ENV             optional folder whose env.sh sets up the deploy's libraries (sourced if present)
#   (children: ISAAC_PYSH = $ISAACLAB_DIR/_isaac_sim/python.sh, always derived here: it sets Isaac's module paths; a bare python does not)
#   HUMANOID_ARC_DDS_PATHS, ARC_DDS_LD   extra python paths / library path for cyclonedds + unitree_sdk2py
set -euo pipefail
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}     # the repo this script lives in
: "${ISAACLAB_DIR:?set ISAACLAB_DIR to the IsaacLab checkout that runs Isaac Sim 5.1}"
[[ -x $ISAACLAB_DIR/isaaclab.sh ]] || { echo "py.sh: $ISAACLAB_DIR/isaaclab.sh not found" >&2; exit 1; }
DEPS=${ARC_DEPS:-$TREE/.deps}
[[ -d $DEPS/numpy ]] || { echo "py.sh: numpy<2 overlay missing at $DEPS (run ./setup.sh or set ARC_DEPS)" >&2; exit 1; }
[[ -n ${SONIC_ENV:-} && -f $SONIC_ENV/env.sh ]] && source "$SONIC_ENV/env.sh"
export ARC_DEPS=$DEPS
export ISAAC_PYSH=$ISAACLAB_DIR/_isaac_sim/python.sh
export HUMANOID_ARC_ASSETS=${HUMANOID_ARC_ASSETS:-$TREE/assets}
export PYTHONPATH="$DEPS:$TREE${HUMANOID_ARC_DDS_PATHS:+:$HUMANOID_ARC_DDS_PATHS}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} MKL_NUM_THREADS=${MKL_NUM_THREADS:-3} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-3}
export PYTHONUNBUFFERED=1
[[ -n ${ARC_DDS_LD:-} ]] && export LD_LIBRARY_PATH="$ARC_DDS_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HUMANOID_ARC_KIT_THREADS=${HUMANOID_ARC_KIT_THREADS:-4}
cd "$TREE"
exec "$ISAACLAB_DIR/isaaclab.sh" -p "$@"
