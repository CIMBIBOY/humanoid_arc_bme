#!/usr/bin/env bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
# Run a python script under Isaac Sim 5.1 (IsaacLab-sim51) with this tree's humanoid_arc_bme package, the numpy<2 overlay of humanoid_arc,
# and the SONIC deploy environment (sonic_env/env.sh, built for this machine). Usage: py.sh script.py [args]
set -euo pipefail
TREE=${TREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}     # the worktree this script lives in
ARC=${ARC_MAIN:?set ARC_MAIN to the main humanoid_arc checkout (assets, .deps)}
SONIC_ENV=${SONIC_ENV:-${ARC_DATA_DIR:?set ARC_DATA_DIR}/sonic_env}
[[ -f $SONIC_ENV/env.sh ]] && source $SONIC_ENV/env.sh
export HUMANOID_ARC_ASSETS=${HUMANOID_ARC_ASSETS:-$ARC/assets}
export PYTHONPATH="$ARC/.deps:$TREE${HUMANOID_ARC_DDS_PATHS:+:$HUMANOID_ARC_DDS_PATHS}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} MKL_NUM_THREADS=${MKL_NUM_THREADS:-3} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-3}
export PYTHONUNBUFFERED=1
[[ -n ${ARC_DDS_LD:-} ]] && export LD_LIBRARY_PATH="$ARC_DDS_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HUMANOID_ARC_KIT_THREADS=${HUMANOID_ARC_KIT_THREADS:-4}
cd "$TREE"
exec ${ISAACLAB_DIR:?set ISAACLAB_DIR}/isaaclab.sh -p "$@"
