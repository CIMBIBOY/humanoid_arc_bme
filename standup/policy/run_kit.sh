#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Run one Isaac (Kit) job of the get-up work through the machine guard.
#   CORES=3 MEM=20 TIMEOUT=600 ./run_kit.sh NAME script.py [args...]
# Log: logs/NAME.guard.txt (guard + job output).
set -u
P=$ARC_REPO/standup/policy
W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}
cd $P
source $W/kit_env.sh
NAME=$1; shift
SCRIPT=$1; shift
python3 $W/humanoid_arc/tools/guard/guarded_run.py run --name su_$NAME --cores ${CORES:-3} --mem ${MEM:-15} \
  --timeout ${TIMEOUT:-600} --wait ${WAIT:-600} --kit -- $ARC_ISAAC_PY $P/$SCRIPT "$@" --kit_args "$KIT_EXTRA" \
  > $P/logs/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
