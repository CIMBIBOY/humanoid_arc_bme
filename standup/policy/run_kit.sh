#!/bin/bash
# Run one Isaac (Kit) job of the get-up work through the machine guard.
#   CORES=3 MEM=20 TIMEOUT=600 ./run_kit.sh NAME script.py [args...]
# Log: logs/NAME.guard.txt (guard + job output).
set -u
P=/var/lib/sim-cache/work/standup_overnight/policy
W=/var/lib/sim-cache/work
cd $P
source $W/kit_env.sh
NAME=$1; shift
SCRIPT=$1; shift
python3 $W/humanoid_arc/tools/guard/guarded_run.py run --name su_$NAME --cores ${CORES:-3} --mem ${MEM:-15} \
  --timeout ${TIMEOUT:-600} --wait ${WAIT:-600} --kit -- $ARC_ISAAC_PY $P/$SCRIPT "$@" --kit_args "$KIT_EXTRA" \
  > $P/logs/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
