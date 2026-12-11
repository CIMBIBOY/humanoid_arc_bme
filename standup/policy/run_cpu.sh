#!/bin/bash
# CPU-only (MuJoCo) job through the machine guard.   CORES=2 MEM=4 TIMEOUT=1800 ./run_cpu.sh NAME script.py [args...]
set -u
P=/var/lib/sim-cache/work/standup_overnight/policy
W=/var/lib/sim-cache/work
cd $P
source $W/kit_env.sh
NAME=$1; shift
SCRIPT=$1; shift
OMP_NUM_THREADS=1 MUJOCO_GL=egl python3 $W/humanoid_arc/tools/guard/guarded_run.py run --name su_$NAME --cores ${CORES:-2} --mem ${MEM:-4} \
  --timeout ${TIMEOUT:-1800} --wait ${WAIT:-600} -- /home/connor/isaacsim/python.sh $SCRIPT "$@" > $P/logs/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
