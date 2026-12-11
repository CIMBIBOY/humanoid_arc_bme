#!/bin/bash
# Run one CPU job of the scripted get-up through the machine guard (MuJoCo only, no Kit).
#   CORES=2 MEM=4 TIMEOUT=3600 ./run_guard.sh NAME script.py [args...]      log: logs/NAME.guard.txt
set -u
S=/var/lib/sim-cache/work/standup_overnight/scripted
W=/var/lib/sim-cache/work
cd $S; mkdir -p logs
source $W/kit_env.sh
NAME=$1; shift
python3 $W/humanoid_arc/tools/guard/guarded_run.py run --name sc_$NAME --cores ${CORES:-2} --mem ${MEM:-4} \
  --timeout ${TIMEOUT:-3600} --wait ${WAIT:-1800} -- env MUJOCO_GL=egl OMP_NUM_THREADS=1 GSIM_SELFCOL=${GSIM_SELFCOL:-0} OPT_LOWFRIC_FRAC=${OPT_LOWFRIC_FRAC:-0} OPT_VEL_W=${OPT_VEL_W:-5} OPT_VEL_REF=${OPT_VEL_REF:-0.8} /home/connor/isaacsim/python.sh $S/"$@" \
  > $S/logs/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
