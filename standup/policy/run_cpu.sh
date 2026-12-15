#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# CPU-only (MuJoCo) job through the machine guard.   CORES=2 MEM=4 TIMEOUT=1800 ./run_cpu.sh NAME script.py [args...]
set -u
P=$ARC_REPO/standup/policy
W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}
cd $P
source $W/kit_env.sh
NAME=$1; shift
SCRIPT=$1; shift
OMP_NUM_THREADS=1 MUJOCO_GL=egl python3 $W/humanoid_arc/tools/guard/guarded_run.py run --name su_$NAME --cores ${CORES:-2} --mem ${MEM:-4} \
  --timeout ${TIMEOUT:-1800} --wait ${WAIT:-600} -- ${ARC_ISAAC_PY:?set ARC_ISAAC_PY to Isaac Sim python.sh} $SCRIPT "$@" > $P/logs/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
