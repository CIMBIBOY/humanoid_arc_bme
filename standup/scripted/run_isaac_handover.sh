#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Isaac Sim cross-check of the scripted get-up + REAL SONIC deploy hand-over, through handover/handover_sim.py
# (agent 2's harness, unchanged) with handover_plugin.py. Needs a free guard Kit slot. Usage:
#   CORES=3 MEM=8 ./run_isaac_handover.sh NAME [traj/getup_v4.npz] [N]
H=$ARC_REPO/standup/handover; S=$ARC_REPO/standup/scripted
NAME=$1; TRAJ=${2:-$S/traj/getup_v4.npz}; N=${3:-2}
cd $ARC_REPO
source "${ARC_KIT_ENV:?set ARC_KIT_ENV to the kit_env.sh of the Isaac install}"; W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}; DEPLOY=${DEPLOY:-$W/GR00T-WholeBodyControl/gear_sonic_deploy}; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
mkdir -p $S/isaac
python3 ../tools/guard/guarded_run.py run --name sc_$NAME --cores ${CORES:-3} --mem ${MEM:-8} --timeout ${TMO:-3000} --wait ${WAIT:-600} --kit -- \
  env SCRIPTED_TRAJ=$TRAJ SCRIPTED_ISAAC_HAND_MU=${HAND_MU:-} SCRIPTED_LOG=$S/isaac/$NAME.npz OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 $ARC_ISAAC_PY $H/handover_sim.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 \
  --deploy-dir $DEPLOY --deploy-ld $LDP --n $N --pose back --getup $S/handover_plugin.py:make --getup-timeout 75 --stand 10 \
  --effort-limits --out $S/isaac/$NAME.json > $S/isaac/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
