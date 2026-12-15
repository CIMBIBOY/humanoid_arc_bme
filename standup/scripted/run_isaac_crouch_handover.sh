#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Hand-over test of the player's LAST part (crouch hold -> rise -> balancer -> SONIC gate -> patched SONIC deploy, 10 s)
# in the UNCHANGED handover/handover_sim.py (real time, warm-up, gate). SIMULATOR-ONLY start: the plug-in teleports the
# robot into the plan's crouch (row ROW, pelvis pitch PITCH) instead of a get-up from lying. Usage:
#   ./run_isaac_crouch_handover.sh NAME [traj/getup_v7.npz] [N] [ROW] [PITCH]
H=$ARC_REPO/standup/handover; S=$ARC_REPO/standup/scripted
NAME=$1; TRAJ=$S/${2:-traj/getup_v7.npz}; N=${3:-5}; ROW=${4:-774}; PITCH=${5:-0.44}
cd $ARC_REPO
source "${ARC_KIT_ENV:?set ARC_KIT_ENV to the kit_env.sh of the Isaac install}"; W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}; DEPLOY=${DEPLOY:-$W/standup_overnight/deploy_copy/gear_sonic_deploy}; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
python3 ../tools/guard/guarded_run.py run --name sc_$NAME --cores 3 --mem 15 --timeout ${TMO:-3000} --wait ${WAIT:-900} --kit -- \
  env SCRIPTED_NO_RETRY=1 SCRIPTED_TRAJ=$TRAJ SCRIPTED_TELEPORT_ROW=$ROW SCRIPTED_TELEPORT_PITCH=$PITCH SCRIPTED_LOG=$S/isaac/$NAME.npz OMP_NUM_THREADS=3 \
  $ARC_ISAAC_PY $H/handover_sim.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 \
  --deploy-dir $DEPLOY --deploy-ld $LDP --n $N --pose back --getup $S/handover_plugin.py:make --getup-timeout 30 --stand 10 \
  --effort-limits --out $S/isaac/$NAME.json > $S/isaac/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
