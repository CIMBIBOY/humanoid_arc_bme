#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Fast Isaac exploration: several get-up trajectories in ONE Kit process (handover_sim.py unchanged; the plug-in plays
# entry k of SCRIPTED_TRAJ_LIST in trial k). No deploy warm-up, no gate (the patched deploy starts only after a get-up
# that finished), no retries, short get-up timeout. Usage:
#   ./run_isaac_batch.sh NAME "traj/a.npz traj/b.npz ..." [GETUP_TIMEOUT_S]
H=$ARC_REPO/standup/handover; S=$ARC_REPO/standup/scripted
NAME=$1; LIST=""; N=0
for f in $2; do LIST="$LIST${LIST:+,}$S/$f"; N=$((N+1)); done
GT=${3:-40}
cd $ARC_REPO
source "${ARC_KIT_ENV:?set ARC_KIT_ENV to the kit_env.sh of the Isaac install}"; W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}; DEPLOY=${DEPLOY:-$W/standup_overnight/deploy_copy/gear_sonic_deploy}; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
mkdir -p $S/isaac
python3 ../tools/guard/guarded_run.py run --name sc_$NAME --cores 3 --mem 15 --timeout ${TMO:-3000} --wait ${WAIT:-900} --kit -- \
  env SCRIPTED_TRAJ_LIST=$LIST SCRIPTED_NO_RETRY=${NO_RETRY-1} SCRIPTED_LOG=$S/isaac/$NAME.npz OMP_NUM_THREADS=3 \
  $ARC_ISAAC_PY $S/${HARNESS:-isaac_fast.py} --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 \
  --deploy-dir $DEPLOY --deploy-ld $LDP --n $N --pose back --getup $S/handover_plugin.py:make --getup-timeout $GT --stand 10 \
  --effort-limits --no-gate --no-warmup --out $S/isaac/$NAME.json > $S/isaac/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
