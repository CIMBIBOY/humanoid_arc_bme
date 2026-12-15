#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Isaac test with the ROBOT-SIDE RUNNER (runner/getup_scripted.py) driving lowcmd; handover_runner.py; else as run_isaac_rand.sh
# warm-up, gate, patched SONIC deploy, 10 s stand. Usage: ./run_isaac_rand.sh NAME TRAJ N [ABORT_LIST] [SEED]
S=$ARC_REPO/standup/scripted
NAME=$1; TRAJ=$2; N=$3; AB=${4:-}; SEED=${5:-1}
cd $ARC_REPO
source "${ARC_KIT_ENV:?set ARC_KIT_ENV to the kit_env.sh of the Isaac install}"; W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}; DEPLOY=$W/standup_overnight/deploy_copy/gear_sonic_deploy; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
python3 ../tools/guard/guarded_run.py run --name sc_$NAME --cores 3 --mem 15 --timeout ${TMO:-3000} --wait ${WAIT:-600} --kit -- \
  env RUNNER_NAME=$NAME SCRIPTED_TRAJ=$TRAJ SCRIPTED_FORCE_ABORT_LIST="$AB" RAND_SEED=$SEED RAND_LOWFRIC_FIRST=1 RAND_PAIRS=${PAIRS:-} SCRIPTED_LOG=$S/isaac/$NAME.npz OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
  $ARC_ISAAC_PY $S/handover_runner.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 \
  --deploy-dir $DEPLOY --deploy-ld $LDP --n $N --pose back --getup $S/handover_plugin.py:make --getup-timeout 40 --stand 10 \
  --effort-limits --out $S/isaac/$NAME.json > $S/isaac/$NAME.guard.txt 2>&1
echo "exit $? ($NAME)"
