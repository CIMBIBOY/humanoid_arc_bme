#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# usage: run.sh NAME SCRIPT.py "script args"   (SCRIPT relative to this folder; DEPLOY env overrides the deploy tree)
H=$ARC_REPO/standup/handover
cd $ARC_REPO
source "${ARC_KIT_ENV:?set ARC_KIT_ENV to the kit_env.sh of the Isaac install}"; W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}; DEPLOY=${DEPLOY:-$W/GR00T-WholeBodyControl/gear_sonic_deploy}; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
mkdir -p $H/results $H/logs
python3 ../tools/guard/guarded_run.py run --name $1 --cores ${CORES:-8} --mem ${MEM:-28} --timeout ${TMO:-3000} --wait ${WAIT:-900} --kit -- $ARC_ISAAC_PY $H/$2 --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 --deploy-dir $DEPLOY --deploy-ld $LDP $3 --out $H/results/$1.json > $H/logs/$1.guard.txt 2>&1
grep -q 'event pause' $H/logs/$1.guard.txt && echo "PAUSED $1" || echo "DONE $1"
