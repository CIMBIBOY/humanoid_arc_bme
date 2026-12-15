#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# usage: run.sh NAME "getup_ref_sim.py args"   (guarded, one Kit; CORES<=4, MEM=15 by default)
cd $ARC_REPO
source "${ARC_KIT_ENV:?set ARC_KIT_ENV to the kit_env.sh of the Isaac install}"; W=${ARC_WORK:?set ARC_WORK to the directory holding TensorRT, cuda-12.9 and onnxruntime}; DEPLOY=$W/GR00T-WholeBodyControl/gear_sonic_deploy; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
S=$W/standup_overnight/sonic_ref
python3 ../tools/guard/guarded_run.py run --name $1 --cores ${CORES:-4} --mem ${MEM:-15} --timeout 3000 --wait 1800 --kit -- env OMP_NUM_THREADS=${THR:-2} MKL_NUM_THREADS=${THR:-2} OPENBLAS_NUM_THREADS=${THR:-2} HUMANOID_ARC_KIT_THREADS=${KTHR:-2} $ARC_ISAAC_PY $S/getup_ref_sim.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 --deploy-dir $DEPLOY --deploy-ld $LDP $2 --out $S/results/$1.json > $S/logs/$1.guard.txt 2>&1
grep -q 'event pause' $S/logs/$1.guard.txt && echo "PAUSED $1" || echo "DONE $1"
