#!/bin/bash
# usage: run.sh NAME "getup_ref_sim.py args"   (guarded, one Kit; CORES<=4, MEM=15 by default)
cd /var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme
source ../../kit_env.sh; W=/var/lib/sim-cache/work; DEPLOY=$W/GR00T-WholeBodyControl/gear_sonic_deploy; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
S=$W/standup_overnight/sonic_ref
python3 ../tools/guard/guarded_run.py run --name $1 --cores ${CORES:-4} --mem ${MEM:-15} --timeout 3000 --wait 1800 --kit -- env OMP_NUM_THREADS=${THR:-2} MKL_NUM_THREADS=${THR:-2} OPENBLAS_NUM_THREADS=${THR:-2} HUMANOID_ARC_KIT_THREADS=${KTHR:-2} $ARC_ISAAC_PY $S/getup_ref_sim.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 --deploy-dir $DEPLOY --deploy-ld $LDP $2 --out $S/results/$1.json > $S/logs/$1.guard.txt 2>&1
grep -q 'event pause' $S/logs/$1.guard.txt && echo "PAUSED $1" || echo "DONE $1"
