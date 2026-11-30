#!/bin/bash
# usage: pick_plan_run.sh NAME "pick_plan_sim args"      ONE trial of scripts/isaac/pick_plan_sim.py under guarded_run --kit (one Kit job at a time).
#   e.g.  pick_plan_run.sh pp_s2_cup_0 "--mode pickplace --case cup_table --controller standin --seed 0"
# Same environment as /var/lib/sim-cache/work/pick_run.sh; the tree is the PICK COPY (humanoid_arc_pick), the guard tool the original's (read-only use).
# NOT RUN YET: a human coordinator runs it. Result JSON: $ARC_DATA_DIR/pipeline_test/gates/NAME.json (one per trial), log: $W/logs/NAME.guard.txt
W=/var/lib/sim-cache/work
cd $W/humanoid_arc_pick/humanoid_arc_bme || exit 1
source $W/kit_env.sh
DEPLOY=$W/GR00T-WholeBodyControl/gear_sonic_deploy; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0 HUMANOID_ARC_ARM_OVERRIDE=${ARM_OVERRIDE:-0}
while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge 8 ]; do sleep 20; done
python3 $W/humanoid_arc/tools/guard/guarded_run.py run --name $1 --cores 4 --mem 16 --timeout 600 --wait 900 --kit -- $ARC_ISAAC_PY scripts/isaac/pick_plan_sim.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 --deploy-dir $DEPLOY --deploy-ld $LDP $2 --out $ARC_DATA_DIR/pipeline_test/gates/$1.json $KIT_EXTRA > $W/logs/$1.guard.txt 2>&1
grep -q 'event pause' $W/logs/$1.guard.txt && echo "PAUSED $1" || echo "DONE $1"
