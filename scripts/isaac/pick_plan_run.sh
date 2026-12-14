#!/bin/bash
# usage: pick_plan_run.sh NAME "pick_plan_sim args"      ONE trial of scripts/isaac/pick_plan_sim.py under the guard (one Kit job at a time).
#   e.g.  pick_plan_run.sh pp_s2_cup_0 "--mode pickplace --case cup_table --controller standin --seed 0"
# env (required): ARC_ISAAC_PY (Isaac's python.sh), ARC_DATA_DIR (scenes and results), DEPLOY and LDP (the sim SONIC deploy and its
#   library path), ARC_GUARD (guarded_run.py of the guard tool). Optional: KIT_ENV (a file sourced first), HUMANOID_ARC_DDS_LIB,
#   ARM_OVERRIDE (default 0), KIT_EXTRA.
# NOT RUN YET: a human coordinator runs it. Result JSON: $ARC_DATA_DIR/pipeline_test/gates/NAME.json, log: $ARC_DATA_DIR/pipeline_test/logs/NAME.guard.txt
set -u
: "${ARC_ISAAC_PY:?set ARC_ISAAC_PY to Isaac's python.sh}" "${ARC_DATA_DIR:?set ARC_DATA_DIR}" "${DEPLOY:?set DEPLOY to the sim deploy dir}"
: "${LDP:?set LDP to the deploy's LD_LIBRARY_PATH}" "${ARC_GUARD:?set ARC_GUARD to guarded_run.py}"
cd "$(dirname "$0")/../.." || exit 1
[ -n "${KIT_ENV:-}" ] && source "$KIT_ENV"
export HUMANOID_ARC_ARM_OVERRIDE=${ARM_OVERRIDE:-0}
LOG=$ARC_DATA_DIR/pipeline_test/logs; mkdir -p "$LOG" "$ARC_DATA_DIR/pipeline_test/gates"
while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge 8 ]; do sleep 20; done
python3 "$ARC_GUARD" run --name "$1" --cores 4 --mem 16 --timeout 600 --wait 900 --kit -- "$ARC_ISAAC_PY" scripts/isaac/pick_plan_sim.py \
  --scene "$ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208" --deploy-dir "$DEPLOY" --deploy-ld "$LDP" $2 \
  --out "$ARC_DATA_DIR/pipeline_test/gates/$1.json" ${KIT_EXTRA:-} > "$LOG/$1.guard.txt" 2>&1
grep -q 'event pause' "$LOG/$1.guard.txt" && echo "PAUSED $1" || echo "DONE $1"
