#!/bin/bash
# usage: pick_plan_steps.sh STEP [REPEATS]       audit test-plan steps 1-3 (+5 stand-hold), sequential, each trial = one guarded Kit job.
#   STEP 1  fixed-base sweep, cup palm +4 cm and the small box: 5 pockets x REPEATS (default 3) cup trials (+ REPEATS small-box trials)
#   STEP 2  stand-in cup + small box: grasp, lift, place, strict: REPEATS (default 10) each
#   STEP 3  as 2 plus a 20 s standing carry: REPEATS (default 10) each
#   STEP 5  injected STOP while carrying (stand-hold check): REPEATS (default 5) each
# Controller: CONTROLLER=standin (default; the audit says stand-in first, SONIC after) | sonic. Results: gates/pp_s<STEP>_*.json, summary:
#   python3 scripts/isaac/pick_plan_summary.py "$ARC_DATA_DIR/pipeline_test/gates/pp_s<STEP>_*.json"
# NOT RUN YET. ~100 s per trial.
W=/var/lib/sim-cache/work; HERE=$W/humanoid_arc_pick/humanoid_arc_bme/scripts/isaac
STEP=${1:?step 1|2|3|5}; N=${2:-}; C=${CONTROLLER:-standin}; TAG=${TAG:-$(date +%m%d)}
run() { bash $HERE/pick_plan_run.sh "$1" "$2 --controller $C"; }
case $STEP in
  1) n=${N:-3}
     # pockets: the audit's 5 = default, +4 cm along the fingers, +2 cm, +4 cm with ky 0.6, +6 cm (palm +4 cm is the SIM finding: palm 4-4.7 cm short)
     i=0
     for P in "base:0.0:" "p2:0.02:" "p4:0.04:" "p4k6:0.04:--pocket-ky 0.6" "p6:0.06:"; do
       IFS=: read lab add extra <<< "$P"
       for k in $(seq 0 $((n-1))); do
         run pp_s1_${TAG}_cup_${lab}_$k "--mode sweep --case cup_table --fixed-base --seed $k --pocket-dx-add-m $add --pocket-label $lab $extra --hold-s 5"
       done
     done
     for k in $(seq 0 $((n-1))); do run pp_s1_${TAG}_smallbox_$k "--mode sweep --case smallbox_table --fixed-base --seed $k --hold-s 5"; done ;;
  2) n=${N:-10}
     for k in $(seq 0 $((n-1))); do run pp_s2_${TAG}_cup_$k "--mode pickplace --case cup_table --seed $k"; done
     for k in $(seq 0 $((n-1))); do run pp_s2_${TAG}_smallbox_$k "--mode pickplace --case smallbox_table --seed $k"; done ;;
  3) n=${N:-10}
     for k in $(seq 0 $((n-1))); do run pp_s3_${TAG}_cup_$k "--mode carry --case cup_table --seed $k --carry-s 20"; done
     for k in $(seq 0 $((n-1))); do run pp_s3_${TAG}_smallbox_$k "--mode carry --case smallbox_table --seed $k --carry-s 20"; done ;;
  5) n=${N:-5}
     for k in $(seq 0 $((n-1))); do run pp_s5_${TAG}_cup_$k "--mode carry --case cup_table --seed $k --carry-s 10 --stop-at carry"; done
     for k in $(seq 0 $((n-1))); do run pp_s5_${TAG}_smallbox_$k "--mode carry --case smallbox_table --seed $k --carry-s 10 --stop-at carry"; done ;;
  *) echo "step 1|2|3|5"; exit 2 ;;
esac
