#!/usr/bin/env bash
# screening queue: same seed (same lying pose / friction / mass / PD per cycle) for every variant, 4 cycles each, one instance, sequential.
cd "$(dirname "$0")"
run() { n=$1; shift; echo "$(date +%T) start $n load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue1.log; ./run_swap.sh $n 6 1 4 --warmup-s 40 "$@"; echo "$(date +%T) done $n rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue1.log; }
run s_i2_r05 --back-plan i2 --ramp 0.5
run s_i2_r10 --back-plan i2 --ramp 1.0
run s_i2_r15 --back-plan i2 --ramp 1.5
run s_i2_r20 --back-plan i2 --ramp 2.0
run s_i3_r05 --back-plan i3 --ramp 0.5
run s_i3b_r05 --back-plan i3b --ramp 0.5
