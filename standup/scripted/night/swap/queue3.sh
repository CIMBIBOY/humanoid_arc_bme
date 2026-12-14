#!/usr/bin/env bash
cd "$(dirname "$0")"
run() { n=$1; shift; echo "$(date +%T) start $n load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue3.log; ./run_swap.sh $n 6 1 4 --warmup-s 40 "$@"; echo "$(date +%T) done $n rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue3.log; }
run s_i3_r05 --back-plan i3 --ramp 0.5
run s_i3b_r05 --back-plan i3b --ramp 0.5
run s_i3c_r05 --back-plan i3c --ramp 0.5
