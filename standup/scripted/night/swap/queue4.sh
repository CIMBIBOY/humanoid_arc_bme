#!/usr/bin/env bash
cd "$(dirname "$0")"
run() { n=$1; shift; echo "$(date +%T) start $n load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue4.log; ./run_swap.sh $n 6 1 4 --warmup-s 40 "$@"; echo "$(date +%T) done $n rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue4.log; }
while pgrep -f "swap_loop.py.*--out .*s_i3b_r05" >/dev/null; do sleep 5; done
run s_i4a_r05 --back-plan i4a --ramp 0.5
run s_i4b_r05 --back-plan i4b --ramp 0.5
