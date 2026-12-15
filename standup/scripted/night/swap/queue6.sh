#!/usr/bin/env bash
cd "$(dirname "$0")"
run() { n=$1; shift; echo "$(date +%T) start $n load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue5.log; ./run_swap.sh $n 6 2 10 --warmup-s 40 --extra-colliders "$@"; echo "$(date +%T) done $n rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)" >> queue5.log; }
while [ -n "$(ps -eo pid,args | awk '/[s]wap_loop.py.*v_i4a_house/{print $1}')" ]; do sleep 5; done
echo "$(date +%T) done v_i4a_house (observed by queue6)" >> queue5.log
run v_i2_plane --back-plan i2 --ramp 0.5 --plane
run v_i4a_plane --back-plan i4a --ramp 0.5 --plane
run v_i3b_house --back-plan i3b --ramp 0.5
