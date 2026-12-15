#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Like run_kit.sh but (1) retries while the guard refuses for lack of budget (exit 126), each attempt waiting 20 s
# (the guard then polls every 1 s), and (2) kills and restarts a job whose Kit start hangs (seen twice on 2026-12-11:
# python stuck in futex wait at ~47 MB, log empty): if the job log is still empty 240 s after the guard started it.
# Gives up after MAXTRY_MIN minutes (default 90).
#   CORES=2 MEM=20 TIMEOUT=... ./run_kit_retry.sh NAME script.py [args...]
P=$ARC_REPO/standup/policy
RUNS=${ARC_DATA_DIR:?set ARC_DATA_DIR}/pipeline_test/runs
NAME=$1
end=$(( $(date +%s) + 60 * ${MAXTRY_MIN:-90} ))
while :; do
  rm -f $P/logs/$NAME.guard.txt
  WAIT=20 $P/run_kit.sh "$@" &
  W=$!
  hung=0
  tstart=0
  while kill -0 $W 2>/dev/null; do
    sleep 5
    if grep -q "started su_$NAME" $P/logs/$NAME.guard.txt 2>/dev/null; then
      [ $tstart = 0 ] && tstart=$(date +%s)
      if [ $(( $(date +%s) - tstart )) -gt 240 ] && [ $(stat -c %s $RUNS/su_$NAME.log 2>/dev/null || echo 0) -lt 100 ]; then
        gp=$(grep -o "pid [0-9]*" $P/logs/$NAME.guard.txt | head -1 | cut -d' ' -f2)
        echo "$(date) start hang detected, killing children of $gp" >> $P/logs/$NAME.hang.txt
        pkill -TERM -P $gp; kill -TERM $gp 2>/dev/null
        hung=1
        wait $W
        break
      fi
    fi
  done
  wait $W 2>/dev/null
  if { [ $hung = 1 ] || grep -q "REFUSED" $P/logs/$NAME.guard.txt; } && [ $(date +%s) -lt $end ]; then
    sleep 2; continue
  fi
  break
done
tail -2 $P/logs/$NAME.guard.txt
