#!/usr/bin/env bash
# Stop one instance started by run_instance.sh: kills the process tree of the pid recorded in <out>/pid (explicit PIDs, no name matching).
#   stop_instance.sh NAME
OUT=${PIPE_OUT:-${ARC_DATA_DIR:?set ARC_DATA_DIR}/pipe_runs}/$1
P=$(cat "$OUT/pid") || exit 1
kids() { local c; for c in $(ps -o pid= --ppid "$1"); do kids "$c"; echo "$c"; done; }
ALL="$(kids "$P") $P"
kill $ALL 2>/dev/null; sleep 3; kill -9 $ALL 2>/dev/null; echo "stopped $ALL"
