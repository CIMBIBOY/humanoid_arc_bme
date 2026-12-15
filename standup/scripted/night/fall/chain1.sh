#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
for c in b f s; do $PY fg_opt.py $c --gens 35 --pop 12 --items 24 --procs 4 > log_opt_$c.txt 2>&1; done
