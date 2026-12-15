#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export FG_TRAIN=train_pelvis.json
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
while kill -0 $(cat chain3.pid) 2>/dev/null; do sleep 5; done
$PY mk_init_diag.py > log_init_diag.txt 2>&1
$PY fg_opt.py fl --gens 16 --pop 10 --items 24 --procs 4 --sigma 0.15 --init init_fl.json > log_opt_fl.txt 2>&1
$PY fg_opt.py bl --gens 16 --pop 10 --items 24 --procs 4 --sigma 0.15 --init init_bl.json > log_opt_bl.txt 2>&1
