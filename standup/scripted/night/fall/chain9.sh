#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export FG_TRAIN=train_pelvis.json
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
$PY mk_init_diag.py > log_init_diag2.txt 2>&1
$PY fg_opt.py fl --gens 12 --pop 10 --items 30 --procs 5 --sigma 0.15 --init init_fl.json > log_opt_fl2.txt 2>&1
cp opt_fl.json opt_fl2.json
$PY fg_opt.py bl --gens 12 --pop 10 --items 30 --procs 5 --sigma 0.15 --init init_bl.json > log_opt_bl2.txt 2>&1
cp opt_bl.json opt_bl2.json
