#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export FG_TRAIN=train_pelvis.json
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
$PY fg_opt.py f --gens 22 --pop 10 --items 24 --procs 4 --sigma 0.2 --init init_f.json > log_opt_f.txt 2>&1
$PY fg_opt.py b --gens 18 --pop 10 --items 24 --procs 4 --sigma 0.15 --init opt_b_v1.json > log_opt_b.txt 2>&1
$PY fg_opt.py s --gens 22 --pop 10 --items 24 --procs 4 > log_opt_s.txt 2>&1
