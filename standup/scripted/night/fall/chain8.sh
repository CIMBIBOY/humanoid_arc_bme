#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export FG_TRAIN=train_pelvis.json
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
$PY fg_opt.py s --gens 12 --pop 8 --items 40 --procs 2 --sigma 0.12 --init opt_s_v3.json > log_opt_s5.txt 2>&1
cp opt_s.json opt_s5.json
