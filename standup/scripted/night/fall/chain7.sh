#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export FG_TRAIN=train_pelvis.json
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
while kill -0 $(cat chain6.pid) 2>/dev/null; do sleep 5; done
cp opt_b.json opt_b3.json
$PY fg_opt.py b --gens 16 --pop 10 --items 24 --procs 5 --sigma 0.25 --init init_b4.json > log_opt_b4.txt 2>&1
cp opt_b.json opt_b4.json
