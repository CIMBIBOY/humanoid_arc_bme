#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export FG_TRAIN=train_pelvis.json
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
$PY fg_opt.py f --gens 18 --pop 10 --items 24 --procs 5 --sigma 0.15 --init opt_f_run2.json > log_opt_f3.txt 2>&1
$PY fg_opt.py b --gens 14 --pop 10 --items 24 --procs 5 --sigma 0.15 --init opt_b_gated.json > log_opt_b3.txt 2>&1
$PY fg_opt.py s --gens 16 --pop 10 --items 24 --procs 5 --sigma 0.15 --init opt_s_gated.json > log_opt_s3.txt 2>&1
$PY mk_init_diag.py > log_init_diag.txt 2>&1
$PY fg_opt.py fl --gens 14 --pop 10 --items 24 --procs 5 --sigma 0.15 --init init_fl.json > log_opt_fl.txt 2>&1
$PY fg_opt.py bl --gens 14 --pop 10 --items 24 --procs 5 --sigma 0.15 --init init_bl.json > log_opt_bl.txt 2>&1
