#!/bin/bash
cd /home/satiadmin/isaacsim/wt_night_fall/standup/scripted/night/fall
PY=/home/satiadmin/isaacsim/venvs/standup/bin/python
$PY fg_opt.py f --gens 35 --pop 12 --items 24 --procs 4 --sigma 0.3 > log_opt_f.txt 2>&1
$PY fg_opt.py b --gens 25 --pop 12 --items 24 --procs 4 --sigma 0.15 --init opt_b_v1.json > log_opt_b2.txt 2>&1
$PY fg_opt.py s --gens 35 --pop 12 --items 24 --procs 4 > log_opt_s.txt 2>&1
