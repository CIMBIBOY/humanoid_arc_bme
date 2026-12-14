#!/bin/bash
export FG_TRAIN=train_pelvis.json
cd /home/satiadmin/isaacsim/wt_night_fall/standup/scripted/night/fall
PY=/home/satiadmin/isaacsim/venvs/standup/bin/python
$PY fg_opt.py s --gens 12 --pop 8 --items 40 --procs 2 --sigma 0.12 --init opt_s_v3.json > log_opt_s5.txt 2>&1
cp opt_s.json opt_s5.json
