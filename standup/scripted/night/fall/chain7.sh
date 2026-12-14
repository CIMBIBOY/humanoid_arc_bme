#!/bin/bash
export FG_TRAIN=train_pelvis.json
cd /home/satiadmin/isaacsim/wt_night_fall/standup/scripted/night/fall
PY=/home/satiadmin/isaacsim/venvs/standup/bin/python
while kill -0 $(cat chain6.pid) 2>/dev/null; do sleep 5; done
cp opt_b.json opt_b3.json
$PY fg_opt.py b --gens 16 --pop 10 --items 24 --procs 5 --sigma 0.25 --init init_b4.json > log_opt_b4.txt 2>&1
cp opt_b.json opt_b4.json
