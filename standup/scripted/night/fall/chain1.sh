#!/bin/bash
cd /home/satiadmin/isaacsim/wt_night_fall/standup/scripted/night/fall
PY=/home/satiadmin/isaacsim/venvs/standup/bin/python
for c in b f s; do $PY fg_opt.py $c --gens 35 --pop 12 --items 24 --procs 4 > log_opt_$c.txt 2>&1; done
