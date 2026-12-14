#!/bin/bash
export GR00T_WBC_DIR=/home/satiadmin/isaacsim/GR00T-WholeBodyControl GSIM_SELFCOL=1
cd /home/satiadmin/isaacsim/wt_night_front/standup/scripted
S=/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/front
for k in "$@"; do
  timeout 900 /home/satiadmin/isaacsim/venvs/standup/bin/python night/front/static_gen.py ${k%:*} ${k#*:} > $S/${k%:*}.log 2>&1
done
echo done > $S/static_done
