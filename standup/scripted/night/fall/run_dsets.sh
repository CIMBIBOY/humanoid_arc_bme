#!/bin/bash
export GR00T_WBC_DIR=/home/satiadmin/isaacsim/GR00T-WholeBodyControl GSIM_SELFCOL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FG_STAND_ARM=0.2,0.65,0.6
cd /home/satiadmin/isaacsim/wt_night_fall/standup/scripted/night/fall
PY=/home/satiadmin/isaacsim/venvs/standup/bin/python
for S in pelvis torso; do
  for G in none final_spec_v2.json final_spec_v3.json; do
    N=$(basename $G .json)
    FG_SETS=sets_$S.json $PY fg_eval.py --guard $G --out r3_d_${S}_${N}.json --procs 8 > r3_d_${S}_${N}.txt 2>&1
  done
done
touch r3_dsets.done
