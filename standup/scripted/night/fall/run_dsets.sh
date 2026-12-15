#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export GR00T_WBC_DIR="${GR00T_WBC_DIR:?set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout}" GSIM_SELFCOL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FG_STAND_ARM=0.2,0.65,0.6
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
for S in pelvis torso; do
  for G in none final_spec_v2.json final_spec_v3.json; do
    N=$(basename $G .json)
    FG_SETS=sets_$S.json $PY fg_eval.py --guard $G --out r3_d_${S}_${N}.json --procs 8 > r3_d_${S}_${N}.txt 2>&1
  done
done
touch r3_dsets.done
