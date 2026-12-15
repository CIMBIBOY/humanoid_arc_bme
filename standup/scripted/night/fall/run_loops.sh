#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
# usage: run_loops.sh NAME SPEC [procs]   -> loop runs seeds 11,12,13 (50 episodes x 3 cycles, self-collision on, abducted-arm plan) into the scratch dir
export GR00T_WBC_DIR="${GR00T_WBC_DIR:?set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout}" GSIM_SELFCOL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NAME=$1; SPEC=$2; PROCS=${3:-3}
OUT=${ARC_SCRATCH_DIR:?set ARC_SCRATCH_DIR}/night/hands-fall/loop
cd $ARC_REPO/standup/scripted/night/trip
for S in 11 12 13; do
  FG_SPEC=$SPEC ${ARC_PY:-python3} -B loop.py --episodes 50 --cycles 3 --seed $S --procs $PROCS --selfcol --back ../fall/getup_candA9_abd.npz --reflex ../fall/fg_reflex.py --out $OUT/${NAME}_s$S.json > $OUT/${NAME}_s$S.log 2>&1
done
touch $OUT/${NAME}.done
