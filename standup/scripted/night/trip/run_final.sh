#!/bin/bash
# Final run of the safety loop: 50 episodes x 3 disturbance cycles, fixed seed, writes a JSON + a summary table.
# usage: run_final.sh BACK_PLAN.npz [FRONT_PLAN.npz|-] [REFLEX: none|damp|path/to/fall_guard.py] [OUT_PREFIX]
#   e.g. run_final.sh ../back/getup_back_v1.npz ../front/getup_front_v1.npz ../../fall_guard.py final_all
# env: SELFCOL=1 (robot self-collision on; candA9 mostly fails with it), PROCS (default 3, never more than 3), SEED (default 11), EPISODES (50), CYCLES (3), FLOOR (full|slope|off), PY
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-/home/satiadmin/isaacsim/venvs/standup/bin/python}"
BACK="${1:?back plan .npz}"
FRONT="${2:--}"
REFLEX="${3:-damp}"
OUT="${4:-$HERE/final}"
[ "$FRONT" = "-" ] && FRONT=""
export GR00T_WBC_DIR="${GR00T_WBC_DIR:-/home/satiadmin/isaacsim/GR00T-WholeBodyControl}"
cd "$HERE"
"$PY" loop.py --back "$BACK" --front "$FRONT" --reflex "$REFLEX" \
    --episodes "${EPISODES:-50}" --cycles "${CYCLES:-3}" --seed "${SEED:-11}" --procs "${PROCS:-3}" \
    --floor "${FLOOR:-full}" ${SELFCOL:+--selfcol} --out "$OUT.json"
echo "---- summary table: $OUT.md"
cat "$OUT.md"
