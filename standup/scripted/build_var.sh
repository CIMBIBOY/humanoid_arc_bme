#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# ./build_var.sh NAME 'idx=val,...' [WRIST_BIAS] [WB_T1]  -> traj/NAME.npz (no retries, no envelope: Isaac exploration only)
cd $ARC_REPO/standup/scripted; P=${ARC_ISAAC_PY:?set ARC_ISAAC_PY to Isaac Sim python.sh}; export GSIM_SELFCOL=1
python3 dev/make_variant.py runs/getup_v7_source.json runs/src_$1.json "$2"
WRIST_BIAS=${3:--1.3} WB_T1=${4:-11.0} RETRY_MAX=0 RUN=runs/src_$1.json $P make_traj.py --spec spec_v4 --out traj/$1.npz --ff 2>&1 | grep -v Warn | tail -1 >/dev/null
echo built $1
