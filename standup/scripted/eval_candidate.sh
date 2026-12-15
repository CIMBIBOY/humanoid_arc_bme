#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Build + measure one optimiser result: ./eval_candidate.sh runs/full3/mean.json NAME [N]
# -> traj/NAME.npz (retry x2, arm escalation, feed-forward, tilt envelope), runs/eval_NAME.json, runs/eval_NAME_pads.json
set -e
cd $ARC_REPO/standup/scripted
P=${ARC_ISAAC_PY:?set ARC_ISAAC_PY to Isaac Sim python.sh}; export GSIM_SELFCOL=1
SRC=$1; NAME=$2; N=${3:-50}
cp $SRC runs/src_$NAME.json
RETRY_MAX=2 ARM_ESC=1.333 RUN=runs/src_$NAME.json $P make_traj.py --spec spec_v4 --out traj/$NAME.npz --ff 2>&1 | grep -v Warn | tail -1
$P envelope.py --traj traj/$NAME.npz --trials 30 2>&1 | grep -v Warn | tail -1
$P evaluate.py --traj traj/$NAME.npz --trials $N --seed 0 --hold 3 --out runs/eval_$NAME.json 2>&1 | grep -v Warn | tail -1 | cut -c1-100
$P evaluate.py --traj traj/$NAME.npz --trials $N --seed 0 --hold 3 --hand-friction 1.2 --out runs/eval_${NAME}_pads.json 2>&1 | grep -v Warn | tail -1 | cut -c1-100
