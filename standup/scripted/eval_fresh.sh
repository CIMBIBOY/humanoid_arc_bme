#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Build one optimiser result / variant and measure it on the held-out seeds: ./eval_fresh.sh SRC.json NAME [N] [SEEDS]
# -> traj/NAME.npz, runs/eval_NAME_s<seed>.json (full randomisation) for each seed
set -e
cd $ARC_REPO/standup/scripted
P=${ARC_ISAAC_PY:?set ARC_ISAAC_PY to Isaac Sim python.sh}; export GSIM_SELFCOL=1
SRC=$1; NAME=$2; N=${3:-100}; SEEDS=${4:-"7 11"}
cp $SRC runs/src_$NAME.json
RETRY_MAX=2 ARM_ESC=1.333 RUN=runs/src_$NAME.json $P make_traj.py --spec spec_v4 --out traj/$NAME.npz --ff 2>&1 | grep -v Warn | tail -1 > /dev/null
$P envelope.py --traj traj/$NAME.npz --trials 30 2>&1 | grep -v Warn | tail -1 > /dev/null
for s in $SEEDS; do
  $P evaluate.py --traj traj/$NAME.npz --trials $N --seed $s --hold 3 --out runs/eval_${NAME}_s$s.json 2>&1 | grep -v Warn | tail -1 > /dev/null
  python3 - runs/eval_${NAME}_s$s.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); t = d["trials"]
lo = [r for r in t if r["cond"]["friction"] < 0.6]
print(json.dumps({"file": sys.argv[1], "ok": sum(r["ok"] for r in t), "n": len(t), "ok_fric_lt_0.6": [sum(r["ok"] for r in lo), len(lo)],
                  "ok_fric_ge_0.6": [sum(r["ok"] for r in t if r["cond"]["friction"] >= 0.6), len(t) - len(lo)],
                  "vel_ratio_gt_0.9": sum(r.get("vel_ratio_max", 0) > 0.9 for r in t),
                  "vel_ratio_max": max(r.get("vel_ratio_max", 0) for r in t)}))
PY
done
