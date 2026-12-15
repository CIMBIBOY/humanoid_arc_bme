#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Long from-scratch run (r14), detached. Stage 1 (discovery, mild motion penalties) then stage 2 (quasi-static
# penalties, resumed from stage 1's last checkpoint). Hip yaw/waist target ranges narrowed from the start
# (robot_params.TARGET_LIMITS), end-pose + pelvis-tilt rewards from the start, assist 0.8 fading, 30 % prone starts,
# full collision ("PhysX" variant), 16 s episodes with pushes. Checkpoints every 100 iterations in logs/rsl_rl/r14a, r14b.
# Never touches onnx/standup.onnx.   Stop: touch logs/rsl_rl/r14a/STOP (or r14b/STOP); the stage ends at the next chunk.
cd $ARC_REPO/standup/policy
echo "[long_run] stage 1 start $(date)"
STANDUP_STAGE=1 CORES=2 MEM=15 TIMEOUT=14400 MAXTRY_MIN=120 ./run_kit_retry.sh r14a train.py --num_envs 4096 \
  --iters 3500 --chunk 100 --run r14a --assist 0.8 --prone 0.3 --seed 14
M=$(ls logs/rsl_rl/r14a | grep '^model_' | sort -V | tail -1)
echo "[long_run] stage 1 done $(date), last checkpoint $M"
[ -f logs/rsl_rl/r14a/STOP ] && { echo "[long_run] STOP file in r14a: not starting stage 2"; exit 0; }
STANDUP_STAGE=2 CORES=2 MEM=15 TIMEOUT=14400 MAXTRY_MIN=120 ./run_kit_retry.sh r14b train.py --num_envs 4096 \
  --iters 3000 --chunk 100 --run r14b --assist 0.2 --prone 0.3 --seed 15 --resume logs/rsl_rl/r14a/$M
echo "[long_run] stage 2 done $(date)"
