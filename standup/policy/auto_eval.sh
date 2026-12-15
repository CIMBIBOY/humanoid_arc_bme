#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Evaluate the latest policy of a run and export it BESIDE (never over) onnx/standup.onnx.
#   ./auto_eval.sh r14a            (or r14b)        -> logs/auto_RUN_*.{txt,json}, onnx/standup_RUN.onnx
# MuJoCo end stance (N=20, 14 s, narrowed target ranges as trained) runs on 1 CPU core through the guard.
# The Isaac 60 s eval (N=200, 30 % prone) needs a Kit slot: it is skipped while the run itself is training
# (one Kit process per agent); force it with ISAAC=1.
set -u
cd $ARC_REPO/standup/policy
RUN=$1; D=logs/rsl_rl/$RUN; TAG=$(ls $D | grep '^model_' | sort -V | tail -1 | sed 's/model_//; s/.pt//')
cp $D/policy.pt logs/auto_${RUN}_i$TAG.pt
${ARC_ISAAC_PY:?set ARC_ISAAC_PY to Isaac Sim python.sh} - <<PY 2>&1 | tail -1
import onnx, shutil
m = onnx.load("$D/policy.onnx"); onnx.save(m, "onnx/standup_${RUN}.onnx", save_as_external_data=False)
shutil.copy("$D/policy.pt", "onnx/standup_${RUN}.pt"); print("exported onnx/standup_${RUN}.onnx (iteration $TAG)")
PY
WAIT=3600 CORES=1 MEM=4 TIMEOUT=2400 ./run_cpu.sh auto_mj_$RUN end_stance.py logs/auto_${RUN}_i$TAG.pt 20 14
grep -E '^\{' ${ARC_DATA_DIR:?set ARC_DATA_DIR}/pipeline_test/runs/su_auto_mj_$RUN.log > logs/auto_${RUN}_i${TAG}_mujoco.txt
tail -1 logs/auto_${RUN}_i${TAG}_mujoco.txt
if pgrep -f "run $RUN --" >/dev/null && [ "${ISAAC:-0}" != 1 ]; then
  echo "[auto_eval] $RUN is training: Isaac eval skipped (ISAAC=1 to force)"; exit 0; fi
CORES=2 MEM=15 TIMEOUT=1200 MAXTRY_MIN=60 ./run_kit_retry.sh auto_ev_$RUN eval_isaac.py --policy logs/auto_${RUN}_i$TAG.pt \
  --num_envs 200 --seconds 60 --prone 0.3 --out logs/auto_${RUN}_i${TAG}_isaac60 >/dev/null 2>&1
grep "SUMMARY" ${ARC_DATA_DIR:?set ARC_DATA_DIR}/pipeline_test/runs/su_auto_ev_$RUN.log | cut -c1-900
