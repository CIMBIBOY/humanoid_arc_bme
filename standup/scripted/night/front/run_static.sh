#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export GR00T_WBC_DIR="${GR00T_WBC_DIR:?set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout}" GSIM_SELFCOL=1
cd $ARC_REPO/standup/scripted
S=${ARC_SCRATCH_DIR:?set ARC_SCRATCH_DIR}/night/front
for k in "$@"; do
  timeout 900 ${ARC_PY:-python3} night/front/static_gen.py ${k%:*} ${k#*:} > $S/${k%:*}.log 2>&1
done
echo done > $S/static_done
