#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
cd $ARC_REPO/standup/scripted/night/fall
export FG_TRAIN=train_pelvis.json
PY=${ARC_PY:-python3}
for g in none final_spec_v1.json final_spec_v2.json; do
  $PY mix_h.py eval --seed 501 --n 250 --guard $g --out mix_ho2_${g%%.*}.json 2>&1 | tail -1 > mix_ho2_${g%%.*}.txt
done
FG_STAND_ARM=0.2,0.65,0.6 $PY mix_h.py eval --seed 501 --n 250 --guard final_spec_v2.json --out mix_ho2_v2_stand.json 2>&1 | tail -1 > mix_ho2_v2_stand.txt
FG_STAND_ARM=0.2,0.65,0.6 $PY mix_h.py eval --seed 501 --n 250 --guard final_spec_v1.json --out mix_ho2_v1_stand.json 2>&1 | tail -1 > mix_ho2_v1_stand.txt
echo done > final_r2.done
