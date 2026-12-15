#!/usr/bin/env bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
# run1.sh TAG SEEDS [builder env...]: build scratch plan getup_front_f3_TAG (python build_front_f3.py), run roll-only (stop 30.6 s) on plane+house servers in parallel, print summary
TAG=$1; SEEDS=${2:-1}
H=$ARC_REPO/standup/scripted/night; V=${ARC_PY:-python3}
R=${ARC_DATA_DIR:?set ARC_DATA_DIR}/ig_runs; ST=$ARC_REPO/standup
$V $H/final_front/build_front_f3.py --force --out getup_front_f3_$TAG | cut -c1-120
P=$ST/scripted/traj/getup_front_f3_$TAG.npz; L=layout_scripted_g1_front_f3_$TAG.yaml
for g in plane house; do mkdir -p $R/ff3_${TAG}_$g; (REQ_SAVE=$R/ff3_${TAG}_$g python3 $H/isaac_getup/req.py $R/ff_$g $P $L front $SEEDS ${STOP:-30.6} 0 $R/ff3_${TAG}_$g/r.json > $R/ff3_${TAG}_$g/out.txt 2>&1 &); done
sleep 20; while [ ! -f $R/ff3_${TAG}_plane/r.json ] || [ ! -f $R/ff3_${TAG}_house/r.json ]; do sleep 5; done
for g in plane house; do $V $H/final_front/rl.py $R/ff3_${TAG}_$g; done
