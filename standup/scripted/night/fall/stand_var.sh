#!/bin/bash
ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
cd $ARC_REPO/standup/scripted/night/fall
PY=${ARC_PY:-python3}
for v in "$@"; do
  echo "VARIANT $v"; FG_STAND_ARM=$v $PY mix_h.py eval --seed 301 --n 200 --guard none --out /dev/null 2>&1 | tail -1 | python3 -c "
import sys,json; s=json.loads(sys.stdin.read()); a=s['all_events_base']; print('items',s['n_items'],'falls',a['fell'],'events with hand contact',a['hand_contact_events'],'nonfall w/ self contact',a['nonfall_hand_contact'],'kinds of falls',s['kinds'])"
done
