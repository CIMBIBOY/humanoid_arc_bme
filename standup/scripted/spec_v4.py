"""v4 (final route): the whole get-up exactly as scored by the 'full' CMA-ES stage (stages.Full.full_keys):
stage-1 sit-up (hand design) -> optimised push from sitting to a crouch on the feet (4 keyframes + timing + arm/wrist
gains; balancer on for the last push keyframe) -> 1 s crouch hold -> statically balanced rise (dev/path_w0.json) ->
SONIC default pose. Build with --ff (quasi-static feed-forward on the stance rows), then envelope.py.
    RUN=runs/full2/best.json python make_traj.py --spec spec_v4 --out traj/getup_v4.npz --ff
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pydeps"))
import stages as S  # noqa: E402
from traj import sym_pose  # noqa: E402

RUN = os.environ.get("RUN", "runs/full2/best.json")
_B = json.load(open(os.path.join(HERE, RUN)))
_ST = S.STAGES["full"]
KEYS = _ST.full_keys(np.array(_B["x"]))
# optional wrist pitch bias while the hands are on the floor (Isaac showed the wrists collapsing FORWARD under load,
# MuJoCo backward onto the end stop): keys with WB_T0 <= t <= WB_T1 get wrist pitch = WRIST_BIAS (rad)
if os.environ.get("WRIST_BIAS"):
    _wb, _t0, _t1 = float(os.environ["WRIST_BIAS"]), float(os.environ.get("WB_T0", 4.5)), float(os.environ.get("WB_T1", 11.0))
    _nk = []
    for (t, q, g, ph, bal) in KEYS:
        if _t0 <= t <= _t1:
            q = np.array(q, float).copy()
            q[[20, 27]] = _wb
        _nk.append((t, q, g, ph, bal))
    KEYS = _nk
# optional hand LIFT key inserted after tuck key number LIFT_AFTER (1-based, default 3): elbows bend to LIFT_ELB and the
# shoulders move by LIFT_SH while the legs hold, LIFT_DT seconds; later keys are shifted by LIFT_DT (Isaac: hands drag)
if os.environ.get("LIFT_DT"):
    _dt = float(os.environ["LIFT_DT"]); _after = int(os.environ.get("LIFT_AFTER", 3))
    _tk = [i for i, k in enumerate(KEYS) if k[3] == "tuck"]
    _i = _tk[_after - 1]
    t, q, g, ph, bal = KEYS[_i]
    q2 = np.array(q, float).copy()
    q2[[18, 25]] = float(os.environ.get("LIFT_ELB", 2.0))
    q2[[15, 22]] += float(os.environ.get("LIFT_SH", 0.0))
    q2[[20, 27]] = float(os.environ.get("LIFT_WRIST", 0.0))
    q2[[13, 14]] = q2[[13, 14]]
    KEYS = KEYS[:_i + 1] + [(t + _dt, q2, g, ph, bal)] + [(k[0] + _dt,) + tuple(k[1:]) for k in KEYS[_i + 1:]]
BAL = dict(_ST.BAL)
Q_LIE = sym_pose(S.LIE)
RETRY_MAX = int(os.environ.get("RETRY_MAX", 0))
RETRY_ROW = int(round([k[0] for k in KEYS if k[3] == "tuck"][-1] / 0.02)) + 10
# escalation on retry: arms x ARM_ESC kp on the push rows (e.g. 3 -> 4 SONIC kp with ARM_ESC=1.333)
_esc = float(os.environ.get("ARM_ESC", 0))
if _esc:
    _v = np.ones(29)
    _v[[15, 16, 17, 18, 22, 23, 24, 25]] = _esc
    _v[[0, 1, 2, 3, 6, 7, 8, 9]] = float(os.environ.get("LEG_ESC", 1.0))
    RETRY_KP_SCALE = np.array([_v] * max(RETRY_MAX, 1))
