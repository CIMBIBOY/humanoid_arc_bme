"""Offline check (no Kit): an arm command from the stack lands on the intended MOTOR for each Isaac receiver.

    python3 scripts/isaac/ub_order_check.py [--out result.json]

For each joint of the right arm and one left-arm joint: set_upper_body with ONLY that joint moved (+0.2 rad from 0, inside S1), run the
controller as the Isaac drivers do (threaded=False, the same class: sonic_planner_controller_class() for SONIC, GrootPlannerController for
the stand-in / WBC), decode the planner message the receiver gets and map it to motors exactly as that receiver does:
  SONIC deploy   upper_body_position[i] -> motor UB_ORDER_MOTOR[i] (gear_sonic_deploy isaaclab order; isaac/sonic.py)
  stand-in       upper_body_position[j] -> motor 12 + j               (isaac/standin.py: q[UPPER_BODY_MOTOR_OFFSET:] = body)
  WBC            same as the stand-in                                  (isaac/wbc.py: 'NO reorder')
PASS = the moved motor is the intended joint's motor index and no other motor moved. Exit code 1 on any FAIL.
Written for the robot-code agent's move of the SONIC reorder into the onboard controller (double-reorder risk), 2026-11-26.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from humanoid_arc_bme.onboard import g1_layout as L  # noqa: E402
from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController, decode_message  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
args = ap.parse_args()


def load_limits_any():
    from humanoid_arc_bme.onboard.api.safety import load_limits      # same imports as the drivers
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    return load_limits(DEFAULT_LIMITS)


def _ours():
    """GrootPlannerController constructed as pick_skill_sim.py / door_skill_sim.py / isaac/session.py do for the stand-in and WBC
    (upper_body_order="ours"; the onboard class default is "sonic" since 2026-11-26 13:57)."""
    def make(*a, **k):
        return GrootPlannerController(*a, upper_body_order="ours", **k)
    return make


def receivers():
    from humanoid_arc_bme.isaac.sonic import UB_ORDER_MOTOR, sonic_planner_controller_class
    return {
        "sonic": (sonic_planner_controller_class(), lambda ub: {m: ub[i] for i, m in enumerate(UB_ORDER_MOTOR)}),
        "standin": (_ours(), lambda ub: {12 + j: ub[j] for j in range(17)}),
        "wbc": (_ours(), lambda ub: {12 + j: ub[j] for j in range(17)}),
    }


def run_case(cls, to_motor, joint: str, limits) -> dict:
    sent = []

    class Tx:
        def send(self, msg):
            sent.append(msg)

        def close(self):
            pass

    t = [0.0]
    ctrl = cls(Tx(), enabled=True, threaded=False, clock=lambda: t[0], limits=limits, start_control=True)
    body = [0.0] * 17
    j = list(L.UPPER_BODY_JOINTS).index(joint)
    body[j] = 0.2
    from types import SimpleNamespace
    names = list(L.MOTOR_JOINTS) + list(L.LEFT_HAND_JOINTS) + list(L.RIGHT_HAND_JOINTS)
    state = SimpleNamespace(joint_names=names, joint_pos=tuple([0.0] * len(names)))   # as the drivers' measured()
    ctrl.on_arm(t[0], None)
    ctrl.set_upper_body(body, [0.0] * 7, [0.0] * 7)
    for _ in range(200):                                                  # 10 s at 20 Hz: past any rate limit
        ctrl.step(t[0], 0.05, state, (0.0, 0.0, 0.0))
        t[0] += 0.05
    ub = None
    for raw in reversed(sent):
        try:
            topic, d = decode_message(raw)
        except Exception:  # noqa: BLE001
            continue
        if topic == "planner" and "upper_body_position" in d:
            ub = list(d["upper_body_position"])
            break
    if ub is None:
        return {"joint": joint, "pass": False, "error": "no upper_body_position sent"}
    motors = to_motor(ub)
    moved = {m: round(v, 3) for m, v in motors.items() if abs(v) > 0.05}
    want = list(L.MOTOR_JOINTS).index(joint)
    return {"joint": joint, "intended_motor": want, "moved_motors": {L.MOTOR_JOINTS[m]: v for m, v in moved.items()},
            "pass": set(moved) == {want} and abs(moved[want] - 0.2) < 0.02}


def main() -> int:
    limits = load_limits_any()
    joints = [n for n in L.RIGHT_ARM_JOINTS] + [L.LEFT_ARM_JOINTS[3]]
    res = {}
    for name, (cls, f) in receivers().items():
        cases = []
        for jn in joints:
            try:
                cases.append(run_case(cls, f, jn, limits))
            except Exception as e:  # noqa: BLE001
                cases.append({"joint": jn, "pass": False, "error": repr(e)})
        res[name] = {"pass": all(c["pass"] for c in cases), "cases": cases}
    ok = all(v["pass"] for v in res.values())
    res["pass"] = ok
    print(json.dumps({k: (v if k == "pass" else {"pass": v["pass"], "fails": [c for c in v["cases"] if not c["pass"]]}) for k, v in res.items()}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
