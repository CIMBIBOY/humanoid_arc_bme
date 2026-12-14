"""Steady upper body: eased in from the measured pose, sent without hand fields, gone on STOP."""
from humanoid_arc_bme.onboard.runtime.groot_controller import STEADY_BODY, FakeTransport, GrootPlannerController, UPPER_BODY_JOINTS
from pathlib import Path

from humanoid_arc_bme.onboard.api.safety import load_limits as _load


def load_limits():
    return _load(Path(__file__).resolve().parents[2] / "config" / "g1_limits.yaml")


class State:
    joint_names, joint_pos = list(UPPER_BODY_JOINTS), [0.0] * 17


def test_eases_to_the_pose_and_stops_with_the_robot():
    c = GrootPlannerController(FakeTransport(), enabled=True, threaded=False, limits=load_limits(), steady_upper_body=True)
    c._streaming = True
    c._advance_steady(State(), 0.02)
    first = c._optional()
    assert set(first) == {"upper_body_position"} and max(map(abs, c._steady)) < 0.2            # rate limited, not a jump
    for _ in range(300):
        c._advance_steady(State(), 0.02)
    assert all(abs(a - b) < 1e-6 for a, b in zip(c._steady, STEADY_BODY))
    c._enter_stand_hold(0.0)
    assert c._optional() == {}


def test_off_by_default():
    c = GrootPlannerController(FakeTransport(), enabled=True, threaded=False, limits=load_limits())
    c._streaming = True
    c._advance_steady(State(), 0.02)
    assert c._optional() == {}
