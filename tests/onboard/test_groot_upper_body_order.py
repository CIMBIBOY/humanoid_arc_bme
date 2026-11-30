"""The SONIC deploy reads upper_body_position in its own slot order (policy_parameters.hpp upper_body_joint_isaaclab_order_in_mujoco_index):
slot i drives motor SONIC_UB_ORDER_MOTOR[i]. Day-1 audit 2026-11-26: the plain controller sent our order to the robot."""
from __future__ import annotations

import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from humanoid_arc_bme.onboard import g1_layout as L
from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.runtime import groot_controller as G

HPP_REL = Path("gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp")


def _find_hpp():
    roots = [os.environ.get("SONIC_DEPLOY_ROOT", "")] + [str(p / "GR00T-WholeBodyControl") for p in Path(__file__).resolve().parents]
    for r in roots:
        if r and (Path(r) / HPP_REL).is_file():
            return Path(r) / HPP_REL
    return None


def test_mapping_matches_the_deploy_header():
    hpp = _find_hpp()
    if hpp is None:
        pytest.skip("gear_sonic_deploy policy_parameters.hpp not found (set SONIC_DEPLOY_ROOT)")
    m = re.search(r"upper_body_joint_isaaclab_order_in_mujoco_index\s*=\s*\{([^}]*)\}", hpp.read_text())
    assert m, "constant not found in the header"
    assert tuple(int(v) for v in m.group(1).split(",")) == G.SONIC_UB_ORDER_MOTOR


def test_mapping_is_a_permutation_of_the_17_upper_body_motors_and_round_trips():
    assert sorted(G.SONIC_UB_ORDER_MOTOR) == list(range(12, 29))
    body = [0.01 * (j + 1) for j in range(17)]
    slots = G.to_deploy_order(body, "sonic")
    for i, mtr in enumerate(G.SONIC_UB_ORDER_MOTOR):                     # slot i carries the value of the joint on motor mtr
        assert slots[i] == body[mtr - 12]
        assert L.UPPER_BODY_JOINTS[mtr - 12] == L.MOTOR_JOINTS[mtr]
    assert G.from_deploy_order(slots, "sonic") == body
    assert G.to_deploy_order(body, "ours") == body
    with pytest.raises(ValueError):
        G.to_deploy_order(body[:16])
    with pytest.raises(ValueError):
        G.GrootPlannerController(G.FakeTransport(), threaded=False, upper_body_order="mujoco")


def _sent_slots(cls, **kw):
    tx = G.FakeTransport()
    t = [0.0]
    ctrl = cls(tx, enabled=True, threaded=False, clock=lambda: t[0], limits=load_limits(DEFAULT_LIMITS), start_control=True, **kw)
    names = list(L.MOTOR_JOINTS) + list(L.LEFT_HAND_JOINTS) + list(L.RIGHT_HAND_JOINTS)
    state = SimpleNamespace(joint_names=names, joint_pos=tuple([0.0] * len(names)))
    body = [0.0] * 17
    want = {"right_shoulder_pitch_joint": -0.3, "right_elbow_joint": 0.4, "left_shoulder_roll_joint": 0.25, "waist_yaw_joint": 0.1}
    for n, v in want.items():
        body[list(L.UPPER_BODY_JOINTS).index(n)] = v
    ctrl.on_arm(t[0], None)
    ctrl.set_upper_body(body, [0.0] * 7, [0.0] * 7)
    for _ in range(200):
        ctrl.step(t[0], 0.05, state, (0.0, 0.0, 0.0))
        t[0] += 0.05
    for raw in reversed(tx.sent):
        topic, d = G.decode_message(raw)
        if topic == "planner" and "upper_body_position" in d:
            return list(d["upper_body_position"]), want
    raise AssertionError("no upper_body_position sent")


def test_sonic_order_lands_on_the_intended_motors():
    slots, want = _sent_slots(G.GrootPlannerController, upper_body_order="sonic")
    motor = {m: slots[i] for i, m in enumerate(G.SONIC_UB_ORDER_MOTOR)}        # how the deploy maps them
    for n, v in want.items():
        assert motor[L.MOTOR_JOINTS.index(n)] == pytest.approx(v, abs=1e-3), n
    moved = {L.MOTOR_JOINTS[m] for m, v in motor.items() if abs(v) > 0.05}
    assert moved == set(want)


def test_class_default_is_the_sonic_order_and_ours_is_explicit():
    assert _sent_slots(G.GrootPlannerController)[0] == _sent_slots(G.GrootPlannerController, upper_body_order="sonic")[0]
    slots, want = _sent_slots(G.GrootPlannerController, upper_body_order="ours")
    for n, v in want.items():
        assert slots[list(L.UPPER_BODY_JOINTS).index(n)] == pytest.approx(v, abs=1e-3)


def test_isaac_sonic_subclass_reorders_exactly_once():
    sonic = pytest.importorskip("humanoid_arc_bme.isaac.sonic")
    cls = sonic.sonic_planner_controller_class()
    a, _ = _sent_slots(cls)
    b, _ = _sent_slots(G.GrootPlannerController, upper_body_order="sonic")
    assert a == b                                                               # same motor targets as the robot path
    assert tuple(sonic.UB_ORDER_MOTOR) == G.SONIC_UB_ORDER_MOTOR
    c, _ = _sent_slots(cls, upper_body_order="ours")                            # the subclass always talks to the SONIC deploy
    assert c == a


def test_robot_cli_uses_the_sonic_order():
    import yaml

    rcfg = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())
    assert rcfg["groot"]["upper_body_order"] == "sonic"
    src = (Path(G.__file__).parent / "cli.py").read_text()
    assert 'get("upper_body_order", "sonic")' in src and "upper_body_order=ub_order" in src
